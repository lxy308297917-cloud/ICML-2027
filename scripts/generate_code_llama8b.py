#!/usr/bin/env python3
"""vLLM runner for HumanEval+ on Llama-3.1-8B-Instruct (32L, 128k vocab, Llama chat template)."""
import argparse, json, os, sys, time, subprocess, importlib.metadata as metadata
sys.path.insert(0, "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/bench_v2")
from pathlib import Path
from common import sha256, dump, object_hash, checked_rows, ids_hash, PredictionStore

if os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
    sys.path.insert(0, str(Path("/data0/users/lixiaoyang/10.31/multilingual-research") / "scripts/sft_v1"))
    from vllm_compat import install as _install_uuid_mapping
    _install_uuid_mapping()

if os.environ.get("AYA_EXPECTED_GPU_UUID"):
    import torch
    from vllm.v1.worker.gpu_worker import Worker as _GPUWorker
    _original_init_device = _GPUWorker.init_device

    def _guarded_init_device(self):
        expected = os.environ["AYA_EXPECTED_GPU_UUID"].removeprefix("GPU-")
        actual = str(torch.cuda.get_device_properties(self.local_rank).uuid)
        print(json.dumps({
            "gpu_identity_guard": "worker_before_init",
            "pid": os.getpid(),
            "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "expected": expected,
            "actual": actual,
            "memory": torch.cuda.mem_get_info(self.local_rank),
        }), flush=True)
        if actual != expected:
            raise RuntimeError("GPU physical identity differs; refusing model allocation")
        return _original_init_device(self)

    _GPUWorker.init_device = _guarded_init_device


def render_llama(tokenizer, row, max_input_tokens):
    original_article_tokens = None
    truncated = False
    if "messages" in row:
        messages = row["messages"]
    else:
        article = tokenizer.encode(row["source"], add_special_tokens=False)
        original_article_tokens = len(article)
        template = row["article_prompt_template"]
        fixed = tokenizer.apply_chat_template(
            [{"role": "user", "content": template.format(article="")}],
            tokenize=True, add_generation_prompt=True,
        )
        budget = max_input_tokens - len(fixed)
        if budget < 1:
            raise ValueError("No room for article in context")
        truncated = len(article) > budget
        article = article[:budget]
        while True:
            text = tokenizer.decode(article, skip_special_tokens=False)
            messages = [{"role": "user", "content": template.format(article=text)}]
            tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            if len(tokens) <= max_input_tokens:
                break
            article = article[: -(len(tokens) - max_input_tokens)]
            truncated = True
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if len(tokens) > max_input_tokens:
        raise ValueError("Overlong non-article prompt")
    return dict(
        prompt=prompt,
        prompt_token_ids=tokens,
        input_tokens=len(tokens),
        article_tokens_before_truncation=original_article_tokens,
        article_truncated=truncated,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--method", choices=["base", "full", "lora", "ssu"], required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scope", choices=["smoke", "pilot", "full"], required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-user-gpus", type=int, default=4)
    a = p.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES") != a.gpu_uuid:
        raise ValueError("Explicit single GPU UUID must match CUDA_VISIBLE_DEVICES")
    cfg = json.loads((a.dataset / "manifest.json").read_text())
    data = a.dataset / "test.jsonl"
    rows = checked_rows(data, cfg["samples"])
    if sha256(data) != cfg["data_sha256"] or ids_hash(rows) != cfg["sample_ids_sha256"]:
        raise ValueError("Dataset identity differs")
    expected = [r["id"] for r in rows] if a.scope == "full" else cfg[a.scope + "_ids"]
    selected = {r["id"]: r for r in rows}
    chosen = [selected[i] for i in expected]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    prompts = {r["id"]: render_llama(tok, r, cfg["max_input_tokens"]) for r in chosen}

    # Build Llama-3.1 native stop token IDs
    stop_ids = []
    if tok.eos_token_id is not None:
        stop_ids.append(int(tok.eos_token_id))
    eot_id = tok.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot_id, int) and 0 <= eot_id < len(tok) and eot_id not in stop_ids:
        stop_ids.append(eot_id)

    paths = [a.model / "config.json", a.tokenizer / "tokenizer.json", a.tokenizer / "tokenizer_config.json"]
    paths += sorted(a.model.glob("*.safetensors"))
    model_identity = {str(path.resolve()): sha256(path) for path in paths if path.exists()}
    manifest = dict(
        result_schema_version="bench-v2.1-llama31",
        execution_profile="llama31-8b-code-4096",
        benchmark_id=cfg["benchmark_id"],
        benchmark_protocol=cfg,
        method=a.method,
        training_seed=None if a.method == "base" else 42,
        checkpoint_identity=model_identity,
        data_manifest_hash=sha256(a.dataset / "manifest.json"),
        sample_ids=expected,
        sample_ids_sha256=object_hash(expected),
        scope=a.scope,
        tokenizer=str(a.tokenizer.resolve()),
        prompt_tokens_sha256=object_hash({i: prompts[i]["prompt_token_ids"] for i in expected}),
        stop_token_ids=stop_ids,
        backend={
            "vllm": metadata.version("vllm"),
            "transformers": metadata.version("transformers"),
            "torch": metadata.version("torch"),
            "dtype": "bfloat16",
            "max_model_len": 4096,
            "gpu_memory_utilization": 0.90,
        },
        batch_size=a.batch_size,
    )
    store = PredictionStore(a.output, manifest, expected, resume=a.resume)
    todo = store.pending()
    if not todo:
        print(json.dumps(store.finish(a.scope)))
        return

    root = Path("/data0/users/lixiaoyang/10.31/multilingual-research")
    preflight = subprocess.run(
        [sys.executable, str(root / "scripts/preflight_gpu.py"), "--uuid", a.gpu_uuid,
         "--max-user-gpus", str(a.max_user_gpus), "--min-free-mib", "21000"],
        capture_output=True, text=True,
    )
    (a.output / "gpu-preflight.json").write_text(preflight.stdout + preflight.stderr)
    if preflight.returncode:
        raise RuntimeError("GPU preflight rejected resource; no CUDA model loaded")

    sys.path.insert(0, str(root / "scripts/sft_v1"))
    from vllm_compat import install
    install()
    from vllm import LLM, SamplingParams

    start = time.monotonic()
    engine = LLM(
        model=str(a.model),
        tokenizer=str(a.tokenizer),
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=4096,
        max_num_seqs=4,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.90,
        seed=42,
        generation_config="vllm",
        disable_log_stats=False,
        trust_remote_code=False,
    )
    d = cfg["decoding_config"]
    sampling = SamplingParams(
        n=1,
        temperature=d["temperature"],
        top_p=d["top_p"],
        top_k=d["top_k"],
        max_tokens=d["max_new_tokens"],
        stop_token_ids=stop_ids,
        seed=d["seed"],
        skip_special_tokens=True,
    )
    for offset in range(0, len(todo), a.batch_size):
        batch = todo[offset : offset + a.batch_size]
        outputs = engine.generate(
            [{"prompt_token_ids": prompts[i]["prompt_token_ids"]} for i in batch],
            sampling, use_tqdm=False,
        )
        out = []
        for i, req in zip(batch, outputs):
            comp = req.outputs[0]
            row = selected[i]
            r = {k: v for k, v in row.items() if k not in ["messages", "article_prompt_template"]}
            r.update({k: v for k, v in prompts[i].items() if k != "prompt_token_ids"})
            r.update(
                raw_output=comp.text,
                prediction=comp.text.strip(),
                generated_token_ids=list(comp.token_ids),
                generated_tokens=len(comp.token_ids),
                finish_reason=comp.finish_reason,
                stop_reason=comp.stop_reason,
                prompt_token_sha256=object_hash(prompts[i]["prompt_token_ids"]),
                generation_hit_cap=comp.finish_reason == "length",
                method=a.method,
            )
            out.append(r)
        store.append(out)
        print(json.dumps(dict(completed=len(store.rows), total=len(expected), elapsed_seconds=round(time.monotonic() - start, 1))), flush=True)

    import torch
    cost = dict(
        elapsed_seconds=time.monotonic() - start,
        input_tokens=sum(r["input_tokens"] for r in store.rows.values()),
        generated_tokens=sum(r["generated_tokens"] for r in store.rows.values()),
        gpu_uuid=a.gpu_uuid,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )
    dump(a.output / "cost.json", cost)
    integrity = store.finish(a.scope)
    dump(a.output / "DONE.json", integrity)
    print(json.dumps(integrity))


if __name__ == "__main__":
    main()
