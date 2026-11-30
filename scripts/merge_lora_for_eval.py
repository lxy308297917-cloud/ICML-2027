#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into Base Qwen3-4B (BF16) for vLLM/EvalPlus evaluation."""
import argparse, shutil
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

BASE = Path("/data0/users/lixiaoyang/models/Qwen3-4B")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-model", default=str(BASE))
    args = ap.parse_args()
    base_dir = Path(args.base_model)
    out = Path(args.out_dir)
    if (out / "config.json").exists():
        print(f"Already merged at {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    m = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.bfloat16, device_map="cpu", local_files_only=True)
    m = PeftModel.from_pretrained(m, args.adapter)
    m = m.merge_and_unload()
    m.save_pretrained(str(out), safe_serialization=True)
    for fname in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json", "merges.txt", "generation_config.json", "special_tokens_map.json"):
        src = base_dir / fname
        if src.exists():
            shutil.copy2(src, out / fname)
    print(f"Merged {args.adapter} -> {out}")

if __name__ == "__main__":
    main()
