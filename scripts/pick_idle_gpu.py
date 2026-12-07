#!/usr/bin/env python3
"""Print the UUID of one idle GPU, following AGENTS.md rules; exit 1 if none.

Idle = no compute process of any user + memory.used <= 512 MiB + util <= 5 %, on 3 checks 10 s apart.
Also refuses if this account already uses >= max_user GPUs (weekday default 4).
Never touches any process.
"""
import argparse
import getpass
import subprocess
import sys
import time


def q(args):
    return subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                          check=True).stdout.strip().splitlines()


def snapshot():
    gpus = {}
    for line in q(["--query-gpu=index,uuid,memory.used,utilization.gpu"]):
        i, u, m, ut = [x.strip() for x in line.split(",")]
        gpus[u] = {"index": int(i), "mem": int(m), "util": int(ut), "pids": []}
    for line in q(["--query-compute-apps=gpu_uuid,pid"]):
        if line.strip():
            u, pid = [x.strip() for x in line.split(",")]
            if u in gpus:
                gpus[u]["pids"].append(int(pid))
    return gpus


def owner(pid):
    r = subprocess.run(["ps", "-o", "user=", "-p", str(pid)], capture_output=True, text=True)
    return r.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-user-gpus", type=int, default=4)
    ap.add_argument("--checks", type=int, default=3)
    a = ap.parse_args()
    me = getpass.getuser()
    snaps = []
    for k in range(a.checks):
        snaps.append(snapshot())
        if k < a.checks - 1:
            time.sleep(10)
    last = snaps[-1]
    mine = {u for u, g in last.items() if any(owner(p).startswith(me[:7]) for p in g["pids"])}
    if len(mine) >= a.max_user_gpus:
        print(f"refuse: account already on {len(mine)} GPUs", file=sys.stderr)
        sys.exit(1)
    idle = [u for u in last if all(not s[u]["pids"] and s[u]["mem"] <= 512 and s[u]["util"] <= 5 for s in snaps)]
    if not idle:
        print("no idle GPU", file=sys.stderr)
        sys.exit(1)
    u = sorted(idle, key=lambda x: last[x]["index"])[0]
    print(f"picked GPU {last[u]['index']} {u}", file=sys.stderr)
    print(u)


if __name__ == "__main__":
    main()
