"""Run one generator over a job list, inside that generator's own environment.

    <gen>/.venv/bin/python generators/runner.py --gen f5tts --jobs jobs.jsonl --results results.jsonl

Each generator has generators/<gen>/wrapper.py with
    class Generator:
        def __init__(self, device: str): ...
        def generate(self, text, prompt_wav, prompt_text, out_path, seed): ...      # TTS
        def generate(self, source_wav, prompt_wav, prompt_text, out_path, seed): ... # VC (text -> source_wav)
Jobs are JSON lines with job_id, text | source_wav, prompt_wav, prompt_text, out_path, seed.
Results are appended (resumable: finished job_ids are skipped) with wall time and peak GPU memory.
"""
import argparse
import importlib.util
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

# generators/ (this script's folder) must not be on sys.path: generators/<name>/ folders would shadow packages of
# the same name (zonos, tortoise) as empty namespace packages.
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != os.path.dirname(os.path.abspath(__file__))]
HEARTBEAT = Path(os.environ["FAKE_HEARTBEAT"]) if os.environ.get("FAKE_HEARTBEAT") else None  # optional watchdog file


def seed_all(seed: int):
    import numpy as np
    import torch

    random.seed(seed); np.random.seed(seed % 2**32); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--jobs")
    ap.add_argument("--results")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--load-only", action="store_true", help="load the model, report time and memory, exit")
    args = ap.parse_args()

    gdir = Path(__file__).resolve().parent / args.gen
    spec = importlib.util.spec_from_file_location("wrapper", gdir / "wrapper.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    import torch

    if args.load_only:
        t0 = time.time()
        mod.Generator(args.device)
        print(json.dumps({"gen": args.gen, "load_s": round(time.time() - t0, 1),
                          "mem_mb": round(torch.cuda.max_memory_reserved() / 2**20)}), flush=True)
        return
    jobs = [json.loads(l) for l in open(args.jobs) if l.strip()]
    done = set()
    if os.path.exists(args.results):
        done = {json.loads(l)["job_id"] for l in open(args.results) if l.strip()}
    todo = [j for j in jobs if j["job_id"] not in done]
    print(f"[runner {args.gen}] {len(todo)} of {len(jobs)} jobs to run", flush=True)
    if not todo:
        return
    t0 = time.time()
    gen = mod.Generator(args.device)
    load_s = time.time() - t0
    print(f"[runner {args.gen}] model loaded in {load_s:.1f}s", flush=True)
    with open(args.results, "a") as fo:
        for j in todo:
            Path(j["out_path"]).parent.mkdir(parents=True, exist_ok=True)
            seed_all(int(j["seed"]))
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t = time.time()
            res = {"job_id": j["job_id"], "ok": True, "error": ""}
            try:
                if "source_wav" in j and j.get("source_wav"):
                    gen.generate(j["source_wav"], j.get("prompt_wav"), j.get("prompt_text"), j["out_path"], int(j["seed"]))
                else:
                    gen.generate(j["text"], j["prompt_wav"], j["prompt_text"], j["out_path"], int(j["seed"]))
                if not os.path.exists(j["out_path"]):
                    raise RuntimeError("generator returned without writing out_path")
            except Exception as e:  # one failure must not stop the run
                res.update(ok=False, error=f"{type(e).__name__}: {e}"[:500])
                traceback.print_exc()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                res["peak_mem_mb"] = round(torch.cuda.max_memory_reserved() / 2**20)
            res["secs"] = round(time.time() - t, 2)
            res["load_s"] = round(load_s, 1)
            fo.write(json.dumps(res) + "\n"); fo.flush()
            if HEARTBEAT:
                HEARTBEAT.touch()
            print(f"[runner {args.gen}] {j['job_id']} ok={res['ok']} {res['secs']}s {res.get('peak_mem_mb')}MB {res['error'][:120]}", flush=True)


if __name__ == "__main__":
    main()
