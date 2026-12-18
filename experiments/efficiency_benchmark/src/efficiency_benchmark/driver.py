#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from procdetect.utils.paths import REPO_ROOT

from efficiency_benchmark.config import load_config, select_repeats
from efficiency_benchmark.preflight import run_preflight
from efficiency_benchmark.resources import monitor_process


def _gpu_available() -> bool:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return False
    return completed.returncode == 0 and bool(completed.stdout.strip())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--methods", nargs="*")
    parser.add_argument("--repeats", nargs="+", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config, repo_root=REPO_ROOT)
    methods = args.methods or list(config.methods)
    repeats = select_repeats(config, args.repeats)
    unknown = sorted(set(methods) - set(config.methods))
    if unknown:
        raise ValueError(f"unknown methods: {unknown}")
    preflight = run_preflight(config, methods)
    if args.dry_run:
        print(f"dataset={config.dataset_path}")
        print(f"api_prompts={config.prompt_path}")
        print(f"records={config.text_num}, repeats={','.join(map(str, repeats))}")
        print(f"methods={','.join(methods)}")
        print(f"dataset_path={preflight['dataset_path']}")
        print(f"api_prompts_path={preflight['api_prompts_path']}")
        print(f"local_models={len(preflight['local_models'])}")
        return 0
    if not _gpu_available():
        raise RuntimeError("nvidia-smi cannot access a GPU; run the benchmark on a GPU node")

    from efficiency_benchmark.preflight import read_records
    from procdetect.data import dump_json
    inputs = {"records": read_records(config.dataset_path)[:config.text_num], "prompts": read_records(config.prompt_path)[:config.text_num]}
    raw_root = config.results_dir
    for method in methods:
        for repeat in repeats:
            run_dir = raw_root / method / f"repeat_{repeat}"
            final_path = run_dir / "run_metrics.json"
            reuse = {"inputs": inputs, "method": config.methods[method], "device": config.device, "warmup_pairs": config.warmup_pairs, "repeat": repeat}
            reuse_path = run_dir / "inputs.json"
            if final_path.exists() and not args.overwrite:
                if not reuse_path.exists() or json.loads(reuse_path.read_text()) != reuse:
                    raise ValueError(f"benchmark inputs/settings differ: {run_dir}; use --overwrite")
                existing = json.loads(final_path.read_text(encoding="utf-8"))
                if existing.get("status") == "complete":
                    print(f"skip complete {method} repeat={repeat}")
                    continue
                raise RuntimeError(f"incomplete result exists: {final_path}; use --overwrite")
            if run_dir.exists() and args.overwrite:
                shutil.rmtree(run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
            dump_json(reuse_path, reuse)
            stdout_path = run_dir / "stdout.log"
            stderr_path = run_dir / "stderr.log"
            command = [
                sys.executable,
                str(config.workspace / "scripts" / "worker.py"),
                "--config",
                str(config.path),
                "--method",
                method,
                "--repeat",
                str(repeat),
                "--run-dir",
                str(run_dir),
            ]
            env = dict(os.environ)
            with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
                "w", encoding="utf-8"
            ) as stderr:
                process = subprocess.Popen(
                    command,
                    cwd=config.repo_root,
                    env=env,
                    stdout=stdout,
                    stderr=stderr,
                )
                resources = monitor_process(
                    process, poll_interval_seconds=config.poll_interval_seconds
                )
            worker_path = run_dir / "worker_metrics.json"
            if process.returncode != 0 or not worker_path.exists():
                failed = {
                    "status": "failed",
                    "method": method,
                    "repeat": repeat,
                    "returncode": process.returncode,
                    "cold_wall_seconds": resources.wall_seconds,
                    "stdout": str(stdout_path),
                    "stderr": str(stderr_path),
                }
                final_path.write_text(json.dumps(failed, indent=2), encoding="utf-8")
                raise RuntimeError(f"benchmark failed: {method} repeat={repeat}; see {stderr_path}")
            row = json.loads(worker_path.read_text(encoding="utf-8"))
            row.update(
                {
                    "cold_wall_seconds": resources.wall_seconds,
                    "peak_rss_mib": resources.peak_rss_mib,
                    "peak_gpu_memory_mib": resources.peak_gpu_memory_mib,
                }
            )
            final_path.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"complete {method} repeat={repeat}: {row['compute_seconds']:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
