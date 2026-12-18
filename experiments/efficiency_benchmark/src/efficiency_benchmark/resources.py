from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


_MEMORY_RE = re.compile(r"^(\d+)\s*(?:MiB)?$")


def _read_status_kib(pid: int, field: str) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{field}:"):
                return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    return 0


def _children_of(pid: int) -> set[int]:
    found = {pid}
    changed = True
    while changed:
        changed = False
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit() or int(entry.name) in found:
                continue
            try:
                stat = (entry / "stat").read_text(encoding="utf-8")
                parent = int(stat.rsplit(")", 1)[1].split()[1])
            except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError):
                continue
            if parent in found:
                found.add(int(entry.name))
                changed = True
    return found


def parse_compute_apps(output: str, pids: set[int]) -> int:
    peak = 0
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        match = _MEMORY_RE.match(parts[1])
        if pid in pids and match:
            peak += int(match.group(1))
    return peak


def query_gpu_memory_mib(pids: set[int]) -> int | None:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return parse_compute_apps(completed.stdout, pids)


@dataclass(frozen=True)
class ProcessResources:
    wall_seconds: float
    peak_rss_mib: float
    peak_gpu_memory_mib: int | None


def monitor_process(process, *, poll_interval_seconds: float) -> ProcessResources:
    started = time.perf_counter()
    peak_rss_kib = 0
    peak_gpu: int | None = None
    while process.poll() is None:
        pids = _children_of(process.pid)
        peak_rss_kib = max(
            peak_rss_kib,
            sum(_read_status_kib(pid, "VmRSS") for pid in pids),
        )
        gpu = query_gpu_memory_mib(pids)
        if gpu is not None:
            peak_gpu = max(peak_gpu or 0, gpu)
        time.sleep(poll_interval_seconds)
    return ProcessResources(
        wall_seconds=time.perf_counter() - started,
        peak_rss_mib=peak_rss_kib / 1024,
        peak_gpu_memory_mib=peak_gpu,
    )

