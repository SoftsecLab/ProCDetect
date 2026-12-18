#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from procdetect.utils.paths import REPO_ROOT

from efficiency_benchmark.config import load_config
from efficiency_benchmark.worker import execute


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--method", required=True)
    parser.add_argument("--repeat", required=True, type=int)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    config = load_config(args.config, repo_root=REPO_ROOT)
    execute(config, args.method, args.repeat, args.run_dir.resolve())


if __name__ == "__main__":
    main()

