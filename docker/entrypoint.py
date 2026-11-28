"""Headless Cloud Batch worker entrypoint wrapping ostris/ai-toolkit."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import torch


def main() -> int:
    configs = sys.argv[1:]
    if not configs:
        print("Usage: entrypoint.py <config1.yaml> [config2.yaml ...]", file=sys.stderr)
        return 2

    print("=== lora-factory v2 Cloud Batch GPU Worker ===")
    print(f"PyTorch:        {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        print(f"GPU[0]:         {props.name} ({vram_gb:.1f} GiB VRAM)")
    else:
        print("ERROR: CUDA device not detected on worker.", file=sys.stderr)
        return 1

    hf_cache = Path(os.environ.get("HF_HOME", "/tmp/hf_cache"))
    hf_cache.mkdir(parents=True, exist_ok=True)

    for cfg in configs:
        cfg_path = Path(cfg)
        if not cfg_path.is_file():
            print(f"ERROR: Mounted ai-toolkit config not found: {cfg_path}", file=sys.stderr)
            return 1
        print(f"Config ready:   {cfg_path}")

    cmd = ["python", "/app/ai-toolkit/run.py", *configs]
    print(f"Executing:      {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd="/app/ai-toolkit", check=False)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
