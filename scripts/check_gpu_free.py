#!/usr/bin/env python
"""Run a command only if nothing else uses the GPU.

    python scripts/check_gpu_free.py                    # report; exit code 0 (free) or 3 (busy)
    python scripts/check_gpu_free.py -- <command ...>   # run the command only when the GPU is free

Nothing is ever stopped. Exit code 2 when nvidia-smi is missing or cannot be read.
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from icshm.baselines.gpu_guard import (  # noqa: E402
    DEFAULT_MAX_USED_MIB, DEFAULT_MAX_UTILIZATION_PCT, GpuGuardError, check_gpu_free,
)

EXIT_BUSY = 3
EXIT_UNKNOWN = 2


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command = []
    if "--" in argv:
        split_at = argv.index("--")
        argv, command = argv[:split_at], argv[split_at + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-used-mib", type=int, default=DEFAULT_MAX_USED_MIB)
    parser.add_argument("--max-utilization-pct", type=int, default=DEFAULT_MAX_UTILIZATION_PCT)
    args = parser.parse_args(argv)
    try:
        verdict = check_gpu_free(args.max_used_mib, args.max_utilization_pct)
    except GpuGuardError as exc:
        print(f"GPU STATE UNKNOWN -- job not started: {exc}", file=sys.stderr)
        return EXIT_UNKNOWN
    print(verdict.describe(), file=sys.stderr)
    if not verdict.free:
        return EXIT_BUSY
    if not command:
        return 0
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
