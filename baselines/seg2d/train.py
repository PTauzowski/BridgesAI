#!/usr/bin/env python
"""Fine-tune SegFormer on the labeled training frames of a baseline export (see seg2d.py).

    python baselines/seg2d/train.py --export-dir <export> --output-dir <run> --seed 29
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seg2d import DEFAULT_MODEL, train  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--iters", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--crop", type=int, default=640)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-amp", action="store_true")
    a = p.parse_args()
    rec = train(a.export_dir, a.output_dir, a.seed, a.iters, a.batch_size, a.crop, model_name=a.model,
                device=a.device, amp=not a.no_amp)
    print(f"trained {rec['num_train_frames']} frames, {rec['train_time_s']:.0f} s, peak {rec['peak_vram_gib']} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
