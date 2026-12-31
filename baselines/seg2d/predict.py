#!/usr/bin/env python
"""Label a directory of images with a trained SegFormer checkpoint (see seg2d.py).

    python baselines/seg2d/predict.py --checkpoint <run> --images-dir <dir> --output-dir <labels> \
        [--pattern '{frame_id}.png'] [--frame-ids 12 34 ...]

Writes <output-dir>/<frame_id>.png (single-channel class ids) and predict_record.json.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seg2d import predict_dir  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--pattern", default="{frame_id}.png")
    p.add_argument("--frame-ids", type=int, nargs="*", default=None)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    rec = predict_dir(a.checkpoint, a.images_dir, a.output_dir, a.pattern, a.frame_ids, a.device)
    print(f"labeled {rec['num_views']} views, {rec['mean_view_time_s']:.3f} s/view -> {a.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
