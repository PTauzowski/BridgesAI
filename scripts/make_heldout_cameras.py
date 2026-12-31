#!/usr/bin/env python
"""Camera files for the export scripts, made from the released cameras.

  --split-subset / --frame-ids   the poses of the held-out views as a COLMAP text folder without any 2D points
                                 (--rename-prefix gives them names that match no released image)
  --interpolate A B --steps N    N poses between the frames A and B (rotation: slerp, camera centre: linear), as JSON

Both are read by scripts/render_test_views.py.
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from icshm.export.test_views import JSON_FORMAT, POSE_CONVENTION, WORLD_FRAME, parse_images_txt_tolerant  # noqa: E402


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = np.arccos(dot)
    return (np.sin((1 - t) * theta) * q0 + np.sin(t * theta) * q1) / np.sin(theta)


def _rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def interpolate_views(records: dict, intrinsics_line: str, a: int, b: int, steps: int, prefix: str) -> dict:
    model, width, height, *params = intrinsics_line.split()[1:]
    ra, rb = records[a], records[b]
    qa, qb = np.array(ra["qvec"]), np.array(rb["qvec"])
    ca = -_rotation(qa).T @ np.array(ra["tvec"])
    cb = -_rotation(qb).T @ np.array(rb["tvec"])
    views = []
    for index in range(steps):
        t = index / max(steps - 1, 1)
        q = _slerp(qa, qb, t)
        center = (1 - t) * ca + t * cb
        tvec = -_rotation(q) @ center
        views.append({"name": f"{prefix}{index:04d}.png", "model": model, "width": int(width), "height": int(height),
                      "params": [float(p) for p in params], "qvec": q.tolist(), "tvec": tvec.tolist()})
    return {"format": JSON_FORMAT, "pose_convention": POSE_CONVENTION, "world_frame": WORLD_FRAME,
            "provenance": f"slerp between released frames {a} and {b}, {steps} poses", "views": views}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--released-colmap-dir", type=Path, default=REPO_ROOT / "Dataset/camera_parameters")
    parser.add_argument("--output", type=Path, required=True, help="a directory (COLMAP) or a .json file")
    parser.add_argument("--frame-ids", type=int, nargs="+", default=None)
    parser.add_argument("--split-path", type=Path, default=REPO_ROOT / "splits/stage1_primary.json")
    parser.add_argument("--split-subset", choices=("val_interpolation", "val_extrapolation", "validation"), default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rename-prefix", default=None)
    parser.add_argument("--interpolate", type=int, nargs=2, metavar=("A", "B"), default=None)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()

    records = {r["image_id"]: r for r in parse_images_txt_tolerant(args.released_colmap_dir / "images.txt")}
    cameras_lines = [line for line in (args.released_colmap_dir / "cameras.txt").read_text().splitlines()
                     if line.strip() and not line.startswith("#")]
    if len(cameras_lines) != 1:
        raise SystemExit(f"expected exactly one released camera, found {len(cameras_lines)}")

    if args.interpolate:
        payload = interpolate_views(records, cameras_lines[0], *args.interpolate, args.steps,
                                    args.rename_prefix or "interp_")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"wrote {len(payload['views'])} interpolated views to {args.output}")
        return 0

    if args.split_subset:
        sets = json.loads(args.split_path.read_text())["sets"]
        frame_ids = (sets["val_interpolation"] + sets["val_extrapolation"] if args.split_subset == "validation"
                     else sets[args.split_subset])
    elif args.frame_ids:
        frame_ids = args.frame_ids
    else:
        raise SystemExit("give --frame-ids, --split-subset or --interpolate")
    frame_ids = sorted(frame_ids)[: args.limit]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "cameras.txt").write_text("# released camera, copied verbatim\n" + cameras_lines[0] + "\n")
    lines = ["# pose-only images.txt: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME (no POINTS2D lines)"]
    for fid in frame_ids:
        r = records[fid]
        name = r["name"] if args.rename_prefix is None else f"{args.rename_prefix}{fid:04d}.png"
        lines.append(" ".join([str(fid), *(repr(v) for v in r["qvec"]), *(repr(v) for v in r["tvec"]),
                               str(r["camera_id"]), name]))
    (args.output / "images.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(frame_ids)} views to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
