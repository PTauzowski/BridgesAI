#!/usr/bin/env python
"""How many Gaussians lie just in front of each camera? (Section 4.1) CPU only.

    python scripts/count_gaussians_near_cameras.py --checkpoint <step_30000.pt> [...] --output <file.json>

For every checkpoint and every camera of the split, in the normalised scene frame: a Gaussian counts as "in front
within d" when its centre has a view depth 0 < z <= d and projects inside the 1320 x 989 image. Reported for d = 0.01,
0.05, 0.1 and 0.2: the number of Gaussians, the number with an opacity above 0.5, and the sum of the opacities; then the
mean, median and maximum over the cameras of each set. No image or annotation is read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from icshm.data.dataset import load_dataset  # noqa: E402
from icshm.data.splits import load_split  # noqa: E402
from icshm.geometry.cameras import apply_scene_transform, normalize_scene  # noqa: E402
from icshm.utils.config import DatasetConfig, load_config, resolve_config  # noqa: E402

DEPTHS = (0.01, 0.05, 0.1, 0.2)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def counts_for_camera(means: torch.Tensor, opacity: torch.Tensor, camera) -> dict:
    w2c = camera.world_to_camera.to(torch.float64)
    cam = means @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    K = camera.K.to(torch.float64)
    front = z > 0
    u = K[0, 0] * cam[:, 0] / z.clamp_min(1e-12) + K[0, 2]
    v = K[1, 1] * cam[:, 1] / z.clamp_min(1e-12) + K[1, 2]
    inside = front & (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
    out = {}
    for d in DEPTHS:
        sel = inside & (z <= d)
        out[str(d)] = {"n": int(sel.sum()), "n_opacity_gt_0.5": int((sel & (opacity > 0.5)).sum()),
                       "opacity_sum": round(float(opacity[sel].sum()), 3)}
    return out


def summarise(per_camera: dict, ids: list) -> dict:
    summary = {}
    for d in DEPTHS:
        for key in ("n", "n_opacity_gt_0.5", "opacity_sum"):
            values = [per_camera[i][str(d)][key] for i in ids]
            summary[f"{d}/{key}"] = {"mean": round(statistics.fmean(values), 2),
                                     "median": round(statistics.median(values), 2), "max": max(values),
                                     "argmax_frame": ids[values.index(max(values))]}
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--dataset-config", type=Path, default=REPO / "configs/dataset/icshm2026.yaml")
    parser.add_argument("--split-path", type=Path, default=REPO / "splits/stage1_primary.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = resolve_config(load_config(args.dataset_config, DatasetConfig))
    dataset = load_dataset(cfg)
    split = load_split(args.split_path, expected_manifest_sha256=dataset.manifest.sha256)
    transform = normalize_scene(dataset.cameras.cameras)
    cameras = {fid: apply_scene_transform(cam, transform) for fid, cam in dataset.cameras.cameras.items()}
    sets = {"train": list(split.train_labeled) + list(split.train_unlabeled),
            "val_interpolation": list(split.val_interpolation), "val_extrapolation": list(split.val_extrapolation)}

    result = {"depths": DEPTHS, "camera_sets": {k: len(v) for k, v in sets.items()},
              "definition": "centre at view depth 0 < z <= d, projecting inside the image; normalised scene units",
              "split_sha256": split.sha256, "script_sha256": _sha256(Path(__file__)), "checkpoints": {}}
    for path in args.checkpoint:
        state = torch.load(path, map_location="cpu", weights_only=False)["model_state"]
        means = state["means"].to(torch.float64)
        opacity = torch.sigmoid(state["opacities"].to(torch.float64).flatten())
        per_camera = {fid: counts_for_camera(means, opacity, cameras[fid]) for ids in sets.values() for fid in ids}
        entry = {"sha256": _sha256(path), "num_gaussians": int(means.shape[0]),
                 "summary": {name: summarise(per_camera, ids) for name, ids in sets.items()},
                 "per_camera": {str(k): v for k, v in per_camera.items()}}
        result["checkpoints"][path.stem] = entry
        print(path.stem, entry["num_gaussians"])
        for name in sets:
            s = entry["summary"][name]
            print(f"  {name:18s}" + "  ".join(f"d={d}: mean {s[f'{d}/n']['mean']:.1f} max {s[f'{d}/n']['max']}"
                                              for d in DEPTHS))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
