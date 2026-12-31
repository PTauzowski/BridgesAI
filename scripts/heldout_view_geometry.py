#!/usr/bin/env python
"""How far the held-out views lie from the training cameras (Section 3.2), and the constants of the footprint regulariser
(Section 3.5). CPU only.

    python scripts/heldout_view_geometry.py --out <dir> [--metres-per-unit 830]

View geometry: for every held-out view, the distance from its camera centre to the nearest training camera (units and
metres), the angle between the two viewing directions, and the smallest angle to any training camera; minimum, median
and maximum per set. Training cameras = the labelled and unlabelled training frames of the first split.
Regulariser: the values every RGB model stored when the term was switched on (its weight lambda_B, the reference RGB
loss and the penalty mass), read from the checkpoints.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from paths import SEEDS, checkpoint  # noqa: E402

RGB_MODELS = {f"s{s}": checkpoint(f"rgb_s{s}") for s in SEEDS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metres-per-unit", type=float, default=830.0)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    from icshm.data.dataset import load_dataset
    from icshm.data.splits import load_split
    from icshm.geometry.cameras import apply_scene_transform, normalize_scene
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    ds = load_dataset(resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig)))
    sp = load_split(REPO / "splits/stage1_primary.json", expected_manifest_sha256=ds.manifest.sha256)
    tr = normalize_scene(ds.cameras.cameras)
    cam = {f: apply_scene_transform(c, tr) for f, c in ds.cameras.cameras.items()}

    def centre_dir(c):
        w = c.world_to_camera.double().numpy()
        return -w[:3, :3].T @ w[:3, 3], w[2, :3] / np.linalg.norm(w[2, :3])
    train = sorted(set(sp.train_labeled) | set(sp.train_unlabeled))
    TC = np.stack([centre_dir(cam[f])[0] for f in train]); TD = np.stack([centre_dir(cam[f])[1] for f in train])
    rows, summ = ["set\tframe\tnearest_train\tdist_units\tdist_m\tangle_to_nearest_deg\tmin_angle_any_train_deg"], {}
    for s in ("val_interpolation", "val_extrapolation"):
        vals = []
        for f in getattr(sp, s):
            c, d = centre_dir(cam[f])
            dist = np.linalg.norm(TC - c, axis=1); j = int(np.argmin(dist))
            ang = np.degrees(np.arccos(np.clip(TD @ d, -1, 1)))
            vals.append((dist[j], ang[j], ang.min()))
            rows.append(f"{s}\t{f}\t{train[j]}\t{dist[j]:.4f}\t{dist[j] * a.metres_per_unit:.1f}\t{ang[j]:.2f}\t{ang.min():.2f}")
        v = np.array(vals)
        summ[s] = {k: {"min": float(v[:, i].min()), "median": float(np.median(v[:, i])), "max": float(v[:, i].max())}
                   for i, k in enumerate(("dist_units", "angle_to_nearest_deg", "min_angle_any_train_deg"))}
        summ[s]["dist_m_median"] = float(np.median(v[:, 0]) * a.metres_per_unit)
    (a.out / "heldout_view_geometry.tsv").write_text("\n".join(rows) + "\n")
    out = {"metres_per_unit": a.metres_per_unit, "train_cameras": len(train), "view_geometry": summ, "regulariser": {}}
    for seed, p in RGB_MODELS.items():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        st = ck.get("sampling_bound_state") or {}
        flat = {k: (float(v) if isinstance(v, (int, float)) or (torch.is_tensor(v) and v.numel() == 1) else None)
                for k, v in st.items()} if isinstance(st, dict) else {}
        rec = {k: v for k, v in flat.items() if v is not None}
        rec["keys"] = sorted(st.keys()) if isinstance(st, dict) else str(type(st))
        if rec.get("lambda_b") is not None:
            for ref in ("reference_rgb", "reference_rgb_loss", "rgb_reference"):
                if ref in rec:
                    rec["initial_LB_over_LRGB"] = "strength_ratio by construction (lambda_b * mass / reference_rgb)"
        out["regulariser"][seed] = rec
    (a.out / "heldout_view_geometry.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
