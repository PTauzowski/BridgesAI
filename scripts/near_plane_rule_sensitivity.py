#!/usr/bin/env python
r"""Table 4: sensitivity of the near-plane rule to its two quantiles (CPU only).

    python scripts/near_plane_rule_sensitivity.py --clipping <near_plane_band.py output>/structure_clipping.tsv \
        --export-ply $WORK/export/points3D.ply --second-split-points <make_second_split.py work dir>/init_points_second.npz \
        --output <file.tsv>

The rule (Section 3.6): per training camera, a quantile of the view depths of the initial sparse points that project
inside the image; then a quantile over the training cameras. The paper uses 1 % and 5 %. Here the inner quantile is
0.5 %, 1 %, 2 %, 5 % and the outer statistic the minimum, 1 %, 5 %, 10 %, 25 %, for the first and the second split.
Metres: 830 m per unit of the first split; the unit of the second split is slightly larger.
Held-out views whose structure lies closer than the plane (first split): from structure_clipping.tsv, the smallest view
depth of an opaque structural Gaussian of the joint model (seed 29) inside each held-out image; for both splits also the
held-out views whose nearest sparse point inside the image is closer.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

M_PER_UNIT = 830.0
QIN = (0.005, 0.01, 0.02, 0.05)
OUTER = (("min", 0.0), ("p1", 1.0), ("p5", 5.0), ("p10", 10.0), ("p25", 25.0))


def view_depths(points, cam):
    w2c = cam.world_to_camera.double().numpy()
    pc = points @ w2c[:3, :3].T + w2c[:3, 3]
    K = cam.K.double().numpy()
    z = pc[:, 2]
    f = z > 1e-9
    u = K[0, 0] * pc[f, 0] / z[f] + K[0, 2]
    v = K[1, 1] * pc[f, 1] / z[f] + K[1, 2]
    inside = (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
    return z[f][inside]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clipping", type=Path, required=True)
    ap.add_argument("--export-ply", type=Path, required=True, help="points3D.ply of the baseline export")
    ap.add_argument("--second-split-points", type=Path, required=True, help="init_points_second.npz of make_second_split.py")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    from near_plane_rule import read_ply_xyz
    from icshm.data.dataset import load_dataset
    from icshm.geometry.cameras import Camera, apply_scene_transform, normalize_scene  # noqa: F401
    from icshm.geometry import cameras as C
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    cfg = resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig))
    ds = load_dataset(cfg)
    allc = ds.cameras.cameras
    clip = {int(r["frame"]): float(r["min_structural_depth"]) for r in csv.DictReader(open(a.clipping), delimiter="\t")
            if r["set"].startswith("val_")}
    rows, summary = [], {}
    for name, split_path, init in (("first", "splits/stage1_primary.json", "all"), ("second", "splits/revision_split_b.json", "train")):
        s = json.loads((REPO / split_path).read_text())["sets"]
        train = sorted(set(s["train_labeled"]) | set(s["train_unlabeled"]))
        held = sorted(set(s["val_interpolation"]) | set(s["val_extrapolation"]))
        tr = normalize_scene(allc if init == "all" else {f: allc[f] for f in train})
        cams = {f: apply_scene_transform(c, tr) for f, c in allc.items()}
        if name == "first":
            pts = read_ply_xyz(a.export_ply)
        else:
            npz = np.load(a.second_split_points)
            assert abs(float(npz["scale"]) - float(tr.scale)) < 1e-12
            pts = npz["points_normalised"].astype(np.float64)
        unit_m = M_PER_UNIT * (normalize_scene(allc).scale / tr.scale)
        depths = {f: view_depths(pts, cams[f]) for f in train}
        held_min_sparse = {f: float(view_depths(pts, cams[f]).min()) for f in held}
        summary[name] = {"n_train": len(train), "n_points": int(len(pts)), "metres_per_unit": unit_m}
        for q in QIN:
            per_cam = np.array([np.quantile(d, q) for d in depths.values() if d.size])
            for oname, p in OUTER:
                val = float(per_cam.min()) if p == 0 else float(np.percentile(per_cam, p))
                r = {"split": name, "inner_quantile": q, "outer_statistic": oname, "rule_units": f"{val:.5f}",
                     "rule_m": f"{val * unit_m:.1f}", "rule_first_split_units": f"{val * unit_m / M_PER_UNIT:.5f}",
                     "heldout_sparse_closer": sum(v < val for v in held_min_sparse.values()),
                     "n_heldout": len(held)}
                if name == "first":
                    r["heldout_structure_closer"] = sum(clip[f] < val for f in held)
                    r["heldout_structure_closer_interp"] = sum(clip[f] < val for f in s["val_interpolation"])
                    r["heldout_structure_closer_extrap"] = sum(clip[f] < val for f in s["val_extrapolation"])
                rows.append(r)
    cols = ["split", "inner_quantile", "outer_statistic", "rule_units", "rule_m", "rule_first_split_units", "n_heldout",
            "heldout_sparse_closer", "heldout_structure_closer", "heldout_structure_closer_interp",
            "heldout_structure_closer_extrap"]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", restval="")
        w.writeheader(); w.writerows(rows)
    a.output.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    print(open(a.output).read()); print(summary)


if __name__ == "__main__":
    main()
