#!/usr/bin/env python
"""What the near plane removes between 0.05 and 0.2, and where it cuts the structure (Section 4.1). CPU only.

    python scripts/near_plane_band.py --out <dir> [--metres-per-unit 830]

For every checkpoint and every held-out camera (and, for reference, every training camera), the Gaussians whose centre
projects inside the image are binned by view depth z: (0, 0.05], (0.05, 0.1], (0.1, 0.2], and counted (all; opacity
> 0.5; opacity sum). Each opaque Gaussian of the band (0.05, 0.2] also gets
  * a class: that of the nearest opaque (> 0.5) Gaussian of the joint model (seed 29) when it is within
    --label-radius, otherwise "far from structure";
  * the distance to the nearest opaque structural (deck, cable, tower, foundation) Gaussian of the joint model.
Structure cut by the plane: for every camera, the smallest view depth of an opaque structural Gaussian of the joint
model inside the image and the number of such Gaussians with z <= 0.2 (structure_clipping.tsv, also used by
near_plane_rule_sensitivity.py). Metres: the 1200 m main span measures 1.444 units, so one unit is about 830 m.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from paths import checkpoint  # noqa: E402

CKPTS = {m: checkpoint(m) for m in ("plain_s29", "plain_s43", "plain_s17", "rgb_s29", "rgb_s43", "rgb_s17", "joint_s29")}
BANDS = ((0.0, 0.05), (0.05, 0.1), (0.1, 0.2))
NAMES = {0: "background", 1: "deck", 2: "cable", 3: "tower", 4: "foundation"}


def project(means, cam):
    w2c = cam.world_to_camera.double().numpy()
    xc = means @ w2c[:3, :3].T + w2c[:3, 3]
    z = xc[:, 2]
    K = cam.K.double().numpy()
    zz = np.maximum(z, 1e-12)
    u = K[0, 0] * xc[:, 0] / zz + K[0, 2]
    v = K[1, 1] * xc[:, 1] / zz + K[1, 2]
    inside = (z > 0) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
    return z, inside


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metres-per-unit", type=float, default=830.0)
    ap.add_argument("--label-radius", type=float, default=0.02)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from scipy.spatial import cKDTree
    from icshm.data.dataset import load_dataset
    from icshm.data.splits import load_split
    from icshm.geometry.cameras import apply_scene_transform, normalize_scene
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    cfg = resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig))
    ds = load_dataset(cfg)
    split = load_split(REPO / "splits/stage1_primary.json", expected_manifest_sha256=ds.manifest.sha256)
    tr = normalize_scene(ds.cameras.cameras)
    cams = {f: apply_scene_transform(c, tr) for f, c in ds.cameras.cameras.items()}
    sets = {"val_interpolation": list(split.val_interpolation), "val_extrapolation": list(split.val_extrapolation),
            "train": sorted(set(split.train_labeled) | set(split.train_unlabeled))}
    M = a.metres_per_unit

    c0 = torch.load(CKPTS["joint_s29"], map_location="cpu", weights_only=False)
    cm = c0["model_state"]["means"].double().numpy()
    co = torch.sigmoid(c0["model_state"]["opacities"].double().flatten()).numpy()
    cl = c0["semantic_state"]["logits"].argmax(1).numpy()
    op = co > 0.5
    tree_all = cKDTree(cm[op]); lab_all = cl[op]
    struct = op & (cl > 0)
    tree_struct = cKDTree(cm[struct]); sm = cm[struct]

    rows, summary, clip_rows = [], {}, []
    for name, path in CKPTS.items():
        s = torch.load(path, map_location="cpu", weights_only=False)["model_state"]
        m = s["means"].double().numpy(); o = torch.sigmoid(s["opacities"].double().flatten()).numpy()
        per = {}
        for sub, ids in sets.items():
            for f in ids:
                z, ins = project(m, cams[f])
                rec = {"model": name, "set": sub, "frame": f}
                for lo, hi in BANDS:
                    sel = ins & (z > lo) & (z <= hi)
                    rec[f"n_{lo}_{hi}"] = int(sel.sum()); rec[f"nop_{lo}_{hi}"] = int((sel & (o > 0.5)).sum())
                    rec[f"opsum_{lo}_{hi}"] = round(float(o[sel].sum()), 3)
                band = ins & (z > 0.05) & (z <= 0.2) & (o > 0.5)
                if band.any():
                    d, j = tree_all.query(m[band]); ds_, _ = tree_struct.query(m[band])
                    labs = np.where(d <= a.label_radius, lab_all[j], -1)
                    for k, nm in list(NAMES.items()) + [(-1, "far_from_structure")]:
                        rec[f"band_opaque_{nm}"] = int((labs == k).sum())
                    rec["band_opaque_median_dist_to_structure_m"] = round(float(np.median(ds_)) * M, 1)
                    rec["band_opaque_min_dist_to_structure_m"] = round(float(ds_.min()) * M, 1)
                else:
                    for k, nm in list(NAMES.items()) + [(-1, "far_from_structure")]:
                        rec[f"band_opaque_{nm}"] = 0
                    rec["band_opaque_median_dist_to_structure_m"] = rec["band_opaque_min_dist_to_structure_m"] = ""
                rows.append(rec); per.setdefault(sub, []).append(rec)
        summary[name] = {sub: {k: round(statistics.fmean(r[k] for r in rs), 2) for k in rs[0]
                               if k.startswith(("n_", "nop_", "band_opaque_")) and not k.endswith("_m")}
                         | {"frames_with_opaque_in_band": sum(r["nop_0.05_0.1"] + r["nop_0.1_0.2"] > 0 for r in rs)}
                         for sub, rs in per.items()}
        print(name, json.dumps({sub: {k: v for k, v in d.items() if k.startswith(("nop", "frames"))} for sub, d in summary[name].items()}), flush=True)
    # clipping of structure (opaque structural Gaussians of the joint model) per camera
    for sub, ids in sets.items():
        for f in ids:
            z, ins = project(sm, cams[f])
            zi = z[ins]
            clip_rows.append({"set": sub, "frame": f, "structural_in_view": int(ins.sum()),
                              "min_structural_depth": round(float(zi.min()), 4) if zi.size else "",
                              "min_structural_depth_m": round(float(zi.min()) * M, 1) if zi.size else "",
                              "structural_culled_at_0.2": int((zi <= 0.2).sum()),
                              "structural_culled_at_0.127": int((zi <= 0.127).sum()),
                              "structural_culled_at_0.3": int((zi <= 0.3).sum())})
    with open(a.out / "band_per_camera.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
    with open(a.out / "structure_clipping.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(clip_rows[0]), delimiter="\t"); w.writeheader(); w.writerows(clip_rows)
    clip_sum = {}
    for sub in sets:
        rs = [r for r in clip_rows if r["set"] == sub and r["min_structural_depth"] != ""]
        rs.sort(key=lambda r: r["min_structural_depth"])
        clip_sum[sub] = {"cameras": len(rs), "cameras_with_structure_culled_at_0.2": sum(r["structural_culled_at_0.2"] > 0 for r in rs),
                         "cameras_with_structure_culled_at_0.3": sum(r["structural_culled_at_0.3"] > 0 for r in rs),
                         "closest_5": [(r["frame"], r["min_structural_depth"], r["min_structural_depth_m"], r["structural_culled_at_0.2"]) for r in rs[:5]],
                         "median_min_structural_depth_m": round(statistics.median(r["min_structural_depth_m"] for r in rs), 1)}
    (a.out / "band_summary.json").write_text(json.dumps({"metres_per_unit": M, "label_radius": a.label_radius,
                                                       "band_summary": summary, "structure_clipping": clip_sum,
                                                       "checkpoints": {k: str(v) for k, v in CKPTS.items()}}, indent=1) + "\n")
    print(json.dumps(clip_sum, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
