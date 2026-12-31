#!/usr/bin/env python
"""Measures for point clouds of the bridge that need no reference scan (Table 16). CPU only.

    python scripts/bridge_cloud_measures.py --out <dir>

Clouds, all in the normalised scene frame:
  isenet         ISENet cloud (runners/18_multi_view_stereo.sh) divided by the scale of its scene (ratio of the
                 translation norms of image 100 in the ISENet scene and in the baseline export)
  colmap         COLMAP dense cloud of the 328 training images (same runner)
  ours_plain_s29, ours_rgb_s29   centres of the Gaussians with opacity > 0.5
Reference points: the initial structure-from-motion points seen in at least two training images.

 (a) Completeness(tau): share of the reference points with a cloud point within tau (normalised units),
     tau in {0.005, 0.01, 0.02}.
 (b) Label recall on the 60 held-out views: every cloud point that projects inside the image marks one pixel;
     recall_c = marked pixels of class c / pixels of class c ("structural" = classes 1-4 pooled);
     background_share = marked background pixels / marked pixels. Recall grows with the number of points, so it is
     also given for every cloud subsampled to the size of the smallest cloud (seed 0).
 (c) Number of points; share outside the box of the 400 camera centres; share outside the box of the 1st to 99th
     percentiles of the reference points, padded by 10 % of its extent per axis.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from paths import EXPORT, RUNS, checkpoint  # noqa: E402

ISENET_PLY = RUNS / "mvs/bridge_test/isenet_bridge.ply"
ISENET_CAM = RUNS / "mvs/bridge_scene/bridge/cams/00000100_cam.txt"
EXPORT_IMAGES = EXPORT / "sparse/0/images.txt"
COLMAP_PLY = RUNS / "mvs/colmap_bridge/bridge_fused_normalized.ply"
SFM_POINTS = RUNS / "mvs/colmap_bridge/sparse/points3D.txt"
CKPTS = {"ours_plain_s29": checkpoint("plain_s29"), "ours_rgb_s29": checkpoint("rgb_s29")}
TAUS = (0.005, 0.01, 0.02)
CLASSES = {1: "deck", 2: "cable", 3: "tower", 4: "foundation"}


def isenet_scale() -> float:
    E = np.array(list(map(float, ISENET_CAM.read_text().split()[1:17]))).reshape(4, 4)
    lines = [l for l in EXPORT_IMAGES.read_text().splitlines() if not l.startswith("#")]  # keep empty POINTS2D lines
    rows = [l.split() for l in lines[0::2] if l.strip()]
    row = [r for r in rows if r[0] == "100"][0]
    t = np.array(list(map(float, row[5:8])))
    return float(np.linalg.norm(E[:3, 3]) / np.linalg.norm(t))


def load_clouds(transform, args) -> dict:
    import torch
    from colmap_mvs import _read_ply_xyzrgb
    clouds = {}
    xyz, _ = _read_ply_xyzrgb(ISENET_PLY)
    s = isenet_scale()
    clouds["isenet"] = xyz / s
    clouds["_isenet_scale"] = s
    clouds["colmap"], _ = _read_ply_xyzrgb(COLMAP_PLY)
    for name, path in CKPTS.items():
        st = torch.load(path, map_location="cpu", weights_only=False)["model_state"]
        op = torch.sigmoid(st["opacities"].double().flatten()).numpy()
        clouds[name] = st["means"].double().numpy()[op > 0.5]
    return clouds


def sfm_reference(transform) -> np.ndarray:
    pts = np.array([[float(v) for v in l.split()[1:4]] for l in SFM_POINTS.read_text().splitlines()
                    if l and not l.startswith("#")])
    center = transform.center.double().numpy()
    return (pts - center) * float(transform.scale)


def completeness(cloud: np.ndarray, ref: np.ndarray) -> dict:
    from scipy.spatial import cKDTree
    d, _ = cKDTree(cloud).query(ref, k=1, workers=-1)
    return {str(t): float((d <= t).mean()) for t in TAUS} | {"median_dist": float(np.median(d))}


def coverage(cloud: np.ndarray, views: list) -> dict:
    out = {}
    for subset in ("val_interpolation", "val_extrapolation"):
        gt_px = {c: 0 for c in (0, 1, 2, 3, 4)}
        cov_px = {c: 0 for c in (0, 1, 2, 3, 4)}
        for fid, sub, w2c, K, H, W, sem, valid in views:
            if sub != subset:
                continue
            pc = cloud @ w2c[:3, :3].T + w2c[:3, 3]
            z = pc[:, 2]
            front = z > 1e-9
            u = np.floor(K[0, 0] * pc[front, 0] / z[front] + K[0, 2]).astype(np.int64)
            v = np.floor(K[1, 1] * pc[front, 1] / z[front] + K[1, 2]).astype(np.int64)
            ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            covered = np.zeros((H, W), dtype=bool)
            covered[v[ok], u[ok]] = True
            covered &= valid
            for c in gt_px:
                m = (sem == c) & valid
                gt_px[c] += int(m.sum())
                cov_px[c] += int((m & covered).sum())
        struct_gt = sum(gt_px[c] for c in CLASSES)
        struct_cov = sum(cov_px[c] for c in CLASSES)
        total_cov = sum(cov_px.values())
        out[subset] = {"recall_structural": struct_cov / max(struct_gt, 1),
                       **{f"recall_{CLASSES[c]}": cov_px[c] / max(gt_px[c], 1) for c in CLASSES},
                       "background_share_of_covered": cov_px[0] / max(total_cov, 1),
                       "covered_fraction_of_valid": total_cov / max(sum(gt_px.values()), 1)}
    return out


def outliers(cloud: np.ndarray, cam_centres: np.ndarray, ref: np.ndarray) -> dict:
    lo, hi = cam_centres.min(0), cam_centres.max(0)
    out_cam = ~np.all((cloud >= lo) & (cloud <= hi), axis=1)
    rlo, rhi = np.percentile(ref, 1, axis=0), np.percentile(ref, 99, axis=0)
    pad = 0.1 * (rhi - rlo)
    out_sfm = ~np.all((cloud >= rlo - pad) & (cloud <= rhi + pad), axis=1)
    return {"points": int(len(cloud)), "outside_camera_box": float(out_cam.mean()), "outside_sfm_box": float(out_sfm.mean())}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset-config", type=Path, default=REPO / "configs/dataset/icshm2026.yaml")
    p.add_argument("--split-path", type=Path, default=REPO / "splits/stage1_primary.json")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from icshm.data.dataset import load_dataset
    from icshm.data.splits import load_split
    from icshm.geometry.cameras import apply_scene_transform, normalize_scene
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    cfg = resolve_config(load_config(a.dataset_config, DatasetConfig))
    dataset = load_dataset(cfg)
    split = load_split(a.split_path, expected_manifest_sha256=dataset.manifest.sha256)
    transform = normalize_scene(dataset.cameras.cameras)
    cams = {fid: apply_scene_transform(c, transform) for fid, c in dataset.cameras.cameras.items()}
    cam_centres = np.array([-c.world_to_camera[:3, :3].double().numpy().T @ c.world_to_camera[:3, 3].double().numpy()
                            for c in cams.values()])
    ref = sfm_reference(transform)
    clouds = load_clouds(transform, a)
    scale = clouds.pop("_isenet_scale")
    print(f"clouds loaded in {time.time() - t0:.0f} s:", {k: len(v) for k, v in clouds.items()}, "isenet scale", scale, flush=True)

    views = []
    for sub in ("val_interpolation", "val_extrapolation"):
        for fid in getattr(split, sub):
            s = dataset.get(fid)
            c = cams[fid]
            views.append((fid, sub, c.world_to_camera.double().numpy(), c.K.double().numpy(), c.height, c.width,
                          s.semantic.numpy(), s.valid.numpy()))
    print(f"{len(views)} held-out views loaded ({time.time() - t0:.0f} s)", flush=True)

    n_min = min(len(v) for v in clouds.values())
    rng = np.random.default_rng(0)
    result = {"definitions": __doc__, "isenet_scale": scale, "reference_points": int(len(ref)), "equal_n": n_min,
              "clouds": {}}
    for name, cloud in clouds.items():
        r = {"outliers": outliers(cloud, cam_centres, ref), "sfm_completeness": completeness(cloud, ref),
             "coverage_full": coverage(cloud, views)}
        sub = cloud[rng.choice(len(cloud), n_min, replace=False)] if len(cloud) > n_min else cloud
        r["coverage_equal_n"] = coverage(sub, views)
        r["sfm_completeness_equal_n"] = completeness(sub, ref)
        result["clouds"][name] = r
        print(name, json.dumps(r)[:400], f"({time.time() - t0:.0f} s)", flush=True)
    (a.out / "proxies.json").write_text(json.dumps(result, indent=1) + "\n")

    lines = ["cloud\tpoints\tout_cam_box\tout_sfm_box\tcompl_0.005\tcompl_0.01\tcompl_0.02\tcompl_0.01_eqN\t"
             "subset\trecall_struct\trecall_deck\trecall_cable\trecall_tower\trecall_found\tbg_share\t"
             "recall_struct_eqN\trecall_cable_eqN\tbg_share_eqN"]
    for name, r in result["clouds"].items():
        o, c, ce = r["outliers"], r["sfm_completeness"], r["sfm_completeness_equal_n"]
        for subset in ("val_interpolation", "val_extrapolation"):
            cf, cq = r["coverage_full"][subset], r["coverage_equal_n"][subset]
            lines.append("\t".join([name, str(o["points"]), f"{o['outside_camera_box']:.4f}", f"{o['outside_sfm_box']:.4f}",
                                    f"{c['0.005']:.4f}", f"{c['0.01']:.4f}", f"{c['0.02']:.4f}", f"{ce['0.01']:.4f}", subset,
                                    f"{cf['recall_structural']:.4f}", f"{cf['recall_deck']:.4f}", f"{cf['recall_cable']:.4f}",
                                    f"{cf['recall_tower']:.4f}", f"{cf['recall_foundation']:.4f}",
                                    f"{cf['background_share_of_covered']:.4f}", f"{cq['recall_structural']:.4f}",
                                    f"{cq['recall_cable']:.4f}", f"{cq['background_share_of_covered']:.4f}"]))
    (a.out / "proxies.tsv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
