#!/usr/bin/env python
"""Render-only steps on trained checkpoints: the near-plane analysis (Table 3), image, depth, opacity and label maps.
All renders use the evaluator's pinhole space (undistorted images) and change nothing but the near plane.

  nearplane   what the near plane removes and what it costs (Sections 3.12 and 4.1, Table 3) for the plain, RGB and
              joint models with and without the opacity reset, on the 60 held-out views, planes 0.05, 0.10,
              0.184914 (the rule) and 0.2 against 0.01.
    AFFECTED pixels: the Gaussians whose camera depth is below the plane are rendered alone at near 0.01; an annotated
      pixel is affected when their accumulated opacity exceeds 0.5. This counts occluding artefacts as well as
      structure, so it is not a loss by itself.
    FRONT-DEPTH BAND of an affected pixel: the depth band in which that front opacity first exceeds 0.5
      (0.01-0.05, 0.05-0.10, 0.10-0.185, 0.185-0.2 units; 8-41, 41-83, 83-153, 153-166 m at 830 m per unit).
    CAMERA-TO-MEMBER distance of a view and class: the 5th percentile of the view depth of the opaque Gaussians of the
      joint model (seed 29) labelled with that class.
    LABEL TRANSITIONS (joint models): among the annotated pixels of each class, correct at 0.01 and wrong at the
      plane, and wrong at 0.01 and correct at the plane.
    QUALITY: per view the pixel count and the sum of squared errors on all valid and on structure pixels, PSNR, and
      for the joint models the 5x5 confusion matrix, recall and IoU per class.
  save        RGB renders (8-bit PNG) of listed frames at one near plane, e.g. the 228 labelled training views.
  maps        RGB, expected depth and accumulated opacity (and label maps of joint models) of the held-out views.
  labels      label maps (PNG) and per-view confusion matrices of a joint checkpoint for the held-out views.

    python scripts/render_views.py nearplane --output-dir <dir> [--models all|paper|reset|names]
    python scripts/render_views.py save --model rgb_s29 --frames train_labeled --near 0.2 --output-dir <dir>
    python scripts/render_views.py labels --model joint_stop10k_s29 --near 0.2 --output-dir <dir>
Model names and checkpoint locations: scripts/paths.py.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from paths import PAPER_MODELS, RESET_MODELS, arm_config, checkpoint, train_config  # noqa: E402

EXTRA_CK, EXTRA_ARM = {}, {}   # checkpoints given on the command line


def ckpt(model_name):
    return EXTRA_CK.get(model_name) or checkpoint(model_name)


NEARS = (0.01, 0.05, 0.1, 0.184914, 0.2)
BANDS = (0.05, 0.1, 0.184914, 0.2)
CLASSES = {1: "deck", 2: "cable", 3: "tower", 4: "foundation"}
M_PER_UNIT = 830.0


def setup(split_path):
    from icshm.data.dataset import load_dataset
    from icshm.data.splits import load_split
    from icshm.geometry.cameras import normalize_scene
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    cfg = resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig))
    ds = load_dataset(cfg)
    split = load_split(REPO / split_path, expected_manifest_sha256=ds.manifest.sha256)
    return ds, split, normalize_scene(ds.cameras.cameras)


def load(model_name, device):
    from icshm.export.checkpoint_renderer import load_for_rendering
    seed = int(model_name.rsplit("_s", 1)[1])
    arm = EXTRA_ARM.get(model_name) or arm_config(model_name)
    return load_for_rendering(ckpt(model_name), train_config(seed), arm, device)


def with_near(loaded, near):
    out = copy.copy(loaded)
    be = copy.copy(loaded.backend_cfg)
    object.__setattr__(be, "near_plane", float(near))
    out.backend_cfg = be
    return out


def render_all(loaded, camera, transform, near):
    """-> rgb [H,W,3] float, class ids [H,W] uint8, alpha [H,W]"""
    from icshm.export.checkpoint_renderer import render_pinhole
    from icshm.geometry.cameras import apply_scene_transform
    from icshm.model.render import render
    ld = with_near(loaded, near)
    with torch.inference_mode():
        rgb, cls = render_pinhole(ld, camera, transform)
        alpha = render(ld.model, apply_scene_transform(camera, transform), ld.backend_cfg,
                       sh_degree_active=ld.backend_cfg.sh_degree_max).alpha.detach().cpu().numpy()
    return rgb, cls, alpha


def band_alpha(loaded, camera, transform, below):
    """Accumulated opacity of the Gaussians with camera depth < `below`, rendered alone at near 0.01."""
    from icshm.geometry.cameras import apply_scene_transform
    from icshm.model.render import render
    ld = with_near(loaded, 0.01)
    cam = apply_scene_transform(camera, transform)
    m = ld.model
    w2c = cam.world_to_camera.to(m.means.device, m.means.dtype)
    z = m.means @ w2c[:3, :3].T[:, 2] + w2c[2, 3]
    keep = z < below
    op = m.opacity_logits
    saved = op.data.clone()
    try:
        with torch.no_grad():
            op.data[~keep.view(-1)] = -1e4
        with torch.inference_mode():
            a = render(m, cam, ld.backend_cfg, sh_degree_active=ld.backend_cfg.sh_degree_max).alpha.detach().cpu().numpy()
    finally:
        with torch.no_grad():
            op.data.copy_(saved)
    return a


def psnr(pred, target, mask):
    if mask.sum() == 0:
        return float("nan")
    mse = float(((pred - target) ** 2)[mask].mean())
    return float(-10 * np.log10(max(mse, 1e-12)))


def member_distances(ds, tr, frames, opacity_min=0.5):
    """Camera-to-member distance per held-out view and class: the 5th percentile of the view depth of the opaque
    (> opacity_min) Gaussians of the joint model of seed 29 that carry that class (argmax of its class scores) and project
    inside the image. A property of the camera and the structure, independent of the model being evaluated and of
    any near plane (metres at 830 m per unit)."""
    from icshm.geometry.cameras import apply_scene_transform
    ck = torch.load(ckpt("joint_s29"), map_location="cpu", weights_only=False)
    st = ck["model_state"]
    means = st["means"].double().numpy()
    keep = torch.sigmoid(st["opacities"].double().flatten()).numpy() > opacity_min
    cls = ck["semantic_state"]["logits"].argmax(1).numpy()
    means, cls = means[keep], cls[keep]
    out = {}
    for fid in frames:
        c = apply_scene_transform(ds.cameras.cameras[fid], tr)
        w2c = c.world_to_camera.double().numpy(); K = c.K.double().numpy()
        pc = means @ w2c[:3, :3].T + w2c[:3, 3]; z = pc[:, 2]; f = z > 1e-9
        u = K[0, 0] * pc[f, 0] / z[f] + K[0, 2]; v = K[1, 1] * pc[f, 1] / z[f] + K[1, 2]
        ins = (u >= 0) & (u < c.width) & (v >= 0) & (v < c.height)
        zz, cc = z[f][ins], cls[f][ins]
        out[fid] = {n: (float(np.percentile(zz[cc == k], 5)) * M_PER_UNIT if (cc == k).sum() >= 20 else None)
                    for k, n in CLASSES.items()}
        st_ = zz[cc > 0]
        out[fid]["structure"] = float(np.percentile(st_, 5)) * M_PER_UNIT if len(st_) >= 20 else None
    return out


def dist_bin(m):
    if m is None:
        return "none"
    return "<150m" if m < 150 else "150-250m" if m < 250 else "250-400m" if m < 400 else ">400m"


def confusion(gt, pred, valid, k=5):
    g, p = gt[valid].astype(np.int64), pred[valid].astype(np.int64)
    return np.bincount(g * k + p, minlength=k * k).reshape(k, k)


def cmd_nearplane(a):
    """See the module docstring. Names: AFFECTED pixels (front opacity > 0.5 of the Gaussians in front of the plane;
    this can be an occluding artefact as well as structure), FRONT-DEPTH BAND of an affected pixel (depth of the
    Gaussians in front of the plane), CAMERA-TO-MEMBER distance of the view (member_distances), label TRANSITIONS of
    the joint models relative to 0.01 among the ground-truth pixels of each class."""
    ds, split, tr = setup("splits/stage1_primary.json")
    held = [("val_interpolation", f) for f in split.val_interpolation] + [("val_extrapolation", f) for f in split.val_extrapolation]
    out = a.output_dir; out.mkdir(parents=True, exist_ok=True)
    md = member_distances(ds, tr, [f for _, f in held])
    (out / "camera_to_member_m.json").write_text(json.dumps({str(k): v for k, v in md.items()}, indent=1) + "\n")
    affected_rows, quality_rows, trans_rows = [], [], []
    fig_cands = []
    if a.models == "paper":
        models = PAPER_MODELS
    elif a.models == "reset":
        models = list(RESET_MODELS)
    elif a.models in (None, "all"):
        models = PAPER_MODELS + list(RESET_MODELS)
    else:
        models = a.models.split(",")
    for mname in models:
        if not ckpt(mname).exists():
            print(f"{mname}: no checkpoint {ckpt(mname)}, skipped", flush=True); continue
        loaded = load(mname, a.device)
        joint = mname.startswith("joint")
        reset = "yes" if mname in RESET_MODELS else "no"
        for subset, fid in held:
            cam = ds.cameras.cameras[fid]
            s = ds.get(fid)
            target = s.rgb.permute(1, 2, 0).numpy()
            valid = s.valid.numpy().astype(bool)
            gt = s.semantic.numpy()
            struct = valid & (gt > 0)
            renders = {np_: render_all(loaded, cam, tr, np_) for np_ in NEARS}
            bands = {b: band_alpha(loaded, cam, tr, b) for b in BANDS}
            first_band = np.full(gt.shape, -1)
            for k, b in reversed(list(enumerate(BANDS))):
                first_band[bands[b] > 0.5] = k
            base_cls = renders[0.01][1]
            for np_ in NEARS:
                rgb, cls, alpha = renders[np_]
                v3 = valid[..., None].repeat(3, 2); s3 = struct[..., None].repeat(3, 2)
                q = {"model": mname, "reset": reset, "set": subset, "frame": fid, "near": np_,
                     "camera_to_structure_m": md[fid]["structure"],
                     "valid_px": int(valid.sum()), "sse_all": float(((rgb - target) ** 2)[v3].sum()),
                     "structure_px": int(struct.sum()), "sse_structure": float(((rgb - target) ** 2)[s3].sum()),
                     "psnr_all": f"{psnr(rgb, target, v3):.4f}", "psnr_structure": f"{psnr(rgb, target, s3):.4f}",
                     "mean_alpha_structure": f"{alpha[struct].mean():.4f}"}
                if joint:
                    cm = confusion(gt, cls, valid)
                    q["confusion_5x5"] = ";".join(str(int(x)) for x in cm.ravel())
                    for c, n in CLASSES.items():
                        g = valid & (gt == c); p = valid & (cls == c)
                        q[f"recall_{n}"] = f"{(g & p).sum() / g.sum():.4f}" if g.sum() else ""
                        q[f"iou_{n}"] = f"{(g & p).sum() / (g | p).sum():.4f}" if (g | p).sum() else ""
                        q[f"gt_px_{n}"] = int(g.sum())
                        if np_ != 0.01 and g.sum():
                            ok0, ok1 = base_cls == c, cls == c
                            trans_rows.append({"model": mname, "reset": reset, "set": subset, "frame": fid, "near": np_,
                                               "class": n, "gt_px": int(g.sum()),
                                               "correct_to_wrong": int((g & ok0 & ~ok1).sum()),
                                               "wrong_to_correct": int((g & ~ok0 & ok1).sum()),
                                               "camera_to_member_m": md[fid][n],
                                               "distance_bin": dist_bin(md[fid][n])})
                quality_rows.append(q)
            for k, b in enumerate(BANDS):
                aff = bands[b] > 0.5
                for c, n in CLASSES.items():
                    g = valid & (gt == c)
                    if not g.sum():
                        continue
                    r = {"model": mname, "reset": reset, "set": subset, "frame": fid, "near": b, "class": n,
                         "gt_px": int(g.sum()), "affected_px": int((g & aff).sum()),
                         "camera_to_member_m": md[fid][n], "distance_bin": dist_bin(md[fid][n])}
                    for j in range(k + 1):
                        r[f"affected_front_depth_band_{j}"] = int((g & aff & (first_band == j)).sum())
                    affected_rows.append(r)
            if mname == a.figure_model:
                fig_cands.append((int((struct & (bands[0.2] > 0.5)).sum()), subset, fid))
        del loaded
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        print(f"{mname}: done", flush=True)
    write_tsv(out / "nearplane_quality_per_view.tsv", quality_rows)
    write_tsv(out / "nearplane_affected_per_view.tsv", affected_rows)
    write_tsv(out / "nearplane_label_transitions_per_view.tsv", trans_rows)
    summarise(out, quality_rows, affected_rows, trans_rows)
    # figure 1: the views closest to the structure, chosen from geometry before any loss is looked at
    closest = sorted(((md[f]["structure"] or 1e9), sub, f) for sub, f in held)[:4]
    (out / "figure_views.json").write_text(json.dumps({"closest_by_geometry": closest,
                                                       "most_affected_rgb_s29": sorted(fig_cands, reverse=True)[:3]}) + "\n")
    figure(a, ds, tr, [(0, sub, f) for _, sub, f in closest], out, "nearplane_closest_views",
           "views closest to the structure (chosen from geometry beforehand)")
    worst = [c for c in sorted(fig_cands, reverse=True)[:3] if c[0] > 0]
    if worst:
        figure(a, ds, tr, worst, out, "nearplane_most_affected_views", "views where 0.2 affects the most structure pixels")


def write_tsv(path, rows):
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", restval="")
        w.writeheader(); w.writerows(rows)


def summarise(out, quality_rows, affected_rows, trans_rows):
    """Pooled over the views of a set (and of a camera-to-member distance bin): affected share per class and per
    front-depth band; structure PSNR pooled from the per-view SSE and pixel counts; joint recall pooled over pixels;
    label transitions per class."""
    rows = []
    for key in sorted({(r["model"], r["reset"], r["set"], r["near"], r["class"], r["distance_bin"]) for r in affected_rows}):
        rr = [r for r in affected_rows if (r["model"], r["reset"], r["set"], r["near"], r["class"], r["distance_bin"]) == key]
        gt = sum(r["gt_px"] for r in rr)
        row = dict(zip(("model", "reset", "set", "near", "class", "distance_bin"), key))
        row.update(views=len(rr), gt_px=gt, affected_share=f"{sum(r['affected_px'] for r in rr) / gt:.5f}")
        for j, lab in enumerate(("8-41m", "41-83m", "83-153m", "153-166m")):
            k = f"affected_front_depth_band_{j}"
            if any(k in r for r in rr):
                row[f"affected_share_front_depth_{lab}"] = f"{sum(r.get(k, 0) for r in rr) / gt:.5f}"
        rows.append(row)
    write_tsv(out / "nearplane_affected_summary.tsv", rows)
    qrows = []
    for m, rs, st, n in sorted({(r["model"], r["reset"], r["set"], r["near"]) for r in quality_rows}):
        qq = [r for r in quality_rows if (r["model"], r["reset"], r["set"], r["near"]) == (m, rs, st, n)]
        pooled = lambda sse, px: -10 * np.log10(max(sum(r[sse] for r in qq) / (3 * sum(r[px] for r in qq)), 1e-12))
        row = {"model": m, "reset": rs, "set": st, "near": n,
               "pooled_psnr_all": f"{pooled('sse_all', 'valid_px'):.4f}",
               "pooled_psnr_structure": f"{pooled('sse_structure', 'structure_px'):.4f}",
               "mean_psnr_structure": f"{np.nanmean([float(r['psnr_structure']) for r in qq]):.4f}",
               "min_psnr_structure": f"{np.nanmin([float(r['psnr_structure']) for r in qq]):.3f}"}
        for c in CLASSES.values():
            if f"recall_{c}" in qq[0]:
                g = sum(r[f"gt_px_{c}"] for r in qq)
                tp = sum(float(r[f"recall_{c}"] or 0) * r[f"gt_px_{c}"] for r in qq)
                row[f"recall_{c}"] = f"{tp / g:.4f}" if g else ""
        qrows.append(row)
    write_tsv(out / "nearplane_quality_summary.tsv", qrows)
    trows = []
    for key in sorted({(r["model"], r["reset"], r["set"], r["near"], r["class"]) for r in trans_rows}):
        rr = [r for r in trans_rows if (r["model"], r["reset"], r["set"], r["near"], r["class"]) == key]
        gt = sum(r["gt_px"] for r in rr)
        row = dict(zip(("model", "reset", "set", "near", "class"), key))
        row.update(gt_px=gt, correct_to_wrong_share=f"{sum(r['correct_to_wrong'] for r in rr) / gt:.5f}",
                   wrong_to_correct_share=f"{sum(r['wrong_to_correct'] for r in rr) / gt:.5f}")
        trows.append(row)
    write_tsv(out / "nearplane_label_transitions_summary.tsv", trows)


def figure(a, ds, tr, cands, out, name, what):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    loaded = load(a.figure_model, a.device)
    planes = (0.01, 0.1, 0.184914, 0.2)
    fig, axes = plt.subplots(len(cands), 5, figsize=(10, 2.1 * len(cands)), squeeze=False)
    for i, (npx, subset, fid) in enumerate(cands):
        cam = ds.cameras.cameras[fid]
        s = ds.get(fid)
        photo = s.rgb.permute(1, 2, 0).numpy()
        rem = band_alpha(loaded, cam, tr, 0.2) > 0.5
        gt = s.semantic.numpy()
        mask = rem & (gt > 0)
        ys, xs = np.nonzero(mask if mask.any() else rem)
        if len(ys):
            cy, cx = int(np.median(ys)), int(np.median(xs))
        else:
            cy, cx = photo.shape[0] // 2, photo.shape[1] // 2
        h, w = 360, 480
        y0 = min(max(cy - h // 2, 0), photo.shape[0] - h); x0 = min(max(cx - w // 2, 0), photo.shape[1] - w)
        panels = [("photograph", photo)] + [(f"near {p:g}", render_all(loaded, cam, tr, p)[0]) for p in planes]
        for j, (title, img) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(np.clip(img[y0:y0 + h, x0:x0 + w], 0, 1)); ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"view {fid}\n({subset.split('_')[1][:6]}.)", fontsize=7)
            if i == 0:
                ax.set_title(title.replace("0.184914", "0.185"), fontsize=8)
            if j == 0:
                ax.contour(mask[y0:y0 + h, x0:x0 + w], levels=[0.5], colors="yellow", linewidths=0.6)
    fig.suptitle(f"{a.figure_model}: {what} (yellow: structure pixels affected by the plane 0.2)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"{name}.pdf"); fig.savefig(out / f"{name}.png", dpi=150)


def cmd_save(a):
    from PIL import Image
    ds, split, tr = setup(a.split)
    frames = list(getattr(split, a.frames)) if hasattr(split, a.frames) else [int(x) for x in a.frames.split(",")]
    a.output_dir.mkdir(parents=True, exist_ok=True)
    loaded = load(a.model, a.device)
    for fid in frames:
        rgb, _, _ = render_all(loaded, ds.cameras.cameras[fid], tr, a.near)
        Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(a.output_dir / f"{fid}.png")
    (a.output_dir / "render_record.json").write_text(json.dumps(
        {"model": a.model, "checkpoint": str(ckpt(a.model)), "near_plane": a.near, "frames": frames,
         "renderer": "icshm.export.checkpoint_renderer.render_pinhole (frozen backend, near plane replaced)",
         "space": "undistorted pinhole, original K (the evaluator's and the baseline export's space)"}, indent=1) + "\n")
    print(f"{len(frames)} renders -> {a.output_dir}")


def render_depth(loaded, camera, transform, near):
    """Expected depth (gsplat render_mode RGB+ED, the frozen rasterisation arguments otherwise) and accumulated opacity."""
    import gsplat
    from icshm.geometry.cameras import apply_scene_transform
    ld = with_near(loaded, near); m, cfg = ld.model, ld.backend_cfg
    cam = apply_scene_transform(camera, transform)
    dev = m.means.device
    with torch.inference_mode():
        out, alpha, _ = gsplat.rasterization(
            means=m.means, quats=m.quats, scales=m.activated_scales(), opacities=m.activated_opacities(),
            colors=m.colors(), viewmats=cam.world_to_camera.to(dev, torch.float32)[None], Ks=cam.K_raw.to(dev, torch.float32)[None],
            width=cam.width, height=cam.height, near_plane=cfg.near_plane, far_plane=cfg.far_plane,
            radius_clip=cfg.radius_clip_px, eps2d=cfg.eps2d, sh_degree=cfg.sh_degree_max, packed=cfg.packed,
            render_mode="RGB+ED", rasterize_mode=cfg.rasterize_mode)
    return out[0, ..., 3].float().cpu().numpy(), alpha[0, ..., 0].float().cpu().numpy()


def cmd_maps(a):
    """For each model and held-out view at one near plane: RGB (PNG), expected depth and accumulated
    opacity (float16, npz), and for joint models the class map (PNG). Same depth definition for every model."""
    from PIL import Image
    ds, split, tr = setup(a.split)
    for mname in a.models.split(","):
        if not ckpt(mname).exists():
            print(f"{mname}: no checkpoint, skipped"); continue
        o = a.output_dir / mname; o.mkdir(parents=True, exist_ok=True)
        loaded = load(mname, a.device)
        for subset in ("val_interpolation", "val_extrapolation"):
            for fid in getattr(split, subset):
                cam = ds.cameras.cameras[fid]
                rgb, cls, _ = render_all(loaded, cam, tr, a.near)
                depth, alpha = render_depth(loaded, cam, tr, a.near)
                Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(o / f"{fid}_rgb.png")
                np.savez_compressed(o / f"{fid}_depth_alpha.npz", depth=depth.astype(np.float16), alpha=alpha.astype(np.float16))
                if mname.startswith("joint"):
                    Image.fromarray(cls.astype(np.uint8)).save(o / f"{fid}_labels.png")
        (o / "render_record.json").write_text(json.dumps({"model": mname, "checkpoint": str(ckpt(mname)), "near": a.near,
            "depth": "gsplat RGB+ED expected depth along the optical axis, normalised units (x830 m approx.)"}, indent=1) + "\n")
        del loaded
        torch.cuda.empty_cache()
        print(f"{mname}: maps done", flush=True)


def cmd_labels(a):
    from PIL import Image
    ds, split, tr = setup(a.split)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    if a.checkpoint:
        EXTRA_CK[a.model] = a.checkpoint
        if a.arm_config:
            EXTRA_ARM[a.model] = a.arm_config
    loaded = load(a.model, a.device)
    rows = []
    for subset in ("val_interpolation", "val_extrapolation"):
        for fid in getattr(split, subset):
            _, cls, _ = render_all(loaded, ds.cameras.cameras[fid], tr, a.near)
            Image.fromarray(cls.astype(np.uint8)).save(a.output_dir / f"{fid}.png")
            s = ds.get(fid)
            cm = confusion(s.semantic.numpy(), cls, s.valid.numpy().astype(bool))
            rows.append({"set": subset, "frame": fid, "confusion_5x5": ";".join(str(int(x)) for x in cm.ravel())})
    write_tsv(a.output_dir / "confusion_per_view.tsv", rows)
    (a.output_dir / "render_record.json").write_text(json.dumps(
        {"model": a.model, "checkpoint": str(ckpt(a.model)), "near_plane": a.near, "split": a.split}, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("nearplane"); p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--models", default="all", help="all | paper | reset | comma-separated names"); p.add_argument("--figure-model", default="rgb_s29")
    p.add_argument("--device", default="cuda")
    q = sub.add_parser("save"); q.add_argument("--model", required=True); q.add_argument("--frames", required=True)
    q.add_argument("--near", type=float, required=True); q.add_argument("--output-dir", type=Path, required=True)
    q.add_argument("--split", default="splits/stage1_primary.json"); q.add_argument("--device", default="cuda")
    r = sub.add_parser("labels"); r.add_argument("--model", required=True); r.add_argument("--near", type=float, default=0.2)
    r.add_argument("--output-dir", type=Path, required=True); r.add_argument("--split", default="splits/stage1_primary.json")
    r.add_argument("--device", default="cuda")
    r.add_argument("--checkpoint", type=Path, default=None, help="any joint checkpoint (name must end in _s<seed>)")
    r.add_argument("--arm-config", type=Path, default=None)
    m = sub.add_parser("maps"); m.add_argument("--models", required=True); m.add_argument("--near", type=float, default=0.2)
    m.add_argument("--output-dir", type=Path, required=True); m.add_argument("--split", default="splits/stage1_primary.json")
    m.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"nearplane": cmd_nearplane, "save": cmd_save, "labels": cmd_labels, "maps": cmd_maps}[a.cmd](a)


if __name__ == "__main__":
    main()
