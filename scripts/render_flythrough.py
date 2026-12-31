#!/usr/bin/env python
"""Figure 11 and Video S1: a fly-through that leaves the flight path of the UAV (GPU, seed 29, near plane 0.2).

    python scripts/render_flythrough.py --out <file without suffix> [--frames 240] [--smoke]

Camera path (normalised scene frame): the first third interpolates between the training cameras --cam-a and --cam-b
(position linearly, rotation by slerp); the remaining two thirds leave the flight path from --cam-b, moving the eye
--dolly of the way towards the point the camera looks at (the 3D median of the opaque Gaussian centres it sees) and
--drop units downwards, while looking at that point. Intrinsics and image size are those of --cam-b.

Images come from the RGB model and labels from the joint model (the two-model system). No photograph exists for these
cameras, so nothing is scored. Outputs: <out>.png/.pdf (film strip), <out>.mp4 (all frames, 24 fps), <out>_frames/ and
<out>.json (path).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from paths import checkpoint  # noqa: E402

JOINT, RGB = checkpoint("joint_s29"), checkpoint("rgb_s29")
TC = REPO / "configs/train/project_rgb_pr4g_seed29.yaml"


def slerp(q0, q1, t):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)


def R_to_q(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()  # x y z w


def q_to_R(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q).as_matrix()


def look_at(eye, target, up):
    """world-to-camera rotation for an OpenCV camera (x right, y down, z forward)."""
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)   # right
    y = np.cross(z, x)                              # down (x, y, z right-handed)
    return np.stack([x, y, z])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cam-a", type=int, default=70)
    ap.add_argument("--cam-b", type=int, default=75)
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--strip", type=int, default=7)
    ap.add_argument("--dolly", type=float, default=0.35)
    ap.add_argument("--drop", type=float, default=0.06)
    ap.add_argument("--near-plane", type=float, default=0.2)
    ap.add_argument("--smoke", action="store_true", help="render 7 frames only")
    a = ap.parse_args()

    from icshm.data.dataset import load_dataset
    from icshm.data.splits import load_split
    from icshm.geometry.cameras import apply_scene_transform, normalize_scene
    from icshm.model.backend import rasterize_rgb
    from icshm.model.gaussian_model import GaussianModel
    from icshm.model.semantic_render import rasterize_semantic, semantic_class_ids
    from icshm.utils.config import DatasetConfig, RgbTrainConfig, load_config, resolve_config
    import figure_style as st

    cfg = resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig))
    ds = load_dataset(cfg)
    split = load_split(REPO / "splits/stage1_primary.json", expected_manifest_sha256=ds.manifest.sha256)
    train = set(split.train_labeled) | set(split.train_unlabeled)
    assert a.cam_a in train and a.cam_b in train, "path ends must be training cameras"
    tr = normalize_scene(ds.cameras.cameras)
    cams = {f: apply_scene_transform(c, tr) for f, c in ds.cameras.cameras.items()}
    up = np.mean([-c.world_to_camera.double().numpy()[1, :3] for c in cams.values()], 0); up /= np.linalg.norm(up)
    backend = dataclasses.replace(resolve_config(load_config(TC, RgbTrainConfig)).backend, near_plane=a.near_plane)

    dev = torch.device("cuda")
    ck_rgb = torch.load(RGB, map_location="cpu", weights_only=False)
    ck_sem = torch.load(JOINT, map_location="cpu", weights_only=False)
    m_rgb = GaussianModel.from_state_dict({k: v.to(dev) for k, v in ck_rgb["model_state"].items()})
    m_sem = GaussianModel.from_state_dict({k: v.to(dev) for k, v in ck_sem["model_state"].items()})
    logits = ck_sem["semantic_state"]["logits"].to(dev)

    def pose(f):
        w = cams[f].world_to_camera.double().numpy()
        return w[:3, :3], -w[:3, :3].T @ w[:3, 3]
    Ra, ea = pose(a.cam_a); Rb, eb = pose(a.cam_b)
    with torch.no_grad():  # depth of the bridge straight ahead of cam-b: median depth of opaque centres in view
        m = ck_rgb["model_state"]["means"].double().numpy(); o = torch.sigmoid(ck_rgb["model_state"]["opacities"].double()).numpy()
        z = (m - eb) @ Rb[2]
        xc = (m - eb) @ Rb.T
        K = cams[a.cam_b].K.double().numpy()
        u = K[0, 0] * xc[:, 0] / np.maximum(z, 1e-9) + K[0, 2]; v = K[1, 1] * xc[:, 1] / np.maximum(z, 1e-9) + K[1, 2]
        vis = (z > 0.2) & (o > 0.5) & (u > 0) & (u < cams[a.cam_b].width) & (v > 0) & (v < cams[a.cam_b].height)
        depth = float(np.median(z[vis]))
    target = np.median(m[vis], 0)  # 3D median of the opaque centres cam-b sees (on the bridge)
    n = 7 if a.smoke else a.frames
    n1 = n // 3
    path = []
    for i in range(n):
        if i < n1:
            t = i / max(n1 - 1, 1)
            R = q_to_R(slerp(R_to_q(Ra), R_to_q(Rb), t)); e = (1 - t) * ea + t * eb
        else:
            t = (i - n1 + 1) / (n - n1)
            s = 0.5 - 0.5 * np.cos(np.pi * t)  # ease in / out
            e = eb + s * a.dolly * (target - eb) - s * a.drop * up
            Rl = look_at(e, target, up)
            R = q_to_R(slerp(R_to_q(Rb), R_to_q(Rl), min(1.0, 3 * s)))
        path.append((R, e))

    out_frames = Path(str(a.out) + "_frames"); out_frames.mkdir(parents=True, exist_ok=True)
    base = cams[a.cam_b]
    rgbs, overlays, rec = [], [], []
    for i, (R, e) in enumerate(path):
        w2c = np.eye(4); w2c[:3, :3] = R; w2c[:3, 3] = -R @ e
        cam = dataclasses.replace(base, frame_id=-1, image_name=f"path_{i:03d}",
                                  world_to_camera=torch.tensor(w2c, dtype=base.world_to_camera.dtype))
        with torch.no_grad():
            rgb = rasterize_rgb(m_rgb, cam, backend, sh_degree_active=backend.sh_degree_max).rgb.clamp(0, 1)
            sem = rasterize_semantic(m_sem, logits, cam, backend, temperature=1.0, probability_epsilon=1e-8)
            ids = semantic_class_ids(sem.probabilities).cpu().numpy()
        rgb8 = (rgb.cpu().numpy() * 255 + 0.5).astype(np.uint8)
        ov = st.overlay(rgb8, ids, 0.55)
        from PIL import Image
        Image.fromarray(rgb8).save(out_frames / f"rgb_{i:03d}.png")
        Image.fromarray(ov).save(out_frames / f"overlay_{i:03d}.png")
        rgbs.append(rgb8); overlays.append(ov)
        rec.append({"i": i, "eye": e.round(5).tolist(), "distance_from_cam_b": float(np.linalg.norm(e - eb)),
                    "nearest_training_camera_distance": float(min(np.linalg.norm(e - pose(f)[1]) for f in train))})
    k = np.linspace(0, n - 1, min(a.strip, n)).round().astype(int)
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, len(k), figsize=(st.PAGE_W, st.PAGE_W / len(k) * 2 * 989 / 1320 + 0.25))
    for j, i in enumerate(k):
        st.image_axis(axs[0, j], rgbs[i], f"{i / 24:.1f} s" if not a.smoke else str(i))
        st.image_axis(axs[1, j], overlays[i])
    axs[0, 0].set_ylabel("RGB model", fontsize=6); axs[1, 0].set_ylabel("labels (joint model)", fontsize=6)
    fig.subplots_adjust(wspace=0.02, hspace=0.04, left=0.03, right=1, top=0.93, bottom=0)
    st.save(fig, a.out)
    if not a.smoke:
        import imageio.v2 as imageio
        try:
            w = imageio.get_writer(str(a.out) + ".mp4", fps=24, codec="libx264", quality=8)
            for r_, o_ in zip(rgbs, overlays):
                w.append_data(np.concatenate([r_, o_], 0)[: 2 * 988 // 2 * 2])
            w.close()
        except Exception as exc:  # no ffmpeg in this environment: the frames stay on disk for encoding elsewhere
            print("MP4 not written here:", exc)
    Path(str(a.out) + ".json").write_text(json.dumps({
        "cam_a": a.cam_a, "cam_b": a.cam_b, "frames": n, "dolly": a.dolly, "drop": a.drop, "near_plane": a.near_plane,
        "bridge_depth_ahead_of_cam_b": depth, "rgb_checkpoint": str(RGB), "semantic_checkpoint": str(JOINT),
        "strip_frames": k.tolist(), "path": rec}, indent=1) + "\n")
    print("done", n, "frames; max distance from cam-b", max(r["distance_from_cam_b"] for r in rec),
          "; max distance to nearest training camera", max(r["nearest_training_camera_distance"] for r in rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
