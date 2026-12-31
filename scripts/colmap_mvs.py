#!/usr/bin/env python
"""Classic COLMAP dense MVS as a reference: inputs and scoring around the COLMAP binary.

Subcommands (the COLMAP steps themselves are run by runners/17_dtu_geometry.sh
and runners/18_multi_view_stereo.sh):

  dtu-prepare --scan-dir <2DGS scan> --workspace <dir>
      The 2DGS DTU release already holds a COLMAP model with the known cameras (sparse/0: PINHOLE,
      1554x1162, the cameras.npz poses in the normalised frame, points triangulated with those poses).
      Copies sparse/0 (text) and writes RGB copies of images/*.png (the release is RGBA) for COLMAP.
      No pose is estimated.

  dtu-score --scan <id> --scan-dir <2DGS scan> --fused <fused.ply> --output <json> [--obs-mask-dir --stl-dir]
      Culls the fused cloud exactly as our 2DGS-protocol meshes are culled (icshm.baselines.dtu_eval
      cull_mesh_with_masks: projection into every view, 24 px dilated masks, points outside every mask
      dropped), which also maps it from the normalised frame to DTU millimetres with scale_mat_0, then
      scores it with icshm.baselines.dtu_eval.evaluate_points (the point-cloud path of scripts/dtu_evaluate.py).

  bridge-model --out <dir>
      A COLMAP text model of the 328 training images only, with the released cameras and poses
      (Dataset/camera_parameters: SIMPLE_RADIAL, rigs/frames format) and image files linked into
      <dir>/images. Its points3D are the initial sparse cloud every model of the paper starts from
      (icshm triangulate_tracks over the released tracks, configs initialization gate, colours from training
      views), in the raw released frame, each track cut to its training-image observations (points with
      fewer than 2 left are dropped). No held-out image enters the model. COLMAP's image_undistorter then
      undistorts the images itself.

  bridge-normalize --fused <fused.ply> --output <ply>
      Maps the fused cloud from the raw released frame to the normalised frame of the paper's models and of
      the baseline export (icshm normalize_scene over all released cameras).

  bridge-figure --cloud <normalised ply> [--cameras <export>/transforms.json --frame 172] --out <dir>
      The fused cloud in its own colours from behind an export camera, as baselines/isenet/figures.py
      fig_bridge_cloud draws the ISENet cloud (camera moved back along its axis by 0.6 x median depth). The
      default is training frame 172, the camera of the ISENet bridge figure (its scene's cams/00000100_cam.txt is
      export image id 100 = 172.png, the same camera in a uniformly scaled frame), pulled back by the same absolute
      distance as that figure (--offset), so the view is identical.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from paths import EXPORT  # noqa: E402


# ----------------------------------------------------------------------------------------- DTU

def dtu_prepare(args) -> int:
    from PIL import Image
    scan, ws = Path(args.scan_dir), Path(args.workspace)
    sparse_src = scan / "sparse" / "0"
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        if not (sparse_src / name).exists():
            raise SystemExit(f"BLOCKER: {sparse_src / name} missing")
    (ws / "sparse").mkdir(parents=True, exist_ok=True)
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        shutil.copy2(sparse_src / name, ws / "sparse" / name)
    (ws / "images").mkdir(exist_ok=True)
    n = 0
    for p in sorted(scan.glob("images/*.png")):
        if p.name.startswith("._"):
            continue
        out = ws / "images" / p.name
        if not out.exists():
            Image.open(p).convert("RGB").save(out)
        n += 1
    cams = (ws / "sparse" / "cameras.txt").read_text().splitlines()
    print(f"DTU workspace {ws}: {n} RGB images, sparse model copied ({[c for c in cams if not c.startswith('#')][0]})")
    return 0


def dtu_score(args) -> int:
    from icshm.baselines import dtu_eval
    started = time.time()
    reference = dtu_eval.DtuReference.locate(args.scan, args.obs_mask_dir, args.stl_dir)
    vertices, _ = dtu_eval.read_ply(args.fused)
    scan = Path(args.scan_dir)
    masks = dtu_eval.load_masks(scan / "mask")
    projections, scale_mat = dtu_eval.load_dtu_cameras(scan / "cameras.npz", len(masks))
    points_mm, _ = dtu_eval.cull_mesh_with_masks(vertices, np.zeros((0, 3), dtype=np.int64), projections, masks, scale_mat)
    result = dtu_eval.evaluate_points(points_mm, reference, density=0.2, patch=60.0, max_dist=20.0, seed=0)
    result.update({"mode": "pcd", "input": str(args.fused), "points_fused": int(len(vertices)),
                   "points_after_culling": int(len(points_mm)),
                   "culling": "2DGS rule: cull_mesh_with_masks (24 px dilated masks), normalised frame -> mm",
                   "seconds": round(time.time() - started, 1)})
    text = json.dumps(result, indent=2)
    print(text)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(text + "\n")
    return 0


# -------------------------------------------------------------------------------------- bridge

def _released_images(images_txt: Path):
    """image_id -> (header tokens, [(x, y, point3d_id), ...]) from a COLMAP images.txt."""
    lines = [l for l in images_txt.read_text().splitlines() if l.strip() and not l.startswith("#")]
    out = {}
    for head, pts in zip(lines[0::2], lines[1::2]):
        tok = head.split()
        vals = pts.split()
        obs = [(float(vals[i]), float(vals[i + 1]), int(vals[i + 2])) for i in range(0, len(vals), 3)]
        out[int(tok[0])] = (tok, obs)
    return out


def bridge_model(args) -> int:
    from icshm.data.dataset import load_dataset
    from icshm.data.init_colors import colorize_sparse_cloud
    from icshm.data.splits import load_split
    from icshm.geometry.triangulation import read_tracks, triangulate_tracks
    from icshm.utils.config import DatasetConfig, load_config, resolve_config

    cfg = resolve_config(load_config(args.dataset_config, DatasetConfig))
    dataset = load_dataset(cfg)
    split = load_split(args.split_path, expected_manifest_sha256=dataset.manifest.sha256)
    train = sorted(set(split.train_labeled) | set(split.train_unlabeled))
    held_out = set(split.val_interpolation) | set(split.val_extrapolation)
    assert not held_out & set(train)
    released = Path(cfg.root) / cfg.colmap_dir
    tracks = read_tracks(released / "images.txt")
    cloud = triangulate_tracks(tracks, dataset.cameras, cfg.initialization, max_tracks=None)
    colors = colorize_sparse_cloud(cloud, tracks, dataset.image_paths, train_frame_ids=train)
    xyz = {int(pid): cloud.points[i].double().numpy() for i, pid in enumerate(cloud.point3d_ids.tolist())}
    rgb = {int(pid): np.clip(np.rint(colors[i].double().numpy() * 255), 0, 255).astype(int)
           for i, pid in enumerate(cloud.point3d_ids.tolist())}

    images = _released_images(released / "images.txt")
    missing = [f for f in train if f not in images]
    if missing:
        raise SystemExit(f"BLOCKER: training frames missing from the released images.txt: {missing[:5]}")
    track_train: dict = {}
    for fid in train:
        for idx, (_, _, pid) in enumerate(images[fid][1]):
            if pid >= 0 and pid in xyz:
                track_train.setdefault(pid, []).append((fid, idx))
    kept = {pid: obs for pid, obs in track_train.items() if len(obs) >= 2}

    out = Path(args.out)
    (out / "sparse").mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    shutil.copy2(released / "cameras.txt", out / "sparse" / "cameras.txt")
    shutil.copy2(released / "rigs.txt", out / "sparse" / "rigs.txt")
    frames = [l for l in (released / "frames.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    frame_lines = [l for l in frames if int(l.split()[-1]) in set(train)]  # DATA_ID = image id
    with open(out / "sparse" / "frames.txt", "w") as f:
        f.write("# Frame list (training images only)\n# Number of frames: %d\n" % len(frame_lines))
        f.write("\n".join(frame_lines) + "\n")
    with open(out / "sparse" / "images.txt", "w") as f:
        f.write("# Image list (training images only)\n# Number of images: %d\n" % len(train))
        for fid in train:
            tok, obs = images[fid]
            name = Path(dataset.image_paths[fid]).name
            link = out / "images" / name
            if not link.exists():
                link.symlink_to(Path(dataset.image_paths[fid]).resolve())
            f.write(" ".join(tok[:9] + [name]) + "\n")
            f.write(" ".join(f"{x} {y} {pid if pid in kept else -1}" for x, y, pid in obs) + "\n")
    with open(out / "sparse" / "points3D.txt", "w") as f:
        f.write("# 3D point list (initial sparse cloud, training observations only)\n# Number of points: %d\n" % len(kept))
        for pid in sorted(kept):
            x, y, z = xyz[pid]
            r, g, b = rgb[pid]
            track = " ".join(f"{fid} {idx}" for fid, idx in kept[pid])
            f.write(f"{pid} {x:.9g} {y:.9g} {z:.9g} {r} {g} {b} 1.0 {track}\n")
    record = {"training_images": len(train), "held_out_images_excluded": len(held_out),
              "initial_points": int(len(xyz)), "points_with_2plus_training_observations": len(kept),
              "released_model": str(released), "split_sha256": split.sha256,
              "image_names": "file names of Dataset/images and Dataset/unlabeled_Images, linked into images/"}
    (out / "bridge_model_record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    return 0


PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
             "char": "i1", "int8": "i1", "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
             "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4"}


def _read_ply_xyzrgb(path: Path):
    """Vertices (and colours, if present) of a binary_little_endian or ascii PLY with scalar vertex properties."""
    with open(path, "rb") as f:
        fmt, props, n, in_vertex = None, [], 0, False
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element"):
                in_vertex = line.split()[1] == "vertex"
                if in_vertex:
                    n = int(line.split()[2])
            elif line.startswith("property") and in_vertex:
                parts = line.split()
                if parts[1] == "list":
                    raise SystemExit(f"BLOCKER: list property in the vertex element of {path}")
                props.append((parts[2], PLY_TYPES[parts[1]]))
            elif line == "end_header":
                break
        if fmt == "ascii":
            data = np.loadtxt(f, max_rows=n, ndmin=2)
            cols = [p[0] for p in props]
            get = lambda k: data[:, cols.index(k)]
        elif fmt == "binary_little_endian":
            arr = np.frombuffer(f.read(n * np.dtype([(k, "<" + t) for k, t in props]).itemsize),
                                dtype=[(k, "<" + t) for k, t in props], count=n)
            get = lambda k: arr[k]
        else:
            raise SystemExit(f"BLOCKER: unsupported PLY format {fmt} in {path}")
    xyz = np.stack([get("x"), get("y"), get("z")], 1).astype(np.float64)
    names = [p[0] for p in props]
    if all(k in names for k in ("red", "green", "blue")):
        rgb = np.stack([get("red"), get("green"), get("blue")], 1).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 128, np.uint8)
    return xyz, rgb


def _write_ply_xyzrgb(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    data = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    data["red"], data["green"], data["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
              "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(xyz))
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


def bridge_normalize(args) -> int:
    from icshm.data.dataset import load_dataset
    from icshm.geometry.cameras import normalize_scene
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    cfg = resolve_config(load_config(args.dataset_config, DatasetConfig))
    transform = normalize_scene(load_dataset(cfg).cameras.cameras)
    xyz, rgb = _read_ply_xyzrgb(Path(args.fused))
    center = transform.center.double().numpy()
    out = (xyz - center) * float(transform.scale)
    _write_ply_xyzrgb(Path(args.output), out, rgb)
    print(f"{len(xyz)} points -> {args.output} (normalised: (x - {center.round(4).tolist()}) * {transform.scale:.6g})")
    return 0


def bridge_figure(args) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xyz, rgb = _read_ply_xyzrgb(Path(args.cloud))
    data = json.loads(Path(args.cameras).read_text())
    rows = data["frames"] if "frames" in data else [f for r in data["subsets"].values() for f in r]
    frames = {int(f["frame_id"]): f for f in rows}
    fr = frames[int(args.frame)]
    c2w = np.asarray(fr["transform_matrix"], dtype=np.float64)  # OpenGL camera-to-world, export frame
    c2w = c2w @ np.diag([1, -1, -1, 1])                          # -> OpenCV
    w2c = np.linalg.inv(c2w)
    K = np.array([[fr["fl_x"], 0, fr["cx"]], [0, fr["fl_y"], fr["cy"]], [0, 0, 1]], dtype=np.float64)
    h, w = int(fr["h"]), int(fr["w"])
    cam = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    offset = args.offset if args.offset is not None else args.back * np.median(cam[cam[:, 2] > 0, 2])
    cam[:, 2] += offset
    ok = cam[:, 2] > 1e-6
    uv = cam[ok] @ K.T
    u = np.round(uv[:, 0] / uv[:, 2]).astype(int)
    v = np.round(uv[:, 1] / uv[:, 2]).astype(int)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    order = np.argsort(-cam[ok, 2][inside])
    img = np.ones((h, w, 3))
    img[v[inside][order], u[inside][order]] = rgb[ok][inside][order] / 255.0
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(f"Bridge, fused COLMAP MVS cloud ({len(xyz) / 1e6:.1f} M points)", fontsize=6.5)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"colmap_bridge_cloud.{ext}", dpi=300, bbox_inches="tight")
    print(f"written {out}/colmap_bridge_cloud.pdf/png (frame {args.frame}, pull-back {offset:.4f})")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dtu-prepare")
    p.add_argument("--scan-dir", type=Path, required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p = sub.add_parser("dtu-score")
    p.add_argument("--scan", type=int, required=True)
    p.add_argument("--scan-dir", type=Path, required=True)
    p.add_argument("--fused", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--obs-mask-dir", type=Path, default=Path.home() / "Data/DTU/SampleSet/MVS Data/ObsMask")
    p.add_argument("--stl-dir", type=Path, default=Path.home() / "Data/DTU/Points/stl")
    for name in ("bridge-model", "bridge-normalize"):
        p = sub.add_parser(name)
        p.add_argument("--dataset-config", type=Path, default=REPO / "configs/dataset/icshm2026.yaml")
        p.add_argument("--split-path", type=Path, default=REPO / "splits/stage1_primary.json")
        if name == "bridge-model":
            p.add_argument("--out", type=Path, required=True)
        else:
            p.add_argument("--fused", type=Path, required=True)
            p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("bridge-figure")
    p.add_argument("--cloud", type=Path, required=True)
    p.add_argument("--cameras", type=Path, default=EXPORT / "transforms.json",
                   help="export transforms.json (training cameras) or eval_cameras.json (held-out cameras)")
    p.add_argument("--frame", type=int, default=172,
                   help="172 = the camera of the ISENet bridge figure (its cams/00000100_cam.txt is export image id 100 = 172.png)")
    p.add_argument("--back", type=float, default=0.6)
    p.add_argument("--offset", type=float, default=1.1489,
                   help="absolute pull-back along the camera axis (normalised units); overrides --back. The default is the "
                        "pull-back of the ISENet bridge figure: 0.6 x 931.98 (median depth of the ISENet cloud from that "
                        "camera, ISENet scene units) / 486.72 (ISENet scene scale)")
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    return {"dtu-prepare": dtu_prepare, "dtu-score": dtu_score, "bridge-model": bridge_model,
            "bridge-normalize": bridge_normalize, "bridge-figure": bridge_figure}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
