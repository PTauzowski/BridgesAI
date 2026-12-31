#!/usr/bin/env python
"""Build a Gaussian Grouping (COLMAP-layout) scene from the shared baseline export. CPU only.

    python baselines/gaussian_grouping/build_scene.py --export-dir <export> --output-dir <scene>

Layout written (what Gaussian Grouping's Colmap reader expects, see scene/dataset_readers.py):

    images/<frame_id>.png       RGBA: the exported undistorted training image, alpha = validity mask
    object_mask/<frame_id>.png  uint8 class ids 0-4 (the export's semantics); 255 = ignored, i.e. every
                                pixel of an unlabeled frame and every invalid (undistortion) pixel
    sparse/0/cameras.txt        the export's PINHOLE camera, unchanged
    sparse/0/images.txt         the export's training poses (COLMAP w2c, OpenCV), no 2D points
    sparse/0/points3D.ply       the shared initial cloud, in the x,y,z,nx,ny,nz,rgb layout GG reads
    scene_record.json           counts, class ids, source hashes and the leakage check

Only the 328 training frames are written. Held-out images, masks and cameras never enter the scene;
the held-out cameras are rendered later from eval_cameras.json by render_eval.py. Images keep the
export's size (1320 x 989), so GG trains with `-r 1` and no mask is resized.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

IGNORE = 255
NUM_CLASSES = 5  # ids 0-4 as in the export and the frozen evaluator (NUM_CLASSES = 5)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def eval_frame_ids(export: Path) -> set:
    data = json.loads((export / "eval_cameras.json").read_text())
    return {int(f["frame_id"]) for rows in data["subsets"].values() for f in rows}


def train_frames(export: Path) -> list:
    return json.loads((export / "transforms.json").read_text())["frames"]


def read_images_txt(path: Path) -> list:
    """(image line, name) pairs of a COLMAP images.txt; the 2D-point line after each is dropped."""
    lines = path.read_text().splitlines()
    out, i = [], 0
    while i < len(lines):
        line = lines[i].strip()
        if line and not line.startswith("#"):
            out.append((line, line.split()[9]))
            i += 2  # skip the POINTS2D line (may be empty)
        else:
            i += 1
    return out


def object_mask(export: Path, frame: dict, valid: np.ndarray) -> np.ndarray:
    if frame.get("labeled"):
        labels = np.array(Image.open(export / frame["semantic_path"]))
        if labels.shape != valid.shape:
            raise ValueError(f"frame {frame['frame_id']}: labels {labels.shape} vs valid mask {valid.shape}")
        if labels.max() >= NUM_CLASSES:
            raise ValueError(f"frame {frame['frame_id']}: class id {labels.max()} >= {NUM_CLASSES}")
        labels = labels.astype(np.uint8).copy()
    else:
        labels = np.full(valid.shape, IGNORE, np.uint8)
    labels[~valid] = IGNORE
    return labels


def write_ply(src: Path, dst: Path) -> int:
    from plyfile import PlyData, PlyElement
    v = PlyData.read(str(src))["vertex"]
    n = len(v["x"])
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
             ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    arr = np.zeros(n, dtype=dtype)
    for k in ("x", "y", "z", "red", "green", "blue"):
        arr[k] = v[k]
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(dst))
    return n


def build(export: Path, out: Path) -> dict:
    frames = train_frames(export)
    held_out = eval_frame_ids(export)
    ids = [int(f["frame_id"]) for f in frames]
    if held_out & set(ids):
        raise RuntimeError(f"held-out frames in transforms.json: {sorted(held_out & set(ids))}")
    for sub in ("images", "object_mask", "sparse/0"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    n_labeled = 0
    for f in frames:
        fid = int(f["frame_id"])
        rgb = Image.open(export / f["file_path"]).convert("RGB")
        valid = np.array(Image.open(export / f["mask_path"])) > 127
        if valid.shape != (rgb.height, rgb.width):
            raise ValueError(f"frame {fid}: valid mask {valid.shape} vs image {(rgb.height, rgb.width)}")
        rgba = np.dstack([np.asarray(rgb), np.where(valid, 255, 0).astype(np.uint8)])
        Image.fromarray(rgba, "RGBA").save(out / "images" / f"{fid}.png")
        Image.fromarray(object_mask(export, f, valid), "L").save(out / "object_mask" / f"{fid}.png")
        n_labeled += bool(f.get("labeled"))

    shutil.copyfile(export / "sparse/0/cameras.txt", out / "sparse/0/cameras.txt")
    wanted = {f"{fid}.png" for fid in ids}
    rows = [(line, name) for line, name in read_images_txt(export / "sparse/0/images.txt") if name in wanted]
    if {name for _, name in rows} != wanted:
        raise RuntimeError("sparse/0/images.txt does not cover exactly the training frames")
    with open(out / "sparse/0/images.txt", "w") as fh:
        fh.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n# POINTS2D[] (none)\n")
        for line, _ in rows:
            fh.write(line + "\n\n")
    n_points = write_ply(export / "points3D.ply", out / "sparse/0/points3D.ply")

    record = {
        "kind": "ICSHM2026_GAUSSIAN_GROUPING_SCENE",
        "export_dir": str(export),
        "export_record_sha256": sha256(export / "export_record.json"),
        "train_frames": len(ids), "labeled_frames": n_labeled, "points": n_points,
        "frame_ids": sorted(ids),
        "num_classes": NUM_CLASSES, "ignore_index": IGNORE,
        "image_alpha": "undistortion validity mask (RGB loss on valid pixels only, see gg_icshm.patch)",
        "held_out_in_scene": sorted(held_out & set(ids)),
    }
    (out / "scene_record.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    if (args.output_dir / "scene_record.json").exists():
        raise SystemExit(f"scene exists: {args.output_dir} (delete it to rebuild)")
    rec = build(args.export_dir, args.output_dir)
    print(f"scene: {rec['train_frames']} frames ({rec['labeled_frames']} labeled), {rec['points']} points -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
