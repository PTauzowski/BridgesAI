#!/usr/bin/env python
"""Sparse depth maps S from COLMAP features instead of the DTU scanner ("fair" variant).

    python make_colmap_priors.py --train-root <dtu_training> --test-root <dtu_test> --out <priors_colmap>

SIFT features are matched across the views of a scan and triangulated with the known DTU poses, so
no reference geometry reaches S. As on the bridge, each view gets only the points it observed
(spec, section "Rozszerzenie danych"), projected by eq. 1-7. Output matches make_priors.py, so
train.py and test.py read it through --prior-root. Needs pycolmap.
"""

import argparse
import json
import multiprocessing
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from isenet.io import read_cam_file, read_pair_file  # noqa: E402
from isenet.priors import project_sparse_depth, save_sparse_depth  # noqa: E402

HERE = Path(__file__).resolve().parent
TRAIN_H, TRAIN_W = 512, 640
TEST_H, TEST_W = 1200, 1600
TRAIN_LIGHT = 3  # one of the seven DTU lightings for matching


def scan_views(split, scan, train_root, test_root):
    """[(vid, image path, K at image resolution, E)], image height, width."""
    views = []
    if split == "train":
        for vid in range(49):
            K, E, _, _ = read_cam_file(train_root / f"Cameras/train/{vid:08d}_cam.txt")
            K = K.copy()
            K[:2, :] *= 4.0
            views.append((vid, train_root / f"Rectified/{scan}_train/rect_{vid + 1:03d}_{TRAIN_LIGHT}_r5000.png", K, E))
        return views, TRAIN_H, TRAIN_W
    for vid, _ in read_pair_file(test_root / scan / "pair.txt"):
        K, E, _, _ = read_cam_file(test_root / scan / f"cams/{vid:08d}_cam.txt")
        views.append((vid, test_root / scan / f"images/{vid:08d}.jpg", K, E))
    return views, TEST_H, TEST_W


def rotation_to_quaternion(R):
    """COLMAP order (w, x, y, z)."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    return w, np.copysign(x, R[2, 1] - R[1, 2]), np.copysign(y, R[0, 2] - R[2, 0]), np.copysign(z, R[1, 0] - R[0, 1])


def triangulate(views, height, width, work, with_ids=False):
    """Returns {vid: points [N, 3] observed in that view} from features and the known poses.

    With ``with_ids`` also {vid: set of point ids}, for scoring view pairs.
    """
    import pycolmap

    images = work / "images"
    images.mkdir()
    names = {}
    for vid, path, _, _ in views:
        name = f"{vid:08d}{path.suffix}"
        (images / name).symlink_to(path)
        names[name] = vid
    db = work / "db.db"
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    pycolmap.extract_features(db, images, camera_mode=pycolmap.CameraMode.PER_IMAGE, reader_options=reader,
                              device=pycolmap.Device.cpu)
    pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)

    with pycolmap.Database.open(db) as database:
        db_images = {image.name: image for image in database.read_all_images()}
    by_vid = {vid: (K, E) for vid, _, K, E in views}
    model = work / "model"
    model.mkdir()
    with open(model / "cameras.txt", "w") as cams, open(model / "images.txt", "w") as imgs:
        for name, image in db_images.items():
            K, E = by_vid[names[name]]
            cams.write(f"{image.camera_id} PINHOLE {width} {height} {K[0, 0]} {K[1, 1]} {K[0, 2]} {K[1, 2]}\n")
            q = rotation_to_quaternion(E[:3, :3].astype(np.float64))
            t = E[:3, 3]
            imgs.write(f"{image.image_id} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} {image.camera_id} {name}\n\n")
    (model / "points3D.txt").write_text("")
    reconstruction = pycolmap.Reconstruction()
    reconstruction.read_text(model)
    out = work / "triangulated"
    out.mkdir()
    reconstruction = pycolmap.triangulate_points(reconstruction, db, images, out)

    points, point_ids = {}, {}
    for image in reconstruction.images.values():
        ids = [p.point3D_id for p in image.points2D if p.has_point3D()]
        points[names[image.name]] = np.array([reconstruction.point3D(i).xyz for i in ids]).reshape(-1, 3)
        point_ids[names[image.name]] = set(ids)
    return (points, point_ids) if with_ids else points


def process(job):
    split, scan, train_root, test_root, out = job
    out_dir = out / split / scan
    views, height, width = scan_views(split, scan, train_root, test_root)
    if out_dir.is_dir() and len(list(out_dir.glob("*.npz"))) >= len(views):
        return split, scan, None
    started = time.time()
    work = Path(tempfile.mkdtemp(prefix=f"colmap_{scan}_"))
    try:
        points = triangulate(views, height, width, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    density = []
    for vid, _, K, E in views:
        depth = project_sparse_depth(points.get(vid, np.zeros((0, 3))), K, E, height, width)
        save_sparse_depth(out_dir / f"{vid:08d}.npz", depth)
        density.append(float(np.isfinite(depth).mean()))
    return split, scan, {"mean_points_per_view": float(np.mean([len(p) for p in points.values()])),
                         "mean_prior_density": float(np.mean(density)), "seconds": round(time.time() - started, 1)}


def read_list(path):
    return [line.strip() for line in open(path) if line.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-root", type=Path)
    parser.add_argument("--train-list", default=str(HERE / "lists/dtu/train.txt"))
    parser.add_argument("--test-root", type=Path)
    parser.add_argument("--test-list", default=str(HERE / "lists/dtu/test.txt"))
    parser.add_argument("--scans", nargs="*", help="only these scans, e.g. scan1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args(argv)

    jobs = []
    if args.train_root:
        jobs += [("train", s, args.train_root, args.test_root, args.out) for s in read_list(args.train_list)]
    if args.test_root:
        jobs += [("test", s, args.train_root, args.test_root, args.out) for s in read_list(args.test_list)]
    if args.scans:
        jobs = [j for j in jobs if j[1] in args.scans]
    args.out.mkdir(parents=True, exist_ok=True)
    record_path = args.out / "priors_record.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {"source": "COLMAP SIFT, known poses", "scans": {}}
    with multiprocessing.Pool(args.jobs) as pool:
        for split, scan, info in pool.imap_unordered(process, jobs):
            if info:
                record["scans"][f"{split}/{scan}"] = info
                record_path.write_text(json.dumps(record, indent=2))
            print(split, scan, info or "exists, skipped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
