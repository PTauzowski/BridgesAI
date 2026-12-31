#!/usr/bin/env python
r"""Run any of our scripts on the second split with training-only initialisation (Section 3.3).

    python scripts/run_on_second_split.py --split-path splits/revision_split_b.json [--audit <file.json>] \
        -- <script.py> <its arguments, which must include the same --split-path>

    # e.g. the plain model:
    python scripts/run_on_second_split.py --split-path splits/revision_split_b.json -- train_rgb_model.py \
        --arm-config configs/train/project_rgb_pr4g_baseline_seed29.yaml --split-path splits/revision_split_b.json \
        --output-dir ...

On the first split the scene normalisation (median camera centre, 1 / 90th-percentile radius) and the triangulation of
the released COLMAP tracks use all 400 cameras. Here both functions are replaced, before the script is loaded, by
versions that see only the training cameras of the split:
  normalize_scene(cameras)          the original function on the training cameras
  triangulate_tracks(tracks, cams)  the original function with every observation in a held-out or buffer image dropped
                                    before the filters (minimum views, ray angle, depth, reprojection) run
Everything else in the script is untouched. --audit records which frames reached the normalisation, the
triangulation, the colouring of the initial points, the label initialisation and the training loader, and stops the
run if a held-out or buffer frame reaches any of them. --init-cameras all leaves both functions unchanged.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import icshm.geometry.cameras as _cameras  # noqa: E402
import icshm.geometry.triangulation as _tri  # noqa: E402

AUDIT: dict = {"calls": []}


class LeakError(RuntimeError):
    pass


def _record(kind: str, ids, forbidden: set, extra: dict | None = None):
    ids = sorted({int(i) for i in ids})
    bad = sorted(set(ids) & forbidden)
    AUDIT["calls"].append({"kind": kind, "n_frames": len(ids), "frame_ids": ids, "forbidden_hits": bad, **(extra or {})})
    _flush()
    if bad:
        raise LeakError(f"{kind}: held-out/buffer frame ids {bad}")


def _flush():
    if AUDIT.get("path"):
        Path(AUDIT["path"]).write_text(json.dumps(AUDIT, indent=1) + "\n")


def _sweep(old, new):
    """Replace every binding of `old` in loaded icshm and script modules by `new`."""
    for mod in list(sys.modules.values()):
        name = getattr(mod, "__name__", "") or ""
        if not (name.startswith("icshm") or hasattr(mod, "__file__") and str(getattr(mod, "__file__", "")).startswith(str(REPO / "scripts"))):
            continue
        for attr, val in list(vars(mod).items()):
            if val is old:
                setattr(mod, attr, new)


def install(split_path: Path, init_cameras: str):
    split = json.loads(Path(split_path).read_text())
    sets = split["sets"]
    train = {int(f) for f in sets["train_labeled"]} | {int(f) for f in sets["train_unlabeled"]}
    forbidden = {int(f) for s in ("val_interpolation", "val_extrapolation", "excluded_buffer") for f in sets[s]}
    AUDIT.update(split_path=str(split_path), split_sha256=split["sha256"], init_cameras=init_cameras,
                 n_train=len(train), n_forbidden=len(forbidden))
    frozen_norm, frozen_tri = _cameras.normalize_scene, _tri.triangulate_tracks

    @functools.wraps(frozen_norm)
    def normalize_scene(cameras):
        if init_cameras == "train":
            missing = train - set(cameras)
            if missing:
                raise LeakError(f"normalize_scene: training cameras missing {sorted(missing)[:10]}")
            cameras = {fid: cameras[fid] for fid in sorted(cameras) if fid in train}
            _record("normalize_scene", cameras, forbidden)
        else:
            AUDIT["calls"].append({"kind": "normalize_scene", "n_frames": len(cameras), "mode": "all cameras"}); _flush()
        return frozen_norm(cameras)

    @functools.wraps(frozen_tri)
    def triangulate_tracks(tracks, cameras, cfg, max_tracks=None):
        if init_cameras == "train":
            cams = {fid: c for fid, c in cameras.cameras.items() if fid in train}
            cameras = _cameras.CameraSet(cameras=cams, intrinsics=cameras.intrinsics)
            used = {fid for obs in tracks.values() for fid, _x, _y in obs if fid in cams}
            _record("triangulate_tracks (observations used)", used, forbidden)
        out = frozen_tri(tracks, cameras, cfg, max_tracks=max_tracks)
        AUDIT["calls"].append({"kind": "triangulate_tracks result", "num_points": int(out.points.shape[0]),
                               "points_sha256": hashlib.sha256(out.points.double().numpy().tobytes()).hexdigest(),
                               "rejection_counts": out.rejection_counts}); _flush()
        return out

    _cameras.normalize_scene = normalize_scene
    _tri.triangulate_tracks = triangulate_tracks
    _sweep(frozen_norm, normalize_scene)
    _sweep(frozen_tri, triangulate_tracks)

    # audit-only wrappers (behaviour unchanged)
    import icshm.data.init_colors as _ic
    import icshm.training.semantic as _sem
    import icshm.training.trainer as _tr
    frozen_col, frozen_lab, frozen_sampler = _ic.colorize_sparse_cloud, _sem.read_training_label_maps, _tr.FrameSampler

    @functools.wraps(frozen_col)
    def colorize_sparse_cloud(*a, train_frame_ids=None, **k):
        _record("colorize_sparse_cloud train_frame_ids", train_frame_ids or [], forbidden)
        return frozen_col(*a, train_frame_ids=train_frame_ids, **k)

    @functools.wraps(frozen_lab)
    def read_training_label_maps(annotation_paths, frame_ids, *a, **k):
        _record("read_training_label_maps (label initialisation)", frame_ids, forbidden)
        out = frozen_lab(annotation_paths, frame_ids, *a, **k)
        _record("read_training_label_maps result", list(out), forbidden)
        return out

    class FrameSampler(frozen_sampler):
        def __init__(self, frame_ids, *a, **k):
            _record("FrameSampler (training loader)", list(frame_ids), forbidden)
            super().__init__(frame_ids, *a, **k)

    for old, new, mod in ((frozen_col, colorize_sparse_cloud, _ic), (frozen_lab, read_training_label_maps, _sem),
                          (frozen_sampler, FrameSampler, _tr)):
        for attr, val in list(vars(mod).items()):
            if val is old:
                setattr(mod, attr, new)
        _sweep(old, new)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print(__doc__); return 2
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-path", type=Path, required=True)
    ap.add_argument("--init-cameras", choices=("train", "all"), default="train")
    ap.add_argument("--audit", type=Path, default=None)
    a = ap.parse_args(argv[:i])
    inner = argv[i + 1:]
    if str(a.split_path) not in inner and str(a.split_path.resolve()) not in inner:
        print(f"BLOCKER: the entry point's arguments must contain --split-path {a.split_path}", file=sys.stderr)
        return 2
    script = REPO / "scripts" / inner[0]
    AUDIT["path"] = str(a.audit) if a.audit else None
    AUDIT["entry_point"] = inner
    AUDIT["wrapper_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    install(a.split_path, a.init_cameras)
    sys.argv = [str(script), *inner[1:]]
    try:
        runpy.run_path(str(script), run_name="__main__")
        rc = 0
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    AUDIT["entry_point_rc"] = rc
    _flush()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
