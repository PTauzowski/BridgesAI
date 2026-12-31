#!/usr/bin/env python
"""Run a trained ISENet on the DTU test scans, fuse the depth maps and optionally score them.

    python test.py --ckpt <run>/model_000015.ckpt --test-root <dtu_test> --prior-root <priors> \
        --outdir <out> [--eval --obs-mask-dir <ObsMask> --stl-dir <Points/stl>]

Inference uses 5 views (section 4.2.2) at the CasMVSNet test resolution (images fitted into
--max-w x --max-h and rounded down to a multiple of 32: 1600 x 1184 by default). Filtering keeps
pixels with confidence > 0.9 that agree with >= 4 source views (0.25 px, 1% depth). Scoring
calls the repository's scripts/dtu_evaluate.py in point-cloud mode, one scan at a time.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from isenet.data import DtuTestDataset, read_img, read_scan_list, scale_to_fit  # noqa: E402
from isenet.fusion import fuse_scan, write_point_ply  # noqa: E402
from isenet.io import read_cam_file, read_pair_file, read_pfm, write_pfm  # noqa: E402
from isenet.model import ISENet, IsenetConfig  # noqa: E402
from isenet.variants import VARIANTS, needs_inputs  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def save_diagnostics(path, sample, out):
    """Per-stage arrays of one reference view for the paper figures (figures.py)."""
    arrays = {"image": sample["imgs"][0, 0].permute(1, 2, 0).numpy()}
    if "sparse" in sample:
        s = sample["sparse"][0, 0].numpy()
        arrays["sparse"] = np.where(s[1] > 0.5, s[0], np.inf)
    if "edges" in sample:
        arrays["canny"] = sample["edges"][0, 0, 0].numpy()
    for key in ("stage1", "stage2", "stage3"):
        stage = out[key]
        arrays[f"{key}_depth"] = stage["depth"][0].cpu().numpy()
        arrays[f"{key}_confidence"] = stage["photometric_confidence"][0].cpu().numpy()
        if "edge_mask" in stage:
            arrays[f"{key}_edge_mask"] = stage["edge_mask"][0].cpu().numpy()
            # hypotheses and probabilities on edge pixels only (full volumes are too large to keep)
            mask = stage["edge_mask"][0]
            arrays[f"{key}_edge_pixels"] = torch.nonzero(mask).cpu().numpy().astype(np.int32)
            arrays[f"{key}_edge_values"] = stage["depth_values"][0][:, mask].T.cpu().numpy()
            arrays[f"{key}_edge_prob"] = stage["prob_volume"][0][:, mask].T.cpu().numpy()
    np.savez_compressed(path, **arrays)


def infer_scan(model, dataset_kwargs, scan, outdir, device, diag_views=()):
    dataset = DtuTestDataset(scans=[scan], **dataset_kwargs)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)
    (outdir / scan / "depth_est").mkdir(parents=True, exist_ok=True)
    (outdir / scan / "confidence").mkdir(parents=True, exist_ok=True)
    times = []
    for sample in loader:
        started = time.time()
        with torch.no_grad():
            out = model(sample["imgs"].to(device), {k: v.to(device) for k, v in sample["proj_matrices"].items()},
                        sample["depth_values"].to(device),
                        sparse=sample["sparse"].to(device) if "sparse" in sample else None,
                        edges=sample["edges"].to(device) if "edges" in sample else None)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - started)
        vid = int(sample["ref_view"][0])
        write_pfm(outdir / scan / "depth_est" / f"{vid:08d}.pfm", out["depth"][0].cpu().numpy())
        write_pfm(outdir / scan / "confidence" / f"{vid:08d}.pfm", out["photometric_confidence"][0].cpu().numpy())
        if vid in diag_views:
            save_diagnostics(outdir / scan / f"diagnostics_{vid:08d}.npz", sample, out)
    return float(np.mean(times)) if times else 0.0


def fuse(test_root, outdir, scan, max_h, max_w, args):
    pairs = read_pair_file(test_root / scan / "pair.txt")
    views = {}
    for ref, _ in pairs:
        depth_path = outdir / scan / "depth_est" / f"{ref:08d}.pfm"
        if not depth_path.exists():
            continue
        K, E, _, _ = read_cam_file(test_root / scan / f"cams/{ref:08d}_cam.txt")
        img, K_scaled = scale_to_fit(read_img(test_root / scan / f"images/{ref:08d}.jpg"), K, max_w, max_h)
        views[ref] = {"depth": read_pfm(depth_path), "confidence": read_pfm(outdir / scan / "confidence" / f"{ref:08d}.pfm"),
                      "K": K_scaled.astype(np.float64), "E": E.astype(np.float64), "image": img}
    points, colours, stats = fuse_scan(views, pairs, conf=args.conf, min_views=args.min_views,
                                       pixel_thresh=args.pixel_thresh, rel_depth_thresh=args.rel_depth_thresh)
    number = scan.replace("scan", "")
    ply = outdir / (f"isenet_{int(number):03d}.ply" if number.isdigit() else f"isenet_{scan}.ply")
    write_point_ply(ply, points, colours)
    return ply, len(points), stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--prior-root", type=Path)
    parser.add_argument("--test-list", default=str(HERE / "lists/dtu/test.txt"))
    parser.add_argument("--scans", nargs="*", help="subset of the test list, e.g. scan24")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--nviews", type=int, default=5)
    parser.add_argument("--interval-scale", type=float, default=1.06)
    parser.add_argument("--max-h", type=int, default=1200)
    parser.add_argument("--max-w", type=int, default=1600)
    parser.add_argument("--conf", type=float, default=0.9)
    parser.add_argument("--min-views", type=int, default=4)
    parser.add_argument("--pixel-thresh", type=float, default=0.25)
    parser.add_argument("--rel-depth-thresh", type=float, default=0.01)
    parser.add_argument("--diag-views", type=int, nargs="*", default=[23],
                        help="reference views whose per-stage arrays are kept for figures")
    parser.add_argument("--skip-inference", action="store_true", help="re-fuse existing depth maps")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--obs-mask-dir", type=Path, default=REPO / "data_external/DTU/SampleSet/MVS Data/ObsMask")
    parser.add_argument("--stl-dir", type=Path, default=REPO / "data_external/DTU/Points/stl")
    parser.add_argument("--eval-python", default=sys.executable)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.ckpt, map_location=device, weights_only=True)
    if "config" in state:
        config = IsenetConfig.from_dict(state["config"])
        weights = state["model"]
    else:  # a released CasMVSNet checkpoint: same module names, used to check the data and scoring path
        config = IsenetConfig(**VARIANTS["casmvsnet"])
        weights = {k.removeprefix("module."): v for k, v in state["model"].items()}
    model = ISENet(config).to(device).eval()
    model.load_state_dict(weights)
    flags = {k: getattr(config, k) for k in ("use_sf", "use_ef", "use_sh", "use_eh")}
    use_sparse, use_edges = needs_inputs(flags)
    dataset_kwargs = dict(test_root=str(args.test_root), nviews=args.nviews, interval_scale=args.interval_scale,
                          max_h=args.max_h, max_w=args.max_w,
                          prior_root=str(args.prior_root) if args.prior_root else None,
                          use_sparse=use_sparse, use_edges=use_edges)

    args.outdir.mkdir(parents=True, exist_ok=True)
    scans = args.scans or read_scan_list(args.test_list)
    summary = {"ckpt": str(args.ckpt), "model": config.to_dict(),
               "filter": {"conf": args.conf, "min_views": args.min_views, "pixel_thresh": args.pixel_thresh,
                          "rel_depth_thresh": args.rel_depth_thresh},
               "nviews": args.nviews, "max_hw": [args.max_h, args.max_w], "scans": {}}
    for scan in scans:
        entry = {}
        if not args.skip_inference:
            entry["seconds_per_view"] = infer_scan(model, dataset_kwargs, scan, args.outdir, device,
                                                   set(args.diag_views))
        started = time.time()
        ply, n_points, stats = fuse(args.test_root, args.outdir, scan, args.max_h, args.max_w, args)
        entry.update(ply=str(ply), points=n_points, fusion_seconds=round(time.time() - started, 1),
                     mean_final_keep=float(np.mean([s["final"] for s in stats.values()])))
        if args.eval:
            result_path = args.outdir / f"eval_{scan}.json"
            subprocess.run([args.eval_python, str(REPO / "scripts/dtu_evaluate.py"), "--input", str(ply),
                            "--scan", scan.replace("scan", ""), "--mode", "pcd",
                            "--obs-mask-dir", str(args.obs_mask_dir), "--stl-dir", str(args.stl_dir),
                            "--output", str(result_path)], check=True)
            entry["eval"] = json.loads(result_path.read_text())
        summary["scans"][scan] = entry
        if device.type == "cuda":
            summary["peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        print(scan, json.dumps({k: v for k, v in entry.items() if k != "eval"}), flush=True)
        (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
