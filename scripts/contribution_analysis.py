#!/usr/bin/env python
r"""Which Gaussians produce correct, false and missed cable labels? (Section 4.6.3, Figure 14) Needs a CUDA GPU.

    python scripts/contribution_analysis.py --registry <model_registry.yaml> --output-dir <dir> --near-plane 0.2 \
        --frames 7 3 13 2 56 55 --primary 3 --secondary 13 --diag-frames 13 2 56 55

The alpha blending of the renderer is replayed for every analysed pixel and split into the contribution (blending
weight times class score) of each Gaussian; the replay is checked against the renderer at every analysed pixel.
gsplat.rasterization is wrapped as in scripts/evaluate_at_near_plane.py, so the render, the sums over image regions and
the replay use the same near plane. The registry names the two checkpoints of the two-model system (keys B_global = RGB
model, C0 = joint model); scripts/make_model_registry.py writes it.

Steps, each timed and stored in contribution.json:
  1  the gsplat CUDA backend (version 1.5.3)
  2  loading of the RGB model and the joint model
  3  render of the view --primary
  4  contributors of one cable pixel
  5  contributors of one falsely labelled and one missed cable pixel (against the annotation)
  6  view --secondary: contributors to the colour (RGB model) and to the label (joint model) at one pixel
  7  run time and memory of the analysis
  8  for the views --frames: share of the false cable labels that comes from Gaussians that are most probably cable,
     from Gaussians that never support a correct cable pixel, and from Gaussians far from the scene centre (radius
     above 1.5)
  9  contributors at the missed cable pixels, in the view with most of them and in the views --diag-frames
Nothing is trained or changed.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

FRAMES_INVESTIGATION = (6, 31, 84, 90, 91)
FAR_FIELD_RADIUS = 1.5     # normalized world; the released camera cloud has p90 radius 1 (display convention)
CLUSTER_VOXEL = 0.05       # normalized units, for grouping zero-TP stay_cable-argmax Gaussians into clusters


def _centroid_pixel(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    cy, cx = ys.mean(), xs.mean()
    i = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
    return int(xs[i]), int(ys[i])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", type=Path, required=True, help="written by scripts/make_model_registry.py")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--space", default="distorted", choices=("distorted", "undistorted"))
    parser.add_argument("--near-plane", type=float, required=True)
    parser.add_argument("--frames", type=int, nargs="+", required=True)
    parser.add_argument("--primary", type=int, required=True)
    parser.add_argument("--secondary", type=int, required=True)
    parser.add_argument("--diag-frames", type=int, nargs="+", required=True)
    args = parser.parse_args()
    global FRAMES_INVESTIGATION
    FRAMES_INVESTIGATION = tuple(args.frames)
    P, S = args.primary, args.secondary
    import evaluate_at_near_plane
    near_seen = evaluate_at_near_plane.patch_gsplat(args.near_plane)

    import torch

    report = {"kind": "CONTRIBUTION_ANALYSIS", "near_plane": args.near_plane,
              "frames": list(FRAMES_INVESTIGATION), "primary": P, "secondary": S, "diag_frames": list(args.diag_frames),
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "output_space": args.space, "steps": {}}

    def step(name, fn):
        start = time.perf_counter()
        value = fn()
        report["steps"][name] = {"seconds": round(time.perf_counter() - start, 4), **(value or {})}
        brief = {k: v for k, v in report["steps"][name].items() if not isinstance(v, (list, dict))}
        print(f"  PASS {name}: {brief}")
        return value

    if not torch.cuda.is_available():
        print("no CUDA device. gsplat's rasterizer is CUDA-only and the contribution "
              "decomposition is never emulated.", file=sys.stderr)
        return 2

    from icshm.gui import contribution as C
    from icshm.gui.contribution_service import _peak_memory
    from icshm.gui.registry import load_registry
    from icshm.gui.render_controller import InspectorController, RenderRequest
    from icshm.gui.rendering import ACTIVE

    def backend():
        import gsplat
        from gsplat.cuda._backend import _C

        assert _C is not None, "gsplat CUDA backend did not load"
        C.check_gsplat_version(gsplat)
        return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "gsplat": gsplat.__version__,
                "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)}

    step("1_real_gsplat_backend", backend)
    registry = load_registry(args.registry, root=REPO_ROOT)
    controller = InspectorController(registry, device="cuda", dataset_config=REPO_ROOT / "configs/dataset/icshm2026.yaml")
    cameras = controller.load_cameras()
    service = controller.contributions
    space = args.space
    idx = {f: cameras.index_of_frame(f) for f in set(FRAMES_INVESTIGATION) | {P, S} | set(args.diag_frames)}

    step("2_load_active_pair", lambda: {"rgb": controller.load_active().record["rgb_checkpoint_sha256"],
                                        "semantic": controller.load_active().record["semantic_checkpoint_sha256"]})
    shown = {}

    def render_primary():
        r = controller.render(RenderRequest(idx[P], space))
        shown[P] = r
        return {"render_seconds": round(r.seconds, 3), "sources": [r.rgb_source, r.semantic_source]}

    step("3_render_primary", render_primary)
    picked = {}

    def click_pixel():
        ids = shown[P].class_ids
        u, v = _centroid_pixel(ids == 2) or (ids.shape[1] // 2, ids.shape[0] // 2)
        cold = service.pixel(ACTIVE, idx[P], space, u, v, displayed_ids=ids, highlight="top10")
        warm = service.pixel(ACTIVE, idx[P], space, u, v, displayed_ids=ids, highlight="top10")
        rec = cold["record"]
        picked["pixel"] = (u, v)
        return {"pixel": [u, v], "predicted": rec["predicted_class"], "verified": rec["reconstruction"]["verified"],
                "max_abs_error": rec["reconstruction"]["max_abs_error"], "alpha_error": rec["reconstruction"]["alpha_error"],
                "display_identity_pixels": rec["display_identity"].get("identical_pixels"),
                "contributors": rec["kernel"]["contributors"], "top10_coverage": rec["table"]["coverage_of_class_value"],
                "highlighted": int(len(cold["highlight_positions"])),
                "latency_cold_s": round(rec["latency_seconds"], 4),
                "latency_warm_s": round(warm["record"]["latency_seconds"], 4), "record": rec}

    step("4_click_semantic_pixel_primary", click_pixel)

    def fp_fn():
        gt = controller.ground_truth(P, space)
        assert gt is not None, "GT for the primary view is required"
        ids = shown[P].class_ids
        masks = C.error_masks(ids, gt[1], 2)
        out = {}
        for name in ("fp", "fn"):
            where = _centroid_pixel(masks[name])
            if where is None:
                out[name] = f"no such pixel in {P:03d}"
                continue
            rec = service.pixel(ACTIVE, idx[P], space, *where, class_id=2, displayed_ids=ids, gt_ids=gt[1])["record"]
            out[name] = rec
        return out

    step("5_fp_and_fn_stay_cable_pixels_primary", fp_fn)

    def dual_secondary():
        r = controller.render(RenderRequest(idx[S], space))
        shown[S] = r
        u, v = _centroid_pixel(r.class_ids == 2) or (742, 418)
        out = service.dual_cross(idx[S], space, u, v, class_id=2)
        return {"pixel": [u, v], "summary": out["summary"],
                "semantic_verified": out["semantic"]["record"]["reconstruction"]["verified"],
                "rgb_verified": out["rgb"]["record"]["reconstruction"]["verified"],
                "rgb_max_abs_error": out["rgb"]["record"]["reconstruction"]["max_abs_error"]}

    step("6_secondary_rgb_vs_semantic_contributors", dual_secondary)

    def performance():
        torch.cuda.reset_peak_memory_stats()
        _, loaded, camera, state = service.state("C0", idx[S])
        rng = np.random.default_rng(7)
        lat = []
        for u, v in zip(rng.integers(0, state.width, 50), rng.integers(0, state.height, 50)):
            t = time.perf_counter()
            service.pixel("C0", idx[S], space, int(u), int(v))
            lat.append(time.perf_counter() - t)
        ids = shown[S].class_ids
        u, v = _centroid_pixel(ids == 2)
        block = np.zeros_like(ids, dtype=bool)
        block[max(0, v - 5):v + 5, max(0, u - 5):u + 5] = True
        t = time.perf_counter()
        service.region("C0", idx[S], space, {"block_100": block}, 2)
        region_100 = time.perf_counter() - t
        gt = controller.ground_truth(S, space)
        masks = C.error_masks(ids, gt[1], 2)
        biggest = max(("fn", "fp", "tp"), key=lambda k: masks[k].sum())
        seed = _centroid_pixel(masks[biggest])
        connected = C.connected_region(masks[biggest], *seed)
        t = time.perf_counter()
        service.region("C0", idx[S], space, {"connected": connected}, 2)
        region_connected = time.perf_counter() - t
        t = time.perf_counter()
        view = service.view_contribution("C0", idx[S], space)
        full_view = time.perf_counter() - t
        t = time.perf_counter()
        service.gaussian_influence("C0", idx[S], space, int(np.argmax(view["class_mass"][:, 2])))
        influence = time.perf_counter() - t
        t = time.perf_counter()
        ledger = service.camera_ledger("C0", int(np.argmax(view["class_mass"][:, 2])), "extrapolation", idx[S])
        ledger_s = time.perf_counter() - t

        def feel(seconds):
            return "interactive" if seconds < 0.3 else ("acceptable asynchronous" if seconds < 20 else "too slow")

        return {"pixel_latency_s": {"median": float(np.median(lat)), "p95": float(np.quantile(lat, 0.95)),
                                    "max": float(np.max(lat)), "feel": feel(float(np.median(lat)))},
                "region_100px_s": region_100, "region_100px_feel": feel(region_100),
                "connected_region": {"kind": biggest, "pixels": int(connected.sum()), "seconds": region_connected,
                                     "feel": feel(region_connected)},
                "full_view_accumulation_s": full_view, "full_view_feel": feel(full_view),
                "gaussian_influence_s": influence, "camera_ledger_extrapolation_s": ledger_s,
                "camera_ledger_cameras": ledger["cameras"], "camera_ledger_feel": feel(ledger_s),
                "state_build_s": state.record.get("seconds"), "n_isects": state.n_isects,
                "peak_gpu_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "peak_gpu_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3), **_peak_memory()}

    step("7_performance", performance)

    # --- investigation 1 ------------------------------------------------------------------------------
    def investigation_offcable():
        attrs = controller.attributes("C0")
        cable_argmax = attrs.argmax == 2
        radius = np.linalg.norm(attrs.means, axis=1)
        far = radius > FAR_FIELD_RADIUS
        n = attrs.count
        per_frame, tp_mass_all = {}, np.zeros(n)
        fp_mass_all, total_mass_all = np.zeros(n), np.zeros(n)
        for frame in FRAMES_INVESTIGATION:
            index = idx[frame]
            key, loaded, camera, state = service.state("C0", index)
            mapping = service.output_map(index, space)
            predicted = mapping.to_output(state.class_ids)
            gt = controller.ground_truth(frame, space)
            masks = C.error_masks(predicted, gt[1], 2)
            maps = np.stack([mapping.multiplicity(masks[k]) for k in ("tp", "fp", "fn")]
                            + [mapping.multiplicity(np.ones_like(predicted, dtype=bool))])
            integrals = C.integrate_regions(state, loaded, camera, torch.from_numpy(maps))
            p_cable = state.probabilities[:, 2].double()
            mass = (integrals.weights.double() * p_cable[:, None]).cpu().numpy()   # [N, 4] cable mass per region
            tp_mass_all += mass[:, 0]
            fp_mass_all += mass[:, 1]
            total_mass_all += mass[:, 3]
            fp_total = mass[:, 1].sum()
            order = np.argsort(-mass[:, 1])
            cover90 = int(np.searchsorted(np.cumsum(mass[order, 1]) / max(fp_total, 1e-12), 0.9) + 1)

            def share(group, column):
                total = mass[:, column].sum()
                return float(mass[group, column].sum() / total) if total > 0 else None

            per_frame[f"{frame:03d}"] = {
                "pixels": {k: int(m.sum()) for k, m in masks.items()},
                "cable_mass": {"tp_region": float(mass[:, 0].sum()), "fp_region": float(fp_total),
                               "fn_region": float(mass[:, 2].sum()), "whole_image": float(mass[:, 3].sum())},
                "fp_mass_share": {"stay_cable_argmax": share(cable_argmax, 1),
                                  "other_argmax": share(~cable_argmax, 1),
                                  "far_field_stay_cable_argmax": share(cable_argmax & far, 1)},
                "fp_contributors_covering_90pct": cover90,
                "stay_cable_argmax_contributing_here": int((integrals.weights[:, 3].cpu().numpy()[cable_argmax] > 0).sum()),
                "top10_fp_contributors": [
                    {"gaussian": int(i), "cable_mass": float(mass[i, 1]), "share": float(mass[i, 1] / max(fp_total, 1e-12)),
                     "argmax": C.CLASS_NAMES[int(attrs.argmax[i])], "confidence": float(attrs.confidence[i]),
                     "radius": float(radius[i]), "opacity": float(attrs.opacity[i])} for i in order[:10]],
                "checks": integrals.checks}
        # zero-TP stay_cable-argmax Gaussians: never on correctly predicted cable in these five views
        off = cable_argmax & (tp_mass_all == 0)
        keys = np.floor(attrs.means[off] / CLUSTER_VOXEL).astype(np.int64)
        ids = np.flatnonzero(off)
        clusters = {}
        for key, g in zip(map(tuple, keys), ids):
            clusters.setdefault(key, []).append(g)
        ranked = sorted(clusters.values(), key=len, reverse=True)[:10]
        fp_sum, total_sum = fp_mass_all.sum(), total_mass_all.sum()
        summary = {
            "definition": ("off-cable proxy = stay_cable-argmax Gaussians with ZERO cable mass on true-positive cable "
                           f"pixels in all of {list(FRAMES_INVESTIGATION)}; far field = normalized radius > "
                           f"{FAR_FIELD_RADIUS}; clusters = {CLUSTER_VOXEL}-unit voxels. Proxies, not the visual judgement."),
            "stay_cable_argmax": int(cable_argmax.sum()), "zero_tp_stay_cable_argmax": int(off.sum()),
            "zero_tp_that_contribute_anywhere_in_these_views": int((off & (total_mass_all > 0)).sum()),
            "far_field_stay_cable_argmax": int((cable_argmax & far).sum()),
            "share_of_fp_cable_mass": {"zero_tp_stay_cable_argmax": float(fp_mass_all[off].sum() / fp_sum) if fp_sum else None,
                                       "far_field_stay_cable_argmax": float(fp_mass_all[cable_argmax & far].sum() / fp_sum)
                                       if fp_sum else None,
                                       "all_stay_cable_argmax": float(fp_mass_all[cable_argmax].sum() / fp_sum) if fp_sum else None,
                                       "not_stay_cable_argmax": float(fp_mass_all[~cable_argmax].sum() / fp_sum) if fp_sum else None},
            "share_of_all_rendered_cable_mass": {"zero_tp_stay_cable_argmax": float(total_mass_all[off].sum() / total_sum)
                                                 if total_sum else None},
            "largest_zero_tp_clusters": [
                {"gaussians": len(c), "centroid": attrs.means[c].mean(axis=0).round(4).tolist(),
                 "radius": float(np.linalg.norm(attrs.means[c].mean(axis=0))),
                 "fp_cable_mass": float(fp_mass_all[c].sum()), "total_cable_mass": float(total_mass_all[c].sum()),
                 "contributing": int((total_mass_all[c] > 0).sum())} for c in ranked]}
        return {"per_frame": per_frame, "summary": summary}

    step("8_investigation_offcable_stay_cable", investigation_offcable)

    # --- investigation 2 and the diagnostic views ------------------------------------------------------------------
    def investigation_fn():
        fn_counts = {}
        for frame in FRAMES_INVESTIGATION:
            _, _, _, state = service.state("C0", idx[frame])
            predicted = service.output_map(idx[frame], space).to_output(state.class_ids)
            fn_counts[frame] = int(C.error_masks(predicted, controller.ground_truth(frame, space)[1], 2)["fn"].sum())
        worst = max(fn_counts, key=fn_counts.get)
        out = {"fn_pixels_per_frame": {f"{k:03d}": v for k, v in fn_counts.items()}, "highest_fn_frame": f"{worst:03d}",
               "highest_fn": service.frame_diagnostic(idx[worst], space, 2, max_pixels=200)}
        for frame in args.diag_frames:
            out[f"frame_{frame:03d}"] = service.frame_diagnostic(idx[frame], space, 2, max_pixels=200)
        return out

    step("9_investigation_fn_and_diag_frames", investigation_fn)

    report["peak_gpu_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["near_plane_wrapper"] = {"rasterization_calls_through_wrapper": near_seen["calls"], "near_plane_values_replaced": near_seen["replaced_near_planes"]}
    assert near_seen["calls"] > 0, "no render went through the near-plane wrapper"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "contribution.json"
    out.write_text(json.dumps(C.jsonable(report), indent=2, default=str) + "\n")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
