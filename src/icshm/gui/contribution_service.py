"""WP6-A service: contribution diagnostics for the inspector's models, cameras, output spaces and GT.

Every method runs on the ONE render worker (icshm.gui.workers) -- the same queue as exact renders --
so gsplat is never entered from two threads. The GUI receives plain dicts and numpy arrays.
DIAGNOSTIC ONLY: nothing here writes to a model, a checkpoint, the render cache or an export package.
"""

import logging
import time
from collections import OrderedDict
from functools import partial
from typing import Optional

import numpy as np
import torch

from icshm.gui import contribution as C
from icshm.gui.rendering import ACTIVE

log = logging.getLogger("icshm.gui")
ROLE_SEMANTIC, ROLE_RGB = "semantic", "rgb"
LEDGER_SETS = ("current", "interpolation", "extrapolation", "held_out")


def _peak_memory() -> dict:
    out = {}
    if torch.cuda.is_available():
        out["gpu_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    try:
        import resource

        out["process_max_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
            1 if __import__("sys").platform == "darwin" else 1024)
    except Exception:
        pass
    return out


class ContributionService:
    def __init__(self, controller, cache_size: int = 4):
        self.controller = controller
        self.cache_size = max(1, int(cache_size))
        self._states = OrderedDict()
        self._maps = {}

    # --- resolution -------------------------------------------------------------------------------
    def resolve(self, source: str, role: str) -> tuple:
        """(model key, loaded checkpoint) for a source and modality. ACTIVE -> the WP5-E roles."""
        c = self.controller
        if source == ACTIVE:
            dual = c.load_active()
            return (c.registry.active.semantic, dual.semantic) if role == ROLE_SEMANTIC else \
                (c.registry.active.rgb, dual.rgb)
        entry = c.registry.models[source]
        if role == ROLE_SEMANTIC and not entry.has_semantics:
            raise C.DecompositionError(f"{source} has no semantics")
        if source in (c.registry.active.rgb, c.registry.active.semantic):
            c.load_active()
        return source, c.store.get(source)

    def view(self, camera_index: int):
        return self.controller.cameras.views[int(camera_index)]

    def normalized_camera(self, source: str, camera_index: int):
        from icshm.geometry.cameras import apply_scene_transform

        transform = self.controller.cameras.transform
        if source == ACTIVE:
            from icshm.export.dual_support import check_transform

            check_transform(transform, self.controller.load_active().coordinate_identity)
        return apply_scene_transform(self.view(camera_index).camera, transform)

    def output_map(self, camera_index: int, space: str) -> C.OutputSpaceMap:
        key = (self.view(camera_index).name, space)
        if key not in self._maps:
            self._maps[key] = C.OutputSpaceMap(self.view(camera_index), space)
        return self._maps[key]

    def state(self, source: str, camera_index: int, role: str = ROLE_SEMANTIC) -> tuple:
        """(key, loaded, normalized camera, ViewState), cached per (model, role, camera)."""
        if not self.controller.environment.get("exact_rendering"):
            from icshm.gui.render_controller import RenderUnavailable

            raise RenderUnavailable("contribution diagnostics need the REAL gsplat CUDA backend; sealed PNGs carry no "
                                    "per-Gaussian information and gsplat is never emulated")
        key, loaded = self.resolve(source, role)
        camera = self.normalized_camera(source, camera_index)
        cache_key = (key, role, self.view(camera_index).name)
        if cache_key in self._states:
            self._states.move_to_end(cache_key)
            return key, loaded, camera, self._states[cache_key]
        start = time.perf_counter()
        builder = C.semantic_view_state if role == ROLE_SEMANTIC else C.rgb_view_state
        state = builder(loaded, camera, key=key)
        state.record["seconds"] = time.perf_counter() - start
        self._states[cache_key] = state
        while len(self._states) > self.cache_size:
            self._states.popitem(last=False)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return key, loaded, camera, state

    def clear(self) -> None:
        self._states.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def display_identity(self, state, camera_index: int, space: str, class_ids_output: Optional[np.ndarray]) -> dict:
        """The attributed class map, mapped into the output space, must equal the displayed exact map."""
        if class_ids_output is None or state.role != ROLE_SEMANTIC:
            return {"checked": False}
        mapped = self.output_map(camera_index, space).to_output(state.class_ids)
        same = bool(np.array_equal(mapped, class_ids_output))
        if not same:
            raise C.DecompositionError("the attributed class map does not equal the displayed exact class map "
                                       f"({int((mapped != class_ids_output).sum())} pixels differ)")
        return {"checked": True, "identical_pixels": int(mapped.size)}

    # --- pixel --------------------------------------------------------------------------------------
    def _attribute(self, source, camera_index, space, u, v, role):
        key, loaded, camera, state = self.state(source, camera_index, role)
        mapping = self.output_map(camera_index, space)
        x, y = mapping.source_pixel(int(u), int(v))
        colors_fn = partial(C.sh_colors, loaded, camera, state) if role == ROLE_RGB else None
        attribution = C.attribute_pixel(state, x, y, colors_fn=colors_fn)
        return key, loaded, camera, state, mapping, attribution

    def pixel(self, source: str, camera_index: int, space: str, u: int, v: int, class_id: Optional[int] = None,
              role: str = ROLE_SEMANTIC, sort: str = "class", top_k: Optional[int] = 25, min_share: float = 0.0,
              highlight: str = "top10", displayed_ids: Optional[np.ndarray] = None, gt_ids: Optional[np.ndarray] = None) -> dict:
        start = time.perf_counter()
        key, loaded, camera, state, mapping, a = self._attribute(source, camera_index, space, u, v, role)
        identity = self.display_identity(state, camera_index, space, displayed_ids)
        if role == ROLE_SEMANTIC:
            cls = a.argmax_frozen if class_id is None else int(class_id)
        else:
            cls = 0
        extra = {"checkpoint_sha256": state.checkpoint_sha256, "source": source, "output_space": space,
                 "output_pixel": {"u": int(u), "v": int(v)}, "output_space_mapping": mapping.describe(),
                 "display_identity": identity, "selected_class": C.CLASS_NAMES.get(cls) if role == ROLE_SEMANTIC else None}
        if gt_ids is not None:
            extra["gt_class"] = C.CLASS_NAMES.get(int(gt_ids[int(v), int(u)]))
        record = C.pixel_record(a, cls, sort, top_k, min_share, extra=extra)
        if role == ROLE_SEMANTIC and gt_ids is not None and 0 < int(gt_ids[int(v), int(u)]) != a.argmax_frozen:
            record["missed_class_evidence"] = C.fn_pixel_pattern(a, int(gt_ids[int(v), int(u)]))
        highlight_ids = C.highlight_selection(a, cls, highlight)
        record["highlight"] = {"mode": highlight, "count": int(highlight_ids.size)}
        record["latency_seconds"] = time.perf_counter() - start
        return {"record": record, "highlight_ids": highlight_ids, "model_key": key,
                "highlight_positions": _positions(loaded, highlight_ids),
                "ray": self.ray(source, camera_index, a.pixel, a.replay.depth), "memory": _peak_memory()}

    def ray(self, source: str, camera_index: int, pixel: tuple, depths: np.ndarray) -> np.ndarray:
        """[2, 3] segment in the normalized world from the camera centre through the pixel centre."""
        camera = self.normalized_camera(source, camera_index)
        w2c = camera.world_to_camera.double().cpu()
        R, t = w2c[:3, :3], w2c[:3, 3]
        K = camera.K_raw.double().cpu()
        direction = torch.linalg.solve(K, torch.tensor([pixel[0] + 0.5, pixel[1] + 0.5, 1.0], dtype=torch.float64))
        far = float(np.max(depths)) * 1.15 if len(depths) else 1.0
        centre = -R.T @ t
        end = R.T @ (direction * far - t)
        return torch.stack([centre, end]).numpy().astype(np.float32)

    # --- regions --------------------------------------------------------------------------------------
    def region(self, source: str, camera_index: int, space: str, masks: dict, class_id: int, top_n: int = 100,
               role: str = ROLE_SEMANTIC) -> dict:
        """masks: name -> bool [H, W] in the OUTPUT space. One forward + backward for all of them."""
        start = time.perf_counter()
        key, loaded, camera, state = self.state(source, camera_index, role)
        mapping = self.output_map(camera_index, space)
        names = [n for n, m in masks.items() if m is not None and m.any()]
        if not names:
            return {"regions": {}, "note": "every requested region is empty"}
        out, highlight = {}, {}
        for chunk in range(0, len(names), C.MAX_REGION_CHANNELS):
            part = names[chunk:chunk + C.MAX_REGION_CHANNELS]
            maps = torch.from_numpy(np.stack([mapping.multiplicity(masks[n]) for n in part]))
            integrals = C.integrate_regions(state, loaded, camera, maps)
            for j, name in enumerate(part):
                ledger = C.region_ledger(state, integrals, j, class_id, top_n=top_n)
                ledger.update({"output_pixels": int(masks[name].sum()), "output_space": space})
                out[name] = ledger
                highlight[name] = C.region_top_ids(state, integrals, j, class_id, 50)
                highlight[name + "_positions"] = _positions(loaded, highlight[name])
        return {"model": key, "checkpoint_sha256": state.checkpoint_sha256, "camera": state.camera_name,
                "class_id": int(class_id), "regions": out, "highlight_ids": highlight,
                "latency_seconds": time.perf_counter() - start, "memory": _peak_memory()}

    def error_region_masks(self, predicted: np.ndarray, gt: np.ndarray, class_id: int, u: Optional[int] = None,
                           v: Optional[int] = None) -> dict:
        masks = C.error_masks(predicted, gt, class_id)
        out = {f"full_{k}": m for k, m in masks.items()}
        if u is not None:
            for name, m in masks.items():
                if m[v, u]:
                    out[f"connected_{name}"] = C.connected_region(m, u, v)
        return out

    def view_contribution(self, source: str, camera_index: int, space: str, role: str = ROLE_SEMANTIC) -> dict:
        """Per-Gaussian integrated weight over the whole output image, and per-class mass (semantic)."""
        start = time.perf_counter()
        key, loaded, camera, state = self.state(source, camera_index, role)
        mapping = self.output_map(camera_index, space)
        full = np.ones((state.height, state.width), bool)
        integrals = C.integrate_regions(state, loaded, camera, torch.from_numpy(mapping.multiplicity(full))[None])
        weight = integrals.weights[:, 0].double()
        per_class = (state.probabilities.double() * weight[:, None]).cpu().numpy() if role == ROLE_SEMANTIC else None
        weight = weight.cpu().numpy()
        return {"model": key, "camera": state.camera_name, "output_space": space, "weight": weight,
                "class_mass": per_class, "visible_gaussians": int((weight > 0).sum()),
                "checks": integrals.checks, "latency_seconds": time.perf_counter() - start, "memory": _peak_memory()}

    # --- Gaussian -> pixels -------------------------------------------------------------------------------
    def gaussian_influence(self, source: str, camera_index: int, space: str, gaussian: int,
                           class_id: int = 2, role: str = ROLE_SEMANTIC) -> dict:
        start = time.perf_counter()
        key, loaded, camera, state = self.state(source, camera_index, role)
        mapping = self.output_map(camera_index, space)
        footprint = C.gaussian_footprints(state, loaded, camera, [int(gaussian)])[0].cpu().numpy()
        probability = float(state.probabilities[int(gaussian), class_id]) if role == ROLE_SEMANTIC else None
        stats = C.footprint_stats(footprint, probability, mapping.to_output)
        heat = mapping.to_output(footprint)
        return {"model": key, "gaussian": int(gaussian), "camera": state.camera_name, "output_space": space,
                "class_id": class_id, "class_probability": probability, "stats": stats, "heatmap": heat,
                "latency_seconds": time.perf_counter() - start}

    def camera_ledger(self, source: str, gaussian: int, camera_set: str, current_index: int, class_id: int = 2,
                      threshold: float = 1.0, role: str = ROLE_SEMANTIC, limit: int = 120) -> dict:
        """Integrated weight (pinhole pixels) of ONE Gaussian over a camera set, on demand."""
        from icshm.gui.cameras import LABEL_EXTRAPOLATION, LABEL_INTERPOLATION

        cameras = self.controller.cameras
        if camera_set == "current":
            indices = [int(current_index)]
        else:
            wanted = {"interpolation": {LABEL_INTERPOLATION}, "extrapolation": {LABEL_EXTRAPOLATION},
                      "held_out": {LABEL_INTERPOLATION, LABEL_EXTRAPOLATION}}[camera_set]
            indices = [i for i, view in enumerate(cameras.views) if cameras.label(view) in wanted][:limit]
        start = time.perf_counter()
        rows = []
        key, loaded = self.resolve(source, role)
        for index in indices:
            camera = self.normalized_camera(source, index)
            builder = C.semantic_view_state if role == ROLE_SEMANTIC else C.rgb_view_state
            state = builder(loaded, camera, key=key)  # not cached: a ledger walks many cameras
            footprint = C.gaussian_footprints(state, loaded, camera, [int(gaussian)])[0]
            total = float(footprint.double().sum())
            p = float(state.probabilities[int(gaussian), class_id]) if role == ROLE_SEMANTIC else 1.0
            rows.append({"camera": cameras.views[index].name, "frame_id": int(cameras.views[index].camera.frame_id),
                         "label": cameras.label(cameras.views[index]), "integrated_weight": total,
                         "integrated_class_contribution": total * p, "max_weight": float(footprint.max())})
            del state, footprint
        weights = np.array([r["integrated_weight"] for r in rows]) if rows else np.zeros(0)
        strongest = sorted(rows, key=lambda r: -r["integrated_weight"])[:10]
        return {"model": key, "gaussian": int(gaussian), "camera_set": camera_set, "cameras": len(rows),
                "threshold_integrated_weight": threshold,
                "cameras_above_threshold": int((weights > threshold).sum()),
                "max_integrated_weight": float(weights.max()) if weights.size else 0.0,
                "median_integrated_weight": float(np.median(weights)) if weights.size else 0.0,
                "strongest": strongest, "rows": rows, "space": "pinhole pixels of each camera",
                "latency_seconds": time.perf_counter() - start}

    # --- comparisons -------------------------------------------------------------------------------------
    def compare_pixel(self, keys: list, camera_index: int, space: str, u: int, v: int, class_id: int = 2,
                      top_k: int = 10) -> dict:
        """The same output pixel of the same camera object in several semantic models."""
        per = {}
        camera_ids = set()
        for key in keys:
            result = self.pixel(key, camera_index, space, u, v, class_id=class_id, top_k=top_k)
            record = result["record"]
            camera_ids.add((record["camera"], record["pinhole_pixel"]["x"], record["pinhole_pixel"]["y"]))
            table = record["table"]
            per[key] = {"final_class": record["predicted_class"], "semantic_vector": record["frozen_value"],
                        "background_transmittance": record["residual_transmittance_T_final"],
                        "contributors": table["contributors"], "selected_class_value": table["class_value"],
                        "selected_class_gaussian_mass": table["gaussian_class_value"],
                        "coverage": table["coverage_of_class_value"], "top": table["rows"][:top_k],
                        "highlight_ids": result["highlight_ids"]}
        assert len(camera_ids) == 1, "comparison must attribute the identical camera pixel in every model"
        pairs = {}
        registry = self.controller.registry
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                pairs[f"{a}|{b}"] = C.gaussian_correspondence(
                    a, b, self.state(a, camera_index)[3].num_gaussians, self.state(b, camera_index)[3].num_gaussians,
                    registry.lineage or {})
        return {"camera": next(iter(camera_ids)), "class_id": class_id, "models": per, "correspondence": pairs}

    def contribution_difference(self, key_a: str, key_b: str, camera_index: int, space: str, class_id: int) -> dict:
        """Rendered FIELD difference (no Gaussian matching): Gaussian class-k mass v_k - bg_k and residual T."""
        fields = {}
        for key in (key_a, key_b):
            _, _, _, state = self.state(key, camera_index)
            mapping = self.output_map(camera_index, space)
            t_final = (1.0 - state.alpha).cpu().numpy()
            q = state.output[class_id].cpu().numpy()
            # Gaussian-supplied class mass: v_k minus the background term (v ~= q up to the eps clamp)
            gaussian_mass = q - (t_final if class_id == int(state.background.argmax()) else 0.0)
            fields[key] = {"mass": mapping.to_output(gaussian_mass), "t_final": mapping.to_output(t_final)}
        diff = fields[key_a]["mass"] - fields[key_b]["mass"]
        return {"class_id": class_id, "difference": diff, "abs_difference": np.abs(diff),
                "t_final_difference": fields[key_a]["t_final"] - fields[key_b]["t_final"],
                "summary": {"mean_abs": float(np.abs(diff).mean()), "max_abs": float(np.abs(diff).max())},
                "note": "rendered-field difference; Gaussian indices are not matched"}

    def dual_cross(self, camera_index: int, space: str, u: int, v: int, class_id: Optional[int] = None,
                   highlight: str = "cover90") -> dict:
        """WP5-E: RGB contributors in the RGB support vs semantic contributors in the semantic support."""
        semantic = self.pixel(ACTIVE, camera_index, space, u, v, class_id=class_id, highlight=highlight)
        rgb = self.pixel(ACTIVE, camera_index, space, u, v, role=ROLE_RGB, highlight=highlight)
        s_rec, r_rec = semantic["record"], rgb["record"]
        return {"semantic": semantic, "rgb": rgb, "summary": {
            "semantic_model": s_rec["model"], "rgb_model": r_rec["model"],
            "semantic_contributors": s_rec["kernel"]["contributors"], "rgb_contributors": r_rec["kernel"]["contributors"],
            "semantic_T_final": s_rec["residual_transmittance_T_final"],
            "rgb_T_final": r_rec["residual_transmittance_T_final"],
            "semantic_depth_range": _depth_range(s_rec), "rgb_depth_range": _depth_range(r_rec),
            "index_correspondence": "none: different Gaussian populations (compare positions, not indices)"}}

    # --- frame diagnostic (090 / 091) ---------------------------------------------------------------------
    def frame_diagnostic(self, camera_index: int, space: str, class_id: int = 2, max_pixels: int = 150,
                         seed: int = 20260918) -> dict:
        """Support presence along the camera rays of the GT class-k region, for the active pair.
        Descriptive: tallies the forward-pass pattern of a deterministic sample of FN pixels."""
        start = time.perf_counter()
        view = self.view(camera_index)
        gt = self.controller.ground_truth(view.camera.frame_id, space)
        if gt is None:
            return {"available": False, "reason": "no GT for this camera"}
        gt_ids = gt[1]
        _, _, _, sem = self.state(ACTIVE, camera_index, ROLE_SEMANTIC)
        _, _, _, rgb = self.state(ACTIVE, camera_index, ROLE_RGB)
        mapping = self.output_map(camera_index, space)
        predicted = mapping.to_output(sem.class_ids)
        masks = C.error_masks(predicted, gt_ids, class_id)
        gt_region = gt_ids == class_id
        sem_alpha, rgb_alpha = mapping.to_output(sem.alpha.cpu().numpy()), mapping.to_output(rgb.alpha.cpu().numpy())
        q = mapping.to_output(sem.output[class_id].cpu().numpy())

        def stats(mask):
            if not mask.any():
                return None
            return {"pixels": int(mask.sum()), "semantic_support_alpha_mean": float(sem_alpha[mask].mean()),
                    "rgb_support_alpha_mean": float(rgb_alpha[mask].mean()),
                    "semantic_class_probability_mean": float(q[mask].mean()),
                    "semantic_alpha_below_0.5_fraction": float((sem_alpha[mask] < 0.5).mean()),
                    "rgb_alpha_below_0.5_fraction": float((rgb_alpha[mask] < 0.5).mean())}

        fn_v, fn_u = np.nonzero(masks["fn"])
        rng = np.random.default_rng(seed)
        pick = rng.choice(fn_v.size, size=min(max_pixels, fn_v.size), replace=False) if fn_v.size else []
        tally, examples = {}, []
        for i in pick:
            x, y = mapping.source_pixel(int(fn_u[i]), int(fn_v[i]))
            a = C.attribute_pixel(sem, x, y)
            evidence = C.fn_pixel_pattern(a, class_id)
            tally[evidence["pattern"]] = tally.get(evidence["pattern"], 0) + 1
            if len(examples) < 5:
                examples.append({"output_pixel": [int(fn_u[i]), int(fn_v[i])], **evidence})
        return {"available": True, "camera": view.name, "output_space": space, "class": C.CLASS_NAMES[class_id],
                "gt_region": stats(gt_region), "tp": stats(masks["tp"]), "fn": stats(masks["fn"]),
                "fp": stats(masks["fp"]), "fn_pattern_sample": {"sampled": int(len(pick)), "of": int(fn_v.size),
                                                               "seed": seed, "tally": tally, "examples": examples},
                "question": "Is the miss due to no semantic-support contribution along the ray, or to existing "
                            "support composited below competing/background mass? (descriptive; not causal)",
                "latency_seconds": time.perf_counter() - start}


def _positions(loaded, ids) -> np.ndarray:
    ids = np.asarray(ids, dtype=np.int64)
    if ids.size == 0:
        return np.zeros((0, 3), np.float32)
    means = loaded.model.means
    return means[torch.as_tensor(ids, device=means.device)].detach().float().cpu().numpy()


def _depth_range(record: dict):
    depths = [r["depth"] for r in record["table"]["rows"]]
    return [min(depths), max(depths)] if depths else None
