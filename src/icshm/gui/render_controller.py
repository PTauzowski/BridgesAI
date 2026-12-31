"""The inspector's backend, without Qt: registry + model store + exact renderer + cameras + GT.

Every method is called from the ONE render worker thread (icshm.gui.workers), so CUDA is never
used concurrently. The GUI only ever receives finished numpy arrays and plain dicts.
"""

import logging
from dataclasses import dataclass
from typing import Optional

from icshm.gui.cameras import CameraSet, load_camera_set
from icshm.gui.models import ModelStore, environment_status, gaussian_attributes
from icshm.gui.registry import Registry, sha256_file, verify_against_sealed_records
from icshm.gui.rendering import ACTIVE, ExactRenderer, GroundTruth, RenderResult
from icshm.gui.sealed import FORMAL_EVALUATION, SealedRenders

log = logging.getLogger("icshm.gui")


class RenderUnavailable(RuntimeError):
    """Exact rendering needs CUDA + the real gsplat backend; it is never emulated."""


@dataclass
class RenderRequest:
    camera_index: int
    output_space: str = "distorted"
    source: str = ACTIVE              # ACTIVE -> WP5-E pair; otherwise a registry key
    semantic_source: Optional[str] = None  # defaults to `source` for a single model


class InspectorController:
    def __init__(self, registry: Registry, device: Optional[str] = None, camera_source=None, dataset_config=None,
                 renderer: Optional[ExactRenderer] = None, store: Optional[ModelStore] = None,
                 environment: Optional[dict] = None, model_capacity: int = 4):
        self.registry = registry
        self.environment = environment if environment is not None else environment_status()
        self.device = device or ("cuda" if self.environment["cuda"] else "cpu")
        self.store = store or ModelStore(registry, self.device, capacity=model_capacity)
        self.renderer = renderer or ExactRenderer()
        self.camera_source = camera_source
        self.cameras: Optional[CameraSet] = None
        self.gt = GroundTruth(dataset_config) if dataset_config is not None else None
        self._attributes = {}
        # Without CUDA (e.g. Apple Silicon) exact renders can only be SHOWN, never produced: sealed
        # A6000 outputs of the frozen renderer, verified against their run manifests.
        self.sealed = SealedRenders.from_registry_yaml(registry.sealed_renders, registry.root) \
            if registry.sealed_renders else None
        self._contributions = None

    @property
    def contributions(self):
        """WP6-A contribution diagnostics (lazy; runs on the same single render worker)."""
        if self._contributions is None:
            from icshm.gui.contribution_service import ContributionService

            self._contributions = ContributionService(self)
        return self._contributions

    # --- startup ---------------------------------------------------------------------------------
    def verify_registry(self) -> dict:
        report = verify_against_sealed_records(self.registry)
        for key, row in report.items():
            log.info("registry %s: sealed digest %s", key, "matches" if row["matches"] else f"MISMATCH/absent ({row['sealed']})")
        return report

    def load_cameras(self) -> CameraSet:
        user = self.camera_source is not None
        source = self.camera_source or self.registry.released_colmap_dir
        self.cameras = load_camera_set(source, released_colmap_dir=self.registry.released_colmap_dir,
                                       split_path=None if user else self.registry.split,
                                       split_manifest_sha256=self.registry.split_manifest_sha256, user_cameras=user)
        log.info("cameras: %d from %s", len(self.cameras.views), source)
        return self.cameras

    def load_active(self):
        if self.store.dual is not None:
            return self.store.dual
        dual = self.store.load_active()
        log.info("active WP5-E pair loaded: RGB %s (%s…), semantics %s (%s…), coordinate identity %s",
                 self.registry.active.rgb, dual.record["rgb_checkpoint_sha256"][:12], self.registry.active.semantic,
                 dual.record["semantic_checkpoint_sha256"][:12], dual.record["coordinate_identity"]["verdict"])
        return dual

    def load_model(self, key: str):
        loaded = self.store.get(key)
        log.info("model %s loaded (sha %s…, %d Gaussians, %s)", key, loaded.record["checkpoint_sha256"][:12],
                 loaded.record["num_gaussians"], loaded.record["semantic_status"])
        return loaded

    def checkpoint_sha_ok(self, key: str) -> bool:
        entry = self.registry.models[key]
        return entry.exists() and sha256_file(entry.checkpoint) == entry.sha256

    # --- 3D attributes ---------------------------------------------------------------------------
    def attributes(self, key: str):
        if key not in self._attributes:
            if key in (self.registry.active.rgb, self.registry.active.semantic):
                self.load_active()  # the active pair is only ever loaded through the dual-support path
            self._attributes[key] = gaussian_attributes(key, self.store.get(key))
        return self._attributes[key]

    # --- exact rendering -------------------------------------------------------------------------
    def sealed_allowed(self) -> bool:
        """Sealed renders are keyed by RELEASED frame ids; a user camera file never matches them."""
        return self.sealed is not None and self.camera_source is None

    def render(self, request: RenderRequest, prefer_kind=None):
        if not self.environment.get("exact_rendering"):
            return self._sealed(request, prefer_kind)
        view = self.cameras.views[request.camera_index]
        transform = self.cameras.transform
        if request.source == ACTIVE:
            dual = self.load_active()
            result = self.renderer.render(self.registry.active.rgb, dual.rgb, self.registry.active.semantic,
                                          dual.semantic, view, transform, request.output_space, dual=dual)
        else:
            rgb_model = self.store.get(request.source)
            semantic_key = request.semantic_source or request.source
            semantic_model = self.store.get(semantic_key) if semantic_key != request.source else rgb_model
            result = self.renderer.render(request.source, rgb_model, semantic_key, semantic_model, view, transform,
                                          request.output_space)
        log.info("render %s | rgb=%s sem=%s | %s | %.2fs", view.name, result.rgb_source, result.semantic_source,
                 request.output_space, result.seconds)
        return result

    def _sealed(self, request: RenderRequest, prefer_kind=None) -> RenderResult:
        if not self.sealed_allowed():
            raise RenderUnavailable(self.environment.get("message") or "exact rendering unavailable")
        view = self.cameras.views[request.camera_index]
        frame = int(view.camera.frame_id)
        if request.semantic_source and request.semantic_source != request.source:
            raise RenderUnavailable("sealed renders exist per model only; mixed RGB/semantic sources need live rendering")
        loaded = self.sealed.load(request.source, request.output_space, frame, prefer_kind=prefer_kind)
        if loaded["rgb"] is None:
            spaces = self.sealed.spaces(request.source)
            raise RenderUnavailable(
                f"{self.environment.get('message')}  No SEALED A6000 render of {request.source} exists for camera "
                f"{view.name} in {request.output_space} space (sealed spaces for this source: {spaces or 'none'}; "
                "sealed renders cover the held-out views only).")
        if request.source == ACTIVE:
            rgb_key, sem_key = self.registry.active.rgb, self.registry.active.semantic
        else:
            rgb_key = sem_key = request.source
        record = {"sealed": loaded["provenance"], "sealed_kinds": loaded["kinds"],
                  "note": "SEALED exact render produced on the A6000 by the frozen renderer; not re-rendered here"}
        log.info("sealed render %s | %s | %s | %s", view.name, request.source, request.output_space, loaded["provenance"])
        return RenderResult(rgb=loaded["rgb"], class_ids=loaded["semantic"], rgb_source=rgb_key,
                            semantic_source=sem_key if loaded["semantic"] is not None else None, camera_name=view.name,
                            frame_id=frame, output_space=request.output_space, record=record, provenance="sealed")

    def compare(self, key_a: str, key_b: str, camera_index: int, output_space: str) -> tuple:
        """Two models at the SAME camera object and transform -- nothing about the camera is recomputed.
        Sealed comparisons draw both sides from the same artifact kind where possible, so RGB
        quantization and border conventions match; any mismatch is recorded on the result."""
        prefer = None
        if not self.environment.get("exact_rendering") and self.sealed is not None:
            historical = [k for k in (key_a, key_b)
                          if all(s.kind == FORMAL_EVALUATION for s in self.sealed.sources.get(k, []))]
            prefer = FORMAL_EVALUATION if historical else None
        a = self.render(RenderRequest(camera_index, output_space, key_a), prefer_kind=prefer)
        b = self.render(RenderRequest(camera_index, output_space, key_b), prefer_kind=prefer)
        assert a.camera_name == b.camera_name and a.output_space == b.output_space
        return a, b

    def sealed_summary(self, source: str, frame_id: int) -> Optional[str]:
        """Which sealed renders exist for this camera (display text), or None when not applicable."""
        if self.environment.get("exact_rendering") or not self.sealed_allowed():
            return None
        keys = [source] if source != ACTIVE else [ACTIVE]
        parts = []
        for space in ("distorted", "undistorted"):
            found = {}
            for key in keys:
                found.update(self.sealed.available(key, space, frame_id))
            if found:
                parts.append(f"{space}: {'+'.join(sorted(found))}")
        return "; ".join(parts) or "none for this camera"

    def ground_truth(self, frame_id: int, output_space: str):
        if self.gt is None:
            return None
        try:
            return self.gt.get(frame_id, output_space)
        except Exception as exc:
            log.warning("GT unavailable for frame %s: %s", frame_id, exc)
            return None
