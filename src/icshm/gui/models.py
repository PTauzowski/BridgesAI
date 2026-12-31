"""Loading frozen checkpoints for inspection -- through the export path's own loader, never a copy.

* The ACTIVE submission pair (B_global RGB + C0 semantics) is loaded by the frozen
  `icshm.export.dual_support.load_dual_support`: the same role guards, SHA-256 gates and
  coordinate-identity record as `scripts/export_two_model_system.py`.
* Any other registered model is loaded by `load_for_rendering` of the frozen
  `icshm/export/checkpoint_renderer.py`, executed as a PRIVATE module instance in which exactly
  one binding -- the arm-config loader -- also accepts PR5-A3 / PR5-A4 arm schemas. This is the
  construction the sealed PR5-A3/A4 evaluators already use (scripts/evaluate_labels.py).
  Its exception class is aliased to the shared one so refusals have a single type.
  The file is not modified, and the module instance the exporter imports is never touched.

Nothing here writes to a checkpoint: files are opened read-only by `torch.load`, tensors are
moved to the render device, and 3D attributes are copied out with `.detach().cpu()`.
"""

import importlib.util
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from icshm.gui.registry import ModelEntry, Registry

FROZEN_RENDERER_PATH = Path(__file__).resolve().parents[1] / "export" / "checkpoint_renderer.py"
SH0_NORMALIZATION = 0.28209479177387814  # icshm.model.gaussian_model.SH0_NORMALIZATION

_private_renderer = None
_private_lock = threading.Lock()


def private_frozen_renderer():
    """A private instance of the frozen checkpoint_renderer whose arm loader knows PR5-A3/A4."""
    global _private_renderer
    with _private_lock:
        if _private_renderer is None:
            spec = importlib.util.spec_from_file_location("_wp6_private_checkpoint_renderer", FROZEN_RENDERER_PATH)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            frozen_loader = module.load_semantic_arm_config

            def arm_loader(path):
                from icshm.training.semantic_partition import (
                    PR5A4_ARM_HASH_KEY, is_pr5a4_arm_config, load_pr5a4_arm_config,
                )
                from icshm.training.semantic_timing import (
                    PR5A3_ARM_HASH_KEY, is_pr5a3_arm_config, load_pr5a3_arm_config,
                )
                if is_pr5a4_arm_config(path):
                    return load_pr5a4_arm_config(path), PR5A4_ARM_HASH_KEY
                if is_pr5a3_arm_config(path):
                    return load_pr5a3_arm_config(path), PR5A3_ARM_HASH_KEY
                return frozen_loader(path)

            module.load_semantic_arm_config = arm_loader
            # One refusal type everywhere: the private instance raises the SHARED error class, so a
            # digest mismatch on a historical arm is handled exactly like one on the active pair.
            from icshm.export.checkpoint_renderer import CheckpointRenderError

            module.CheckpointRenderError = CheckpointRenderError
            _private_renderer = module
        return _private_renderer


def environment_status() -> dict:
    """What this machine can do. Exact rendering needs CUDA and the real gsplat backend."""
    status = {"cuda": torch.cuda.is_available(), "gsplat": False, "gsplat_backend": False,
              "device_name": None, "message": ""}
    if status["cuda"]:
        status["device_name"] = torch.cuda.get_device_name(0)
    try:
        import gsplat  # noqa: F401
        status["gsplat"] = True
        if status["cuda"]:
            from gsplat.cuda._backend import _C
            status["gsplat_backend"] = _C is not None
    except Exception as exc:  # absence is a supported state, not an error
        status["gsplat_error"] = f"{type(exc).__name__}: {exc}"
    status["exact_rendering"] = status["cuda"] and status["gsplat_backend"]
    status["message"] = ("exact gsplat rendering available" if status["exact_rendering"] else
                         "EXACT RENDERING DISABLED: needs CUDA + the gsplat CUDA backend. "
                         "3D inspection of the serialized checkpoints still works.")
    return status


def load_entry(entry: ModelEntry, registry: Registry, device: str):
    """One registered model through the frozen loader (private instance), digest-gated."""
    if not entry.exists():
        raise FileNotFoundError(f"{entry.key}: checkpoint missing: {entry.checkpoint}")
    renderer = private_frozen_renderer()
    return renderer.load_for_rendering(entry.checkpoint, registry.train_config,
                                       entry.arm_config if entry.has_semantics else None, device,
                                       expected_sha256=entry.sha256)


def load_active_pair(registry: Registry, device: str):
    """The WP5-E submission pair through the frozen dual-support loader (all its guards)."""
    from icshm.export.dual_support import load_dual_support

    rgb, semantic = registry.models[registry.active.rgb], registry.models[registry.active.semantic]
    return load_dual_support(rgb.checkpoint, rgb.sha256, semantic.checkpoint, semantic.sha256,
                             registry.train_config, semantic.arm_config, registry.active.coordinate_identity, device)


class ModelStore:
    """Bounded LRU of loaded models. The active pair is pinned; others are evicted oldest-first."""

    def __init__(self, registry: Registry, device: str, capacity: int = 4, loader=load_entry,
                 pair_loader=load_active_pair):
        self.registry, self.device, self.capacity = registry, device, max(2, int(capacity))
        self._loader, self._pair_loader = loader, pair_loader
        self._models = OrderedDict()
        self.dual = None
        self.pinned = set()

    def load_active(self):
        if self.dual is None:
            self.dual = self._pair_loader(self.registry, self.device)
            self._models[self.registry.active.rgb] = self.dual.rgb
            self._models[self.registry.active.semantic] = self.dual.semantic
            self.pinned = {self.registry.active.rgb, self.registry.active.semantic}
        return self.dual

    def get(self, key: str):
        if key in self._models:
            self._models.move_to_end(key)
            return self._models[key]
        if key not in self.registry.models:
            raise KeyError(f"unknown model {key!r}")
        loaded = self._loader(self.registry.models[key], self.registry, self.device)
        self._models[key] = loaded
        self._evict()
        return loaded

    def _evict(self) -> None:
        while len(self._models) > self.capacity:
            victim = next((k for k in self._models if k not in self.pinned), None)
            if victim is None:
                return
            del self._models[victim]
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def loaded_keys(self) -> list:
        return list(self._models)

    def memory(self) -> dict:
        if self.device.startswith("cuda") and torch.cuda.is_available():
            return {"allocated": int(torch.cuda.memory_allocated()), "reserved": int(torch.cuda.memory_reserved())}
        return {}


@dataclass
class GaussianAttributes:
    """Per-Gaussian values copied out of a loaded model, for the RAW 3D view only."""
    key: str
    means: np.ndarray        # [N, 3] normalized world
    opacity: np.ndarray      # [N]   sigmoid(opacity_logits)
    scales: np.ndarray       # [N, 3] exp(log_scales)
    quats: np.ndarray        # [N, 4] wxyz as stored
    sh_dc_rgb: np.ndarray    # [N, 3] 0.5 + C0 * sh_dc, clipped -- view-independent approximation
    probs: Optional[np.ndarray]  # [N, K] the renderer's own class_probabilities, or None
    argmax: Optional[np.ndarray]
    confidence: Optional[np.ndarray]

    @property
    def count(self) -> int:
        return int(self.means.shape[0])

    @property
    def max_scale(self) -> np.ndarray:
        return self.scales.max(axis=1)


def gaussian_attributes(key: str, loaded) -> GaussianAttributes:
    model = loaded.model
    with torch.no_grad():
        means = model.means.detach().float().cpu().numpy()
        opacity = torch.sigmoid(model.opacity_logits.detach().float()).cpu().numpy()
        scales = torch.exp(model.log_scales.detach().float()).cpu().numpy()
        quats = model.quats.detach().float().cpu().numpy()
        sh_dc = model.sh_dc.detach().float().cpu().numpy().reshape(-1, 3)
        probs = argmax = confidence = None
        if loaded.semantic_logits is not None:
            from icshm.model.semantic_render import class_probabilities

            p = class_probabilities(loaded.semantic_logits.detach().float(), loaded.semantic_cfg.temperature)
            probs = p.cpu().numpy()
            argmax = probs.argmax(axis=1).astype(np.uint8)
            confidence = probs.max(axis=1)
    return GaussianAttributes(key=key, means=means, opacity=opacity, scales=scales, quats=quats,
                              sh_dc_rgb=np.clip(0.5 + SH0_NORMALIZATION * sh_dc, 0.0, 1.0),
                              probs=probs, argmax=argmax, confidence=confidence)
