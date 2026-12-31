"""Load a trained checkpoint once and render any camera into undistorted pinhole space.

Mirrors the refusal rules of `scripts/render_submission.py` (which stays unchanged): semantic
maps are rendered from the checkpoint's M0 logits only with the sealed arm config whose hash
the checkpoint recorded; an RGB-only checkpoint gets explicit all-background placeholders and
says so; population alignment and class count are checked. The backend is the training
config's own `backend` block, and the checkpoint's recorded training-config hash must agree.

gsplat is reached only through `icshm.model.render` / `icshm.model.semantic_render`, which
import it lazily, so this module imports on a CPU-only machine; rendering needs CUDA.
"""

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from icshm.geometry.cameras import Camera, SceneTransform, apply_scene_transform
from icshm.utils.config import RgbTrainConfig, canonical_config_hash, load_config, load_semantic_arm_config, resolve_config

SEMANTIC_RENDERED = "rendered_from_semantic_logits"
SEMANTIC_PLACEHOLDER = "unavailable_rgb_only_reference_checkpoint"


class CheckpointRenderError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class LoadedCheckpoint:
    model: object
    semantic_logits: object  # torch.Tensor [N, K] or None
    semantic_cfg: object
    backend_cfg: object
    record: dict


def load_for_rendering(checkpoint_path: Path, train_config_path: Path, arm_config_path, device: str,
                       expected_sha256: str = None) -> LoadedCheckpoint:
    from icshm.model.gaussian_model import GaussianModel

    checkpoint_sha256 = sha256_file(checkpoint_path)
    if expected_sha256 is not None and checkpoint_sha256 != expected_sha256.lower():
        raise CheckpointRenderError(f"checkpoint SHA-256 {checkpoint_sha256} != expected {expected_sha256}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hashes = checkpoint.get("hashes") or {}

    train_cfg = resolve_config(load_config(train_config_path, RgbTrainConfig))
    train_hash = canonical_config_hash(train_cfg)
    recorded_train = hashes.get("train_config_sha256")
    if recorded_train is not None and recorded_train != train_hash:
        raise CheckpointRenderError(f"checkpoint was trained under train config {recorded_train}, not {train_hash} "
                                    f"({train_config_path}); the backend would not be the training backend")

    semantic_logits, semantic_cfg, arm_hash, arm_hash_key = None, None, None, None
    if "semantic_state" in checkpoint:
        if arm_config_path is None:
            raise CheckpointRenderError("this checkpoint carries semantic logits but no arm config was given; "
                                        "semantic render parameters are never guessed")
        arm_cfg, arm_hash_key = load_semantic_arm_config(arm_config_path)
        semantic_cfg = arm_cfg.semantic
        arm_hash = canonical_config_hash(arm_cfg)
        recorded = hashes.get(arm_hash_key)
        if recorded is None or recorded != arm_hash:
            raise CheckpointRenderError(f"checkpoint records {arm_hash_key}={recorded}, arm config hashes to {arm_hash}")
        semantic_logits = checkpoint["semantic_state"]["logits"]
    elif arm_config_path is not None:
        raise CheckpointRenderError("an arm config was given but the checkpoint carries no semantic_state")

    model = GaussianModel.from_state_dict({k: v.to(device) for k, v in checkpoint["model_state"].items()})
    if semantic_logits is not None:
        semantic_logits = semantic_logits.to(device)
        if semantic_logits.shape[0] != model.means.shape[0]:
            raise CheckpointRenderError(f"{semantic_logits.shape[0]} logits for {model.means.shape[0]} Gaussians")
        if semantic_logits.shape[1] != semantic_cfg.num_classes:
            raise CheckpointRenderError(f"{semantic_logits.shape[1]} classes in checkpoint, "
                                        f"{semantic_cfg.num_classes} in arm config")
    record = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_completed_step": checkpoint.get("completed_step"),
        "checkpoint_hashes": hashes,
        "num_gaussians": int(model.means.shape[0]),
        "train_config_path": str(train_config_path),
        "train_config_sha256": train_hash,
        "backend": asdict(train_cfg.backend),
        "semantic_status": SEMANTIC_RENDERED if semantic_logits is not None else SEMANTIC_PLACEHOLDER,
        "semantic_arm_config_path": None if arm_config_path is None else str(arm_config_path),
        "semantic_arm_config_hash_key": arm_hash_key,
        "semantic_arm_config_sha256": arm_hash,
    }
    del checkpoint
    return LoadedCheckpoint(model=model, semantic_logits=semantic_logits, semantic_cfg=semantic_cfg,
                            backend_cfg=train_cfg.backend, record=record)


def render_pinhole(loaded: LoadedCheckpoint, camera: Camera, transform: SceneTransform) -> tuple:
    """-> (float32 RGB [H, W, 3] in [0, 1] clamp NOT yet applied, uint8 class ids [H, W]).
    The camera is rendered with its own K and size, no distortion (training's pinhole space)."""
    from icshm.model.render import render
    from icshm.model.semantic_render import rasterize_semantic, semantic_class_ids

    normalized = apply_scene_transform(camera, transform)
    backend = loaded.backend_cfg
    output = render(loaded.model, normalized, backend, sh_degree_active=backend.sh_degree_max)
    rgb = output.rgb.clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy()
    if loaded.semantic_logits is None:
        class_ids = np.zeros((camera.height, camera.width), dtype=np.uint8)
    else:
        semantic = rasterize_semantic(
            loaded.model, loaded.semantic_logits, normalized, backend,
            temperature=loaded.semantic_cfg.temperature,
            probability_epsilon=loaded.semantic_cfg.probability_epsilon,
            background_id=loaded.semantic_cfg.background_id,
        )
        class_ids = semantic_class_ids(semantic.probabilities).detach().cpu().numpy().astype(np.uint8)
    return rgb, class_ids
