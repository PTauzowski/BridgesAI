"""WP5-E: one organizer camera, two fixed modality-specific 3D Gaussian supports.

    RGB        <- the RGB support (B_global seed 29), an RGB-only radiance field
    semantics  <- the semantic support (C0 seed 29), the frozen WP5-FINAL semantic field

Both supports are loaded by the FROZEN `checkpoint_renderer.load_for_rendering` and rendered by
the FROZEN `checkpoint_renderer.render_pinhole`, unchanged. This module adds only the role
guards and the per-camera composition; it contains no rasterization, no camera maths and no
output-space logic. Nothing is blended: colors, opacities, geometry, logits and depths of the
two supports never meet. The assignment is global and fixed -- it cannot depend on the camera,
the view name, a metric, a class, or anything else.

Guards (each is a hard error):
  * both expected SHA-256 values are REQUIRED; each file must hash to its own
  * the two roles must be two different files, and each file must be the one the coordinate-
    identity record assigns to that role -- so the roles cannot be swapped silently
  * the coordinate-identity record must carry the verdict IDENTICAL_AND_COMPATIBLE, and every
    camera must be rendered through exactly the scene normalization that record proved
  * the RGB support must be RGB-only (it cannot be the semantic checkpoint: the frozen loader
    refuses a checkpoint with logits when no arm config is given); its all-background
    placeholder class map is checked to be exactly that and then discarded, never written
  * the semantic support must carry real, finite, aligned logits and be rendered from them

`render_pinhole` of the semantic support also renders that support's own RGB, which is
discarded. That costs one extra RGB rasterization per view; in exchange the semantic class ids
come out of byte-for-byte the code path the frozen C0 package was produced by.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from icshm.export.checkpoint_renderer import (
    SEMANTIC_PLACEHOLDER, SEMANTIC_RENDERED, CheckpointRenderError, LoadedCheckpoint, load_for_rendering,
    render_pinhole,
)

ROLE_RGB = "rgb"
ROLE_SEMANTIC = "semantic"
COORDINATE_VERDICT_OK = "IDENTICAL_AND_COMPATIBLE"
MODE = "dual_support"
ROUTING = ("fixed and global: every camera's RGB is rendered exclusively from the RGB support and "
           "its semantic class map exclusively from the semantic support; nothing is blended or "
           "selected per view, pixel, class or pose")


class DualSupportError(CheckpointRenderError):
    pass


@dataclass
class DualSupport:
    rgb: LoadedCheckpoint
    semantic: LoadedCheckpoint
    coordinate_identity: dict
    record: dict


def _is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())


def read_coordinate_identity(path) -> dict:
    """The gate-1 record (scripts/make_identity_record.py). Refused unless its verdict is OK."""
    if path is None:
        raise DualSupportError("dual-support rendering needs the coordinate-identity record; it is never assumed")
    path = Path(path)
    if not path.is_file():
        raise DualSupportError(f"coordinate-identity record not found: {path}")
    raw = path.read_bytes()
    record = json.loads(raw)
    if record.get("verdict") != COORDINATE_VERDICT_OK:
        raise DualSupportError(f"coordinate identity is {record.get('verdict')!r}, not {COORDINATE_VERDICT_OK!r} "
                               f"({path}); the two supports may not be rendered under one camera")
    for role in (ROLE_RGB, ROLE_SEMANTIC):
        if not _is_sha256(((record.get("supports") or {}).get(role) or {}).get("sha256")):
            raise DualSupportError(f"coordinate-identity record names no {role} checkpoint digest")
    normalization = record.get("scene_normalization") or {}
    if "center" not in normalization or "scale" not in normalization:
        raise DualSupportError("coordinate-identity record carries no scene normalization")
    record["_record_path"] = str(path)
    record["_record_sha256"] = hashlib.sha256(raw).hexdigest()
    return record


def check_roles(rgb_record: dict, semantic_record: dict, identity: dict,
                expected_rgb_sha256: str, expected_semantic_sha256: str) -> None:
    """Every role guard that can be checked from the loaders' records and the gate-1 record."""
    for label, value in (("expected RGB", expected_rgb_sha256), ("expected semantic", expected_semantic_sha256)):
        if not _is_sha256(value):
            raise DualSupportError(f"{label} checkpoint SHA-256 is required in dual-support mode (got {value!r})")
    rgb_sha, semantic_sha = rgb_record["checkpoint_sha256"], semantic_record["checkpoint_sha256"]
    if rgb_sha != expected_rgb_sha256.lower():
        raise DualSupportError(f"RGB checkpoint {rgb_sha} != expected {expected_rgb_sha256}")
    if semantic_sha != expected_semantic_sha256.lower():
        raise DualSupportError(f"semantic checkpoint {semantic_sha} != expected {expected_semantic_sha256}")
    if rgb_sha == semantic_sha:
        raise DualSupportError("the RGB and the semantic support are the same file; dual mode needs two supports")
    proved = identity["supports"]
    if rgb_sha != proved[ROLE_RGB]["sha256"] or semantic_sha != proved[ROLE_SEMANTIC]["sha256"]:
        swapped = rgb_sha == proved[ROLE_SEMANTIC]["sha256"] and semantic_sha == proved[ROLE_RGB]["sha256"]
        raise DualSupportError(
            ("the RGB and semantic checkpoints are SWAPPED relative to" if swapped else "the checkpoints are not the pair")
            + f" the coordinate-identity record (rgb {proved[ROLE_RGB]['sha256']}, "
              f"semantic {proved[ROLE_SEMANTIC]['sha256']})")
    if rgb_record["semantic_status"] != SEMANTIC_PLACEHOLDER:
        raise DualSupportError(f"the RGB support must be RGB-only; its semantic status is {rgb_record['semantic_status']!r}")
    if semantic_record["semantic_status"] != SEMANTIC_RENDERED:
        raise DualSupportError(f"the semantic support does not render learned semantics "
                               f"(status {semantic_record['semantic_status']!r}); a placeholder is never a submission")
    if rgb_record["train_config_sha256"] != semantic_record["train_config_sha256"]:
        raise DualSupportError("the two supports were checked against different training configs")


def check_semantic_logits(semantic: LoadedCheckpoint) -> dict:
    logits = semantic.semantic_logits
    if logits is None:
        raise DualSupportError("the semantic support carries no semantic logits")
    num_gaussians = int(semantic.model.means.shape[0])
    if tuple(logits.shape) != (num_gaussians, semantic.semantic_cfg.num_classes):
        raise DualSupportError(f"semantic logits {tuple(logits.shape)} do not align with {num_gaussians} Gaussians "
                               f"x {semantic.semantic_cfg.num_classes} classes")
    finite = bool(logits.isfinite().all().item())
    if not finite:
        raise DualSupportError("the semantic logits contain non-finite values")
    argmax_counts = np.bincount(logits.argmax(dim=1).detach().cpu().numpy(), minlength=logits.shape[1])
    if argmax_counts[1:].sum() == 0:
        raise DualSupportError("every semantic Gaussian argmaxes to background: that is a placeholder, not semantics")
    return {"shape": list(logits.shape), "finite": finite, "argmax_class_counts": argmax_counts.tolist()}


def load_dual_support(rgb_checkpoint, expected_rgb_sha256, semantic_checkpoint, expected_semantic_sha256,
                      train_config, semantic_arm_config, coordinate_identity_path, device,
                      loader=load_for_rendering) -> DualSupport:
    """Load both supports with the frozen loader (both resident at once) and apply every guard.

    The RGB support is loaded WITHOUT an arm config: the frozen loader then refuses any checkpoint
    that carries semantic logits, so a semantic checkpoint can never become the RGB source."""
    identity = read_coordinate_identity(coordinate_identity_path)
    for label, value in (("expected RGB", expected_rgb_sha256), ("expected semantic", expected_semantic_sha256)):
        if not _is_sha256(value):
            raise DualSupportError(f"{label} checkpoint SHA-256 is required in dual-support mode (got {value!r})")
    if semantic_arm_config is None:
        raise DualSupportError("the semantic support needs its sealed arm config; render parameters are never guessed")
    rgb = loader(rgb_checkpoint, train_config, None, device, expected_sha256=expected_rgb_sha256)
    semantic = loader(semantic_checkpoint, train_config, semantic_arm_config, device,
                      expected_sha256=expected_semantic_sha256)
    check_roles(rgb.record, semantic.record, identity, expected_rgb_sha256, expected_semantic_sha256)
    logits_record = check_semantic_logits(semantic)
    record = {
        "mode": MODE,
        "work_package": "WP5E_DUAL_SUPPORT",
        "modality_routing": ROUTING,
        # No single checkpoint produced this package; consumers keyed on one digest must not
        # mistake either support for "the" checkpoint.
        "checkpoint_sha256": None,
        "rgb_checkpoint_sha256": rgb.record["checkpoint_sha256"],
        "semantic_checkpoint_sha256": semantic.record["checkpoint_sha256"],
        "num_gaussians": {ROLE_RGB: rgb.record["num_gaussians"], ROLE_SEMANTIC: semantic.record["num_gaussians"]},
        "rgb_support": rgb.record,
        "semantic_support": {**semantic.record, "semantic_logits": logits_record},
        "coordinate_identity": {
            "record_path": identity["_record_path"], "record_sha256": identity["_record_sha256"],
            "verdict": identity["verdict"], "scene_normalization": identity["scene_normalization"],
        },
        "models_resident": "simultaneously",
        "rgb_support_placeholder_semantics": "rendered by the frozen loader, verified all-background, discarded",
        "semantic_support_rgb": "rendered by the frozen render_pinhole, discarded",
    }
    return DualSupport(rgb=rgb, semantic=semantic, coordinate_identity=identity, record=record)


def check_transform(transform, identity: dict) -> None:
    """The camera must go through exactly the normalization gate 1 proved -- bit for bit."""
    proved = identity["scene_normalization"]
    center = [float(v) for v in transform.center.tolist()]
    if center != [float(v) for v in proved["center"]] or float(transform.scale) != float(proved["scale"]):
        raise DualSupportError(f"the scene normalization in use (center {center}, scale {transform.scale}) is not the "
                               f"one the coordinate-identity record proved (center {proved['center']}, "
                               f"scale {proved['scale']})")
    if not (math.isfinite(transform.scale) and transform.scale > 0):
        raise DualSupportError("non-positive or non-finite scene scale")


def dual_render_fn(dual: DualSupport, counters: dict = None, render_pinhole_fn=render_pinhole,
                   fatal_all_background_views: bool = False):
    """-> render(camera, transform) returning (RGB from the RGB support, class ids from the semantic
    support), the same contract as the single-checkpoint renderer."""
    counters = counters if counters is not None else {}
    counters.setdefault("dual_views_rendered", 0)
    counters.setdefault("all_background_semantic_views", [])

    def render(camera, transform):
        check_transform(transform, dual.coordinate_identity)
        rgb, placeholder = render_pinhole_fn(dual.rgb, camera, transform)
        if placeholder.shape != (camera.height, camera.width) or placeholder.any():
            raise DualSupportError(f"view {camera.image_name!r}: the RGB support produced a non-placeholder class "
                                   "map; it is not the RGB-only support")
        _discarded_rgb, class_ids = render_pinhole_fn(dual.semantic, camera, transform)
        if not class_ids.any():
            counters["all_background_semantic_views"].append(camera.image_name)
            if fatal_all_background_views:
                raise DualSupportError(f"view {camera.image_name!r}: the semantic support rendered an all-background "
                                       "map (placeholder signature); fatal in this run")
        counters["dual_views_rendered"] += 1
        return rgb, class_ids

    return render
