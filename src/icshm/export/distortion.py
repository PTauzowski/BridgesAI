"""Re-distortion of pinhole renders into the original SIMPLE_RADIAL camera image space.

Training and evaluation work in UNDISTORTED pinhole space: `geometry.projection.
build_pinhole_remap` samples each raw (distorted) image at the forward-distorted position of
every pinhole pixel, keeping the original K and image size (`keep_original_K: true`). Renders
therefore come out in that pinhole space.

If the hidden reference images are the ORIGINAL camera images, a render must be moved back
into distorted space. For every distorted output pixel (u_d, v_d) this module finds the
pinhole pixel (u_u, v_u) whose forward SIMPLE_RADIAL projection lands on it -- the inverse of
`build_pinhole_remap`'s mapping -- and samples the pinhole render there:

    x_d = (u_d - cx) / fx,  y_d = (v_d - cy) / fy
    solve x_d = x_u (1 + k1 r_u^2), y_d = y_u (1 + k1 r_u^2),  r_u^2 = x_u^2 + y_u^2
    u_u = fx x_u + cx,  v_u = fy y_u + cy

RGB is sampled with cubic B-spline interpolation by default, or bilinearly on request
(`interpolation="bilinear"`, kept for compatibility, debugging and reproducing outputs made before
2026-09-16); class-ID maps are ALWAYS sampled with nearest neighbour (no invented class mixtures).
The cubic default was authorized by docs/WP0_RGB_REDISTORTION_INTERPOLATION_DECISION.md. It concerns
this OUTPUT re-distortion only: the training/evaluation undistortion of the input images
(`icshm.data.dataset._remap_rgb`, bilinear) is a different path and is unchanged. Cubic interpolation can overshoot [0, 1] near sharp edges; `overshoot_stats`
measures that before any clipping, so ringing is counted rather than hidden by quantization.
For k1 > 0 every distorted pixel maps strictly inside the pinhole canvas, so nothing is padded.
For k1 < 0 some samples can fall outside; they are clamped to the nearest edge pixel and
COUNTED (`outside_pixels`), never silently dropped. Nothing is ever cropped: the output always
has the camera's own width and height.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

SUPPORTED_MODELS = ("SIMPLE_RADIAL", "PINHOLE")
RGB_INTERPOLATIONS = {"bilinear": 1, "cubic": 3}  # scipy spline order
# Cubic since 2026-09-16: CUBIC_DEFAULT_AUTHORIZED, docs/WP0_RGB_REDISTORTION_INTERPOLATION_DECISION.md.
# Output re-distortion only; semantic maps are always nearest neighbour.
DEFAULT_RGB_INTERPOLATION = "cubic"


class DistortionError(ValueError):
    pass


@dataclass(frozen=True)
class RedistortionGrid:
    sample_x: np.ndarray  # [H, W] float64: pinhole-render x to sample for each distorted pixel
    sample_y: np.ndarray  # [H, W] float64
    inside: np.ndarray  # [H, W] bool: the sample lies inside [0, W-1] x [0, H-1]
    identity: bool  # True when k1 == 0 (PINHOLE): the grid is the pixel grid itself
    iterations: int
    max_inverse_residual_px: float  # max |forward(inverse(p)) - p| over the grid, in pixels

    @property
    def outside_pixels(self) -> int:
        return int((~self.inside).sum())

    def describe(self) -> dict:
        return {
            "identity": self.identity,
            "iterations": self.iterations,
            "max_inverse_residual_px": self.max_inverse_residual_px,
            "outside_pixels": self.outside_pixels,
            "outside_policy": "clamp_to_nearest_edge_pixel_and_count",
            "crop": "none; output size equals the camera size",
            "semantic_interpolation": "nearest",
        }


def intrinsics_from_camera(model: str, params) -> dict:
    """COLMAP params -> fx, fy, cx, cy, k1. Refuses any other model."""
    params = tuple(float(p) for p in params)
    if model == "SIMPLE_RADIAL":
        if len(params) != 4:
            raise DistortionError(f"SIMPLE_RADIAL needs 4 params (f, cx, cy, k1), got {len(params)}")
        f, cx, cy, k1 = params
        return {"fx": f, "fy": f, "cx": cx, "cy": cy, "k1": k1}
    if model == "PINHOLE":
        if len(params) != 4:
            raise DistortionError(f"PINHOLE needs 4 params (fx, fy, cx, cy), got {len(params)}")
        fx, fy, cx, cy = params
        return {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "k1": 0.0}
    raise DistortionError(f"unsupported camera model {model!r}; supported: {SUPPORTED_MODELS}")


def forward_distort_normalized(x_u: np.ndarray, y_u: np.ndarray, k1: float) -> tuple:
    factor = 1.0 + k1 * (x_u * x_u + y_u * y_u)
    return x_u * factor, y_u * factor


def invert_simple_radial(x_d: np.ndarray, y_d: np.ndarray, k1: float,
                         max_iterations: int = 100, tolerance: float = 1e-14) -> tuple:
    """Fixed-point inversion (the same iteration `geometry.projection.unproject` uses), run to
    convergence instead of a fixed 10 steps. Returns (x_u, y_u, iterations)."""
    x_u, y_u = np.array(x_d, dtype=np.float64), np.array(y_d, dtype=np.float64)
    if k1 == 0.0:
        return x_u, y_u, 0
    for iteration in range(1, max_iterations + 1):
        factor = 1.0 + k1 * (x_u * x_u + y_u * y_u)
        if np.any(factor <= 0):
            raise DistortionError("SIMPLE_RADIAL inversion left the monotonic domain (1 + k1 r^2 <= 0)")
        x_next, y_next = x_d / factor, y_d / factor
        change = max(float(np.abs(x_next - x_u).max()), float(np.abs(y_next - y_u).max()))
        x_u, y_u = x_next, y_next
        if change < tolerance:
            return x_u, y_u, iteration
    raise DistortionError(f"SIMPLE_RADIAL inversion did not converge in {max_iterations} iterations")


def build_redistortion_grid(model: str, params, width: int, height: int) -> RedistortionGrid:
    intr = intrinsics_from_camera(model, params)
    fx, fy, cx, cy, k1 = intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["k1"]
    v_d, u_d = np.meshgrid(np.arange(height, dtype=np.float64), np.arange(width, dtype=np.float64), indexing="ij")
    if k1 == 0.0:
        return RedistortionGrid(sample_x=u_d, sample_y=v_d, inside=np.ones((height, width), dtype=bool),
                                identity=True, iterations=0, max_inverse_residual_px=0.0)
    x_d, y_d = (u_d - cx) / fx, (v_d - cy) / fy
    x_u, y_u, iterations = invert_simple_radial(x_d, y_d, k1)
    sample_x, sample_y = fx * x_u + cx, fy * y_u + cy
    x_back, y_back = forward_distort_normalized(x_u, y_u, k1)
    residual = float(np.hypot(fx * x_back + cx - u_d, fy * y_back + cy - v_d).max())
    inside = (sample_x >= 0) & (sample_x <= width - 1) & (sample_y >= 0) & (sample_y <= height - 1)
    return RedistortionGrid(sample_x=sample_x, sample_y=sample_y, inside=inside, identity=False,
                            iterations=iterations, max_inverse_residual_px=residual)


def redistort_rgb(rgb_hw3: np.ndarray, grid: RedistortionGrid,
                  interpolation: str = DEFAULT_RGB_INTERPOLATION) -> np.ndarray:
    """Float RGB [H, W, 3] in pinhole space -> float RGB [H, W, 3] in distorted space.
    NOT clipped: a cubic result may leave [0, 1]; callers clip (and may first call
    `overshoot_stats`). Bilinear output of an in-range input stays in range."""
    if interpolation not in RGB_INTERPOLATIONS:
        raise DistortionError(f"RGB interpolation must be one of {sorted(RGB_INTERPOLATIONS)}, got {interpolation!r}")
    if rgb_hw3.ndim != 3 or rgb_hw3.shape[:2] != grid.sample_x.shape:
        raise DistortionError(f"RGB shape {rgb_hw3.shape} does not match the grid {grid.sample_x.shape}")
    if grid.identity:
        return rgb_hw3.copy()
    order = RGB_INTERPOLATIONS[interpolation]
    out = np.empty(rgb_hw3.shape, dtype=np.float32)
    for channel in range(rgb_hw3.shape[2]):
        out[..., channel] = map_coordinates(rgb_hw3[..., channel].astype(np.float32),
                                            [grid.sample_y, grid.sample_x], order=order, mode="nearest")
    return out


def overshoot_stats(rgb_hw3: np.ndarray) -> dict:
    """How much of an UNCLIPPED resampled image lies outside [0, 1] (ringing that clipping hides)."""
    below, above = rgb_hw3 < 0.0, rgb_hw3 > 1.0
    return {
        "clipped_value_fraction": float((below | above).mean()),
        "max_undershoot": float(max(0.0, -float(rgb_hw3.min()))),
        "max_overshoot": float(max(0.0, float(rgb_hw3.max()) - 1.0)),
    }


def redistort_labels(label_hw: np.ndarray, grid: RedistortionGrid) -> np.ndarray:
    """Class-ID map [H, W] in pinhole space -> [H, W] in distorted space (nearest neighbour).
    Rounds the sample position explicitly, so no class id is ever interpolated."""
    if label_hw.ndim != 2 or label_hw.shape != grid.sample_x.shape:
        raise DistortionError(f"label shape {label_hw.shape} does not match the grid {grid.sample_x.shape}")
    if grid.identity:
        return label_hw.copy()
    height, width = label_hw.shape
    rows = np.clip(np.floor(grid.sample_y + 0.5).astype(np.int64), 0, height - 1)
    cols = np.clip(np.floor(grid.sample_x + 0.5).astype(np.int64), 0, width - 1)
    return label_hw[rows, cols]
