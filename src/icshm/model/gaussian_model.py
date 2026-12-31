"""Physical Gaussian parameter container: tensors, activations, init, checkpointing.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 6.10 / Protocol Lock
section 3.2 (RGB-only for PR3 -- M0's `semantic_logits` field is a later PR).
Initialization is ported from the official gsplat v1.5.3 example
(`examples/simple_trainer.py::create_splats_with_optimizers`, Apache-2.0
nerfstudio-project/gsplat) -- only the minimum logic needed for an RGB-only
Reference Baseline (no appearance/feature-MLP branch, no camera optimization,
no multi-rank distribution).

PREFLIGHT FINDING (see docs/PR3_REFERENCE_BASELINE_REPORT.md "Deviations"):
the ACTUAL pinned `gsplat==1.5.3` example initializes quaternions via
`torch.rand((N, 4))` (uniform random, unnormalized -- gsplat's rasterizer
normalizes internally), NOT identity as stated in
docs/STAGE1_IMPLEMENTATION_SPEC.md section 3.4 ("quaternions start as
identity"). Per docs/STAGE1_REVISION3_ADDENDUM.md ("evidence takes
precedence over the specification"), this Reference Baseline defaults to the
real pinned example's behavior (`quaternion_init="random_uniform"`) so it is
genuinely the closest-feasible official reproduction; `"identity"` remains
available and is what the Project RGB Baseline should use if the spec text
is confirmed intentional rather than a paraphrase drift.
"""

from dataclasses import dataclass
from typing import Optional

import torch
from scipy.spatial import cKDTree

SH0_NORMALIZATION = 0.28209479177387814  # 1 / (2*sqrt(pi)), examples/utils.py:rgb_to_sh


class GaussianModelError(ValueError):
    pass


def rgb_to_sh_dc(rgb: torch.Tensor) -> torch.Tensor:
    """[N,3] RGB in [0,1] -> [N,3] SH degree-0 coefficients."""
    return (rgb - 0.5) / SH0_NORMALIZATION


def _nearest_neighbor_rms_distance(points: torch.Tensor, k: int = 4) -> torch.Tensor:
    """RMS distance to the (k-1) nearest OTHER points.

    Matches `examples/utils.py::knn` (sklearn `NearestNeighbors`) via
    `scipy.spatial.cKDTree` instead, to avoid adding scikit-learn as a new
    dependency; both are exact Euclidean nearest-neighbor searches, so the
    result is numerically equivalent up to floating-point tie-breaking.
    """
    points_np = points.detach().cpu().numpy()
    tree = cKDTree(points_np)
    distances, _ = tree.query(points_np, k=k)
    neighbor_distances = torch.from_numpy(distances[:, 1:]).to(points)  # drop self (distance 0)
    return torch.sqrt((neighbor_distances**2).mean(dim=-1))


@dataclass
class GaussianModel:
    means: torch.nn.Parameter  # [N, 3]
    log_scales: torch.nn.Parameter  # [N, 3]
    quats: torch.nn.Parameter  # [N, 4], wxyz, normalized inside gsplat's rasterizer
    opacity_logits: torch.nn.Parameter  # [N]
    sh_dc: torch.nn.Parameter  # [N, 1, 3]
    sh_rest: torch.nn.Parameter  # [N, K-1, 3]

    @property
    def num_gaussians(self) -> int:
        return self.means.shape[0]

    def activated_scales(self) -> torch.Tensor:
        return torch.exp(self.log_scales)

    def activated_opacities(self) -> torch.Tensor:
        return torch.sigmoid(self.opacity_logits)

    def colors(self) -> torch.Tensor:
        return torch.cat([self.sh_dc, self.sh_rest], dim=1)  # [N, K, 3]

    def parameters_for_strategy(self) -> dict:
        """Keys match the official example's convention exactly (`create_splats_with_optimizers`)."""
        return {
            "means": self.means,
            "scales": self.log_scales,
            "quats": self.quats,
            "opacities": self.opacity_logits,
            "sh0": self.sh_dc,
            "shN": self.sh_rest,
        }

    def adopt_strategy_parameters(self, params: dict) -> None:
        """Adopt Parameter objects replaced in-place by a gsplat strategy.

        gsplat topology operations assign new values into the caller-owned
        parameter mapping. GaussianModel is not an nn.Module/ParameterDict, so
        the trainer must explicitly rebind its named fields to those values.
        """
        field_by_key = {
            "means": "means",
            "scales": "log_scales",
            "quats": "quats",
            "opacities": "opacity_logits",
            "sh0": "sh_dc",
            "shN": "sh_rest",
        }
        if set(params) != set(field_by_key):
            missing = sorted(set(field_by_key) - set(params))
            unknown = sorted(set(params) - set(field_by_key))
            raise GaussianModelError(
                f"strategy parameter keys disagree with model (missing={missing}, unknown={unknown})"
            )
        counts = {key: int(value.shape[0]) for key, value in params.items()}
        if len(set(counts.values())) != 1:
            raise GaussianModelError(f"strategy parameters have inconsistent Gaussian counts: {counts}")
        for key, field in field_by_key.items():
            value = params[key]
            if not isinstance(value, torch.nn.Parameter):
                raise GaussianModelError(f"strategy parameter {key!r} is not torch.nn.Parameter")
            setattr(self, field, value)

    @staticmethod
    def from_sparse_cloud(
        points: torch.Tensor,  # [N, 3] world coordinates, already scene-normalized
        colors_rgb01: torch.Tensor,  # [N, 3] in [0, 1], real median-sampled colors (not placeholder)
        sh_degree: int,
        init_opacity: float = 0.1,
        init_scale: float = 1.0,
        seed: Optional[int] = None,
        quaternion_init: str = "random_uniform",
        device: str = "cpu",
    ) -> "GaussianModel":
        if points.shape[0] == 0:
            raise GaussianModelError("cannot build a GaussianModel from zero points")
        if points.shape[0] != colors_rgb01.shape[0]:
            raise GaussianModelError("points and colors_rgb01 must have the same length")

        points = points.float()
        colors_rgb01 = colors_rgb01.float()
        n = points.shape[0]

        dist_avg = _nearest_neighbor_rms_distance(points, k=4)
        log_scales = torch.log(dist_avg * init_scale).unsqueeze(-1).repeat(1, 3)

        if quaternion_init == "random_uniform":
            generator = torch.Generator(device="cpu")
            if seed is not None:
                generator.manual_seed(seed)
            quats = torch.rand((n, 4), generator=generator)
        elif quaternion_init == "identity":
            quats = torch.zeros((n, 4))
            quats[:, 0] = 1.0
        else:
            raise GaussianModelError(f"unknown quaternion_init {quaternion_init!r}; expected 'random_uniform' or 'identity'")

        opacity_logits = torch.logit(torch.full((n,), init_opacity))

        num_coeffs = (sh_degree + 1) ** 2
        sh_dc = torch.zeros((n, 1, 3))
        sh_dc[:, 0, :] = rgb_to_sh_dc(colors_rgb01)
        sh_rest = torch.zeros((n, num_coeffs - 1, 3))

        return GaussianModel(
            means=torch.nn.Parameter(points.clone().to(device)),
            log_scales=torch.nn.Parameter(log_scales.to(device)),
            quats=torch.nn.Parameter(quats.to(device)),
            opacity_logits=torch.nn.Parameter(opacity_logits.to(device)),
            sh_dc=torch.nn.Parameter(sh_dc.to(device)),
            sh_rest=torch.nn.Parameter(sh_rest.to(device)),
        )

    @staticmethod
    def from_state_dict(state: dict) -> "GaussianModel":
        """Rebuild a model directly from a checkpoint's raw tensors (submission
        export / evaluation from a real checkpoint -- no placeholder cloud needed)."""
        field_by_key = {
            "means": "means", "scales": "log_scales", "quats": "quats",
            "opacities": "opacity_logits", "sh0": "sh_dc", "shN": "sh_rest",
        }
        missing = sorted(set(field_by_key) - set(state))
        if missing:
            raise GaussianModelError(f"checkpoint state missing key(s) {missing}")
        kwargs = {field: torch.nn.Parameter(state[key].clone()) for key, field in field_by_key.items()}
        return GaussianModel(**kwargs)

    def state_dict(self) -> dict:
        return {name: p.detach().clone() for name, p in self.parameters_for_strategy().items()}

    def load_state_dict(self, state: dict) -> None:
        field_by_key = {
            "means": "means",
            "scales": "log_scales",
            "quats": "quats",
            "opacities": "opacity_logits",
            "sh0": "sh_dc",
            "shN": "sh_rest",
        }
        unknown = sorted(set(state) - set(field_by_key))
        if unknown:
            raise GaussianModelError(f"unknown checkpoint key(s) {unknown}")
        for key, tensor in state.items():
            field = field_by_key[key]
            current = getattr(self, field)
            if current.shape != tensor.shape:
                # Gaussian count changed via densification/pruning since save time;
                # the strategy replaces optimizer/param tensors in place at runtime,
                # so on load we must rebuild the Parameter rather than copy into it.
                setattr(self, field, torch.nn.Parameter(tensor.clone()))
            else:
                current.data.copy_(tensor)
