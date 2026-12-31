"""Dataparser and dataset for the BridgesAI baseline export (icshm.baselines.export).

The dataparser is Nerfstudio's own, with the export's frame kept exactly: no re-orientation, no
re-centring, no auto-scaling, no downscaling. It also passes the per-frame class-id PNG paths
(`semantic_path` in transforms.json; None for the 100 unlabeled frames) to the dataset, which
returns them as `semantics` with IGNORE_INDEX on unlabeled frames. Undistortion validity masks come
in through Nerfstudio's standard `mask_path`, so rays are only sampled from valid pixels.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Type

import numpy as np
import torch
from PIL import Image

from nerfstudio.data.datasets.base_dataset import InputDataset
from nerfstudio.data.dataparsers.nerfstudio_dataparser import Nerfstudio, NerfstudioDataParserConfig

IGNORE_INDEX = 255
SEMANTICS_KEY = "icshm_semantic_filenames"


@dataclass
class ICSHMDataParserConfig(NerfstudioDataParserConfig):
    """Nerfstudio dataparser that keeps the export's normalized frame unchanged."""

    _target: Type = field(default_factory=lambda: ICSHMDataParser)
    orientation_method: Literal["pca", "up", "vertical", "none"] = "none"
    center_method: Literal["poses", "focus", "none"] = "none"
    auto_scale_poses: bool = False
    scale_factor: float = 1.0
    downscale_factor: Optional[int] = 1
    load_3D_points: bool = False  # nerfacto has no point initialisation


class ICSHMDataParser(Nerfstudio):
    config: ICSHMDataParserConfig

    def _generate_dataparser_outputs(self, split="train"):
        outputs = super()._generate_dataparser_outputs(split)
        data_dir = self.config.data if self.config.data.is_dir() else self.config.data.parent
        meta = json.loads((data_dir / "transforms.json").read_text())
        by_name = {Path(f["file_path"]).name: f.get("semantic_path") for f in meta["frames"]}
        semantics = []
        for path in outputs.image_filenames:
            rel = by_name.get(Path(path).name)
            semantics.append(None if rel is None else data_dir / rel)
        outputs.metadata[SEMANTICS_KEY] = semantics
        return outputs


def load_semantics(path: Optional[Path], height: int, width: int) -> torch.Tensor:
    """[H, W, 1] int64 class ids; IGNORE_INDEX everywhere for an unlabeled frame."""
    if path is None:
        return torch.full((height, width, 1), IGNORE_INDEX, dtype=torch.int64)
    labels = np.asarray(Image.open(path), dtype=np.int64)
    if labels.ndim != 2 or labels.shape != (height, width):
        raise ValueError(f"{path}: semantic map {labels.shape} does not match image {(height, width)}")
    return torch.from_numpy(labels)[..., None]


class ICSHMSemanticDataset(InputDataset):
    """InputDataset that adds `semantics` ([H, W, 1] int64, IGNORE_INDEX where unlabeled)."""

    exclude_batch_keys_from_device = InputDataset.exclude_batch_keys_from_device + ["semantics"]

    def __init__(self, dataparser_outputs, scale_factor: float = 1.0):
        super().__init__(dataparser_outputs, scale_factor)
        if scale_factor != 1.0:
            raise ValueError("semantic labels are only supported at full resolution (scale_factor 1)")
        self.semantic_filenames = self.metadata[SEMANTICS_KEY]

    def get_metadata(self, data):
        height, width = data["image"].shape[:2]
        return {"semantics": load_semantics(self.semantic_filenames[data["image_idx"]], height, width)}
