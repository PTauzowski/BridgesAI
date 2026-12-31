"""Semantic-NeRF on the nerfacto backbone.

Semantic-NeRF (Zhi et al., ICCV 2021) adds a semantic-logit head to the radiance field and renders
the logits with the same volume-rendering weights as colour; a cross-entropy loss on the rendered
logits trains it. The original uses a vanilla NeRF MLP. Here the field is nerfacto's (hash grid,
proposal sampling), so the colour branch is exactly the nerfacto baseline and the comparison
isolates the effect of adding semantics. Semantic gradients flow into the shared geometry trunk
and the weights, as in Semantic-NeRF (Nerfstudio's semantic-nerfw stops them by default).
Unlabeled frames carry IGNORE_INDEX and contribute RGB loss only.
"""

import functools
from dataclasses import dataclass, field
from typing import Type

import torch
import torch.nn.functional as F

import nerfstudio.models.nerfacto as nerfacto_module
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.model_components.renderers import SemanticRenderer
from nerfstudio.models.nerfacto import NerfactoModel, NerfactoModelConfig

from .data import IGNORE_INDEX


@dataclass
class SemanticNerfactoModelConfig(NerfactoModelConfig):
    _target: Type = field(default_factory=lambda: SemanticNerfactoModel)
    num_semantic_classes: int = 5
    semantic_loss_weight: float = 0.04
    """Semantic-NeRF's released configs weight the semantic CE loss by 4e-2."""
    pass_semantic_gradients: bool = True


class SemanticNerfactoModel(NerfactoModel):
    config: SemanticNerfactoModelConfig

    def populate_modules(self):
        original = nerfacto_module.NerfactoField
        nerfacto_module.NerfactoField = functools.partial(
            original, use_semantics=True, num_semantic_classes=self.config.num_semantic_classes,
            pass_semantic_gradients=self.config.pass_semantic_gradients)
        try:
            super().populate_modules()
        finally:
            nerfacto_module.NerfactoField = original
        self.renderer_semantics = SemanticRenderer()
        # nerfacto calls self.field.forward(...) directly (no module hooks), so wrap it to keep the
        # final-pass samples and field outputs for the semantic rendering.
        self._captured = {}
        field_forward = self.field.forward

        def capturing_forward(ray_samples, *args, **kwargs):
            outputs = field_forward(ray_samples, *args, **kwargs)
            self._captured["ray_samples"], self._captured["field_outputs"] = ray_samples, outputs
            return outputs

        self.field.forward = capturing_forward

    def get_outputs(self, ray_bundle):
        outputs = super().get_outputs(ray_bundle)
        ray_samples = self._captured.pop("ray_samples")
        field_outputs = self._captured.pop("field_outputs")
        weights = ray_samples.get_weights(field_outputs[FieldHeadNames.DENSITY])
        if not self.config.pass_semantic_gradients:
            weights = weights.detach()
        outputs["semantics"] = self.renderer_semantics(field_outputs[FieldHeadNames.SEMANTICS], weights=weights)
        return outputs

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        loss_dict = super().get_loss_dict(outputs, batch, metrics_dict)
        if self.training:
            loss_dict["semantics_loss"] = self.config.semantic_loss_weight * semantic_ce(
                outputs["semantics"], batch["semantics"][..., 0].long().to(self.device))
        return loss_dict


def semantic_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over labeled rays; exactly zero (not NaN) for a batch with no labeled ray."""
    valid = target != IGNORE_INDEX
    if not bool(valid.any()):
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid].float(), target[valid])
