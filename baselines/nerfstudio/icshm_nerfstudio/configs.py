"""Method specs registered through the `nerfstudio.method_configs` entry point.

Both methods start from Nerfstudio 1.1.5's own `nerfacto` TrainerConfig (authors' defaults:
30k iterations, 4096 rays, proposal sampling, hash grid, mixed precision) with four changes that
the shared protocol requires, and nothing else:

  1. dataparser = ICSHMDataParserConfig: the export's frame is kept (no orientation, centring,
     auto-scale or downscale), so renders of eval_cameras.json land in the evaluator's space.
  2. camera_optimizer mode "off": the poses are the released COLMAP poses for every method, and the
     held-out cameras cannot be pose-optimized, so per-image pose refinement would misalign them.
  3. steps_per_eval_all_images = 10**9: Nerfstudio's periodic "eval all" pass only re-renders
     training frames (the export's val list reuses them), which costs GPU time and measures nothing.
     Scoring happens only through the frozen evaluator.
  4. vis = "tensorboard": training without a display.
"""

from nerfstudio.cameras.camera_optimizers import CameraOptimizerConfig
from nerfstudio.configs.base_config import ViewerConfig
from nerfstudio.data.datamanagers.parallel_datamanager import ParallelDataManager, ParallelDataManagerConfig
from nerfstudio.engine.optimizers import AdamOptimizerConfig
from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.models.nerfacto import NerfactoModelConfig
from nerfstudio.pipelines.base_pipeline import VanillaPipelineConfig
from nerfstudio.plugins.types import MethodSpecification

from .data import ICSHMDataParserConfig, ICSHMSemanticDataset
from .model import SemanticNerfactoModelConfig


def _base(method_name: str, model_cls=NerfactoModelConfig, datamanager_target=None) -> TrainerConfig:
    """Nerfstudio 1.1.5 method_configs["nerfacto"], verbatim except for the four protocol changes.

    (Importing method_configs from a plugin is circular: the registry imports plugins while
    method_configs is being built, so the nerfacto entry is restated here.)"""
    datamanager = ParallelDataManagerConfig(
        dataparser=ICSHMDataParserConfig(),  # change 1
        train_num_rays_per_batch=4096,
        eval_num_rays_per_batch=4096,
    )
    if datamanager_target is not None:
        datamanager._target = datamanager_target
    return TrainerConfig(
        method_name=method_name,
        steps_per_eval_batch=500,
        steps_per_save=2000,
        steps_per_eval_all_images=10**9,  # change 3
        max_num_iterations=30000,
        mixed_precision=True,
        pipeline=VanillaPipelineConfig(
            datamanager=datamanager,
            model=model_cls(
                eval_num_rays_per_chunk=1 << 15,
                average_init_density=0.01,
                camera_optimizer=CameraOptimizerConfig(mode="off"),  # change 2 (nerfacto default: SO3xR3)
            ),
        ),
        optimizers={
            "proposal_networks": {
                "optimizer": AdamOptimizerConfig(lr=1e-2, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(lr_final=0.0001, max_steps=200000),
            },
            "fields": {
                "optimizer": AdamOptimizerConfig(lr=1e-2, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(lr_final=0.0001, max_steps=200000),
            },
            "camera_opt": {
                "optimizer": AdamOptimizerConfig(lr=1e-3, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(lr_final=1e-4, max_steps=5000),
            },
        },
        viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
        vis="tensorboard",  # change 4
    )


def nerfacto_config() -> TrainerConfig:
    return _base("icshm-nerfacto")


def semantic_nerf_config() -> TrainerConfig:
    return _base("icshm-semantic-nerf", SemanticNerfactoModelConfig, ParallelDataManager[ICSHMSemanticDataset])


icshm_nerfacto = MethodSpecification(
    config=nerfacto_config(), description="nerfacto on the BridgesAI baseline export (frame kept, no pose opt)")
icshm_semantic_nerf = MethodSpecification(
    config=semantic_nerf_config(), description="Semantic-NeRF head on nerfacto, BridgesAI baseline export")
