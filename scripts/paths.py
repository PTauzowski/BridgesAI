"""One place for the folder layout that the runners write and the analysis scripts read.

Roots (environment variables, set by runners/config.sh):
  WORK    all large outputs                       RUNS    $WORK/runs: trained models, evaluations, baselines
  EXPORT  $WORK/export: baseline export           SPLIT   splits/stage1_primary.json (first split)

  $RUNS/ours/<model>_s<seed>/checkpoints/step_30000.pt             plain and RGB models
  $RUNS/ours/<model>_s<seed>/prefix|continue/checkpoints/...       joint models (shared prefix to step 10,000)
  $RUNS/ours/<model>_s<seed>/eval/rgb_near<N>/, sem_near<N>/       evaluation at one near plane
  $RUNS/ours/<system>_s<seed>/{distorted,undistorted}_near<N>/     packages of rendered views and their scores
  $RUNS/baselines/<method>/s<seed>/<bound or input>/               renders, package/, evaluation.json

Model names (the paper's terms):
  plain, rgb, joint                    the three models of the paper; "_reset": trained with the opacity reset
  joint_stop10k, joint_stop20k, joint_stop25k      label gradient stopped at that step
  joint_opacity_only, joint_no_opacity             after step 25,000 the label gradient reaches only the opacity /
                                                   everything except the opacity
  joint_frozen_rgb                                 class scores trained on the frozen RGB model
  joint_lambda0.03, joint_lambda0.3                other label weights
  joint_prefix10k                                  the joint model's shared prefix at step 10,000
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("WORK", Path.home() / "Data/BridgesAI_work"))
RUNS = Path(os.environ.get("RUNS", WORK / "runs"))
EXPORT = Path(os.environ.get("EXPORT", WORK / "export"))
SPLIT = os.environ.get("SPLIT", "splits/stage1_primary.json")
SEEDS = (17, 29, 43)

PAPER_MODELS = [f"{m}_s{s}" for m in ("plain", "rgb", "joint") for s in SEEDS]
RESET_MODELS = [f"{m}_reset_s{s}" for m in ("plain", "rgb", "joint") for s in SEEDS]


def split_name(model):
    """'joint_stop10k_s29' -> ('joint_stop10k', 29)"""
    base, seed = model.rsplit("_s", 1)
    return base, int(seed)


def run_dir(model):
    return RUNS / "ours" / model


def checkpoint(model):
    """Final checkpoint of a model, e.g. 'rgb_s29'; 'joint_prefix10k_s29' is the joint model's shared prefix."""
    base, seed = split_name(model)
    if base == "joint_prefix10k":
        return run_dir(f"joint_s{seed}") / "prefix/checkpoints/step_10000.pt"
    if base.startswith("joint") and base != "joint_frozen_rgb":
        return run_dir(model) / "continue/checkpoints/step_30000.pt"
    return run_dir(model) / "checkpoints/step_30000.pt"


def train_config(seed):
    return REPO / f"configs/train/project_rgb_pr4g_seed{seed}.yaml"


def arm_config(model):
    """The model ("arm") config whose hash the checkpoint records; None for models without labels."""
    base, seed = split_name(model)
    c = REPO / "configs/train"
    if base == "joint_prefix10k":
        return c / f"project_semantic_pr5a2_prefix_seed{seed}.yaml"
    if base.startswith("joint_stop10k"):
        return c / (f"project_semantic_pr5a2_c1_decoupled_seed{seed}.yaml" if seed == 29
                    else f"rev1_joint_c1_decoupled_seed{seed}.yaml")
    if base.startswith("joint"):
        return c / f"project_semantic_pr5a2_c0_coupled_seed{seed}.yaml"
    return None


def evaluation(model, kind, near):
    """Folder of one evaluation; kind 'rgb' (images) or 'sem' (labels)."""
    return run_dir(model) / "eval" / f"{kind}_near{near}"


def package(system, seed, space, near):
    """Exported views of 'joint' or 'two_model' (space 'distorted' = original images, or 'undistorted')."""
    return RUNS / "ours" / f"{system}_s{seed}" / f"{space}_near{near}" / "package"


def baseline(method, seed, variant=""):
    """Folder with evaluation.json and package/; variant = near bound (NeRFs) or input images (SegFormer)."""
    return RUNS / "baselines" / method / f"s{seed}" / variant
