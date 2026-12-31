"""Semantic aggregation, trivial controls and the PR5-A imbalance evidence rule.

Pure functions over integer confusion matrices, so every aggregate in the report
can be recomputed from the retained raw per-view counts (Protocol Lock section 11).
The IoU/precision/recall/mIoU arithmetic itself is NOT re-implemented here: it is
`icshm.evaluation.metrics.semantic_metrics`, the module the frozen evaluator
already uses, digest `ef85ea94...`, unchanged by PR5-A.

Protocol Lock section 7.1: the confusion matrix MUST be aggregated before IoU is
computed; averaged per-view IoU is not the primary estimator. Every function here
takes a confusion matrix for exactly that reason.
"""

from dataclasses import dataclass
from typing import Optional

import torch

from icshm.evaluation.metrics import semantic_metrics, update_confusion

STRUCTURAL_IDS = (1, 2, 3, 4)
CLASS_NAMES = {0: "background", 1: "deck", 2: "stay_cable", 3: "tower", 4: "foundation"}


def empty_confusion(num_classes: int = 5, device=None) -> torch.Tensor:
    return torch.zeros(num_classes, num_classes, dtype=torch.int64, device=device)


def view_confusion(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                   num_classes: int = 5) -> torch.Tensor:
    """The raw [K,K] integer contribution of ONE view. Rows are ground truth,
    columns are predictions (Protocol Lock section 10).

    Allocated on the prediction's own device so a CUDA render does not have to make
    a host round trip per pixel; callers move the small [K,K] result to CPU.
    """
    return update_confusion(empty_confusion(num_classes, device=pred.device), pred, target, valid)


def class_frequencies(conf: torch.Tensor) -> dict:
    """Ground-truth and predicted pixel frequency per class, over valid labeled pixels.

    Reported for EVERY class including ones the model never predicts -- work package
    section 17: "Do not hide a class because prediction frequency is zero."
    """
    conf = conf.to(torch.float64)
    total = float(conf.sum())
    gt = conf.sum(dim=1)
    pred = conf.sum(dim=0)
    return {
        "total_valid_pixels": int(conf.sum().item()),
        "ground_truth_frequency": {
            str(c): (float(gt[c] / total) if total > 0 else None) for c in range(conf.shape[0])
        },
        "predicted_frequency": {
            str(c): (float(pred[c] / total) if total > 0 else None) for c in range(conf.shape[0])
        },
        "ground_truth_pixels": {str(c): int(gt[c].item()) for c in range(conf.shape[0])},
        "predicted_pixels": {str(c): int(pred[c].item()) for c in range(conf.shape[0])},
    }


def summarize_confusion(conf: torch.Tensor, structural_ids: tuple = STRUCTURAL_IDS) -> dict:
    """Everything the frozen metric set derives from one aggregate confusion matrix."""
    result = semantic_metrics(conf, structural_ids=structural_ids)
    return {
        "structural_miou": result.structural_miou,
        "five_class_miou": result.five_class_miou,
        "per_class_iou": result.per_class_iou,
        "per_class_precision": result.per_class_precision,
        "per_class_recall": result.per_class_recall,
        "confusion_matrix": [[int(v) for v in row] for row in conf.tolist()],
        "confusion_matrix_row_normalized": _row_normalized(conf),
        **class_frequencies(conf),
    }


def _row_normalized(conf: torch.Tensor) -> list:
    conf = conf.to(torch.float64)
    rows = conf.sum(dim=1, keepdim=True)
    normalized = torch.where(rows > 0, conf / rows.clamp(min=1), torch.full_like(conf, float("nan")))
    return [[None if v != v else float(v) for v in row] for row in normalized.tolist()]


# ---------------------------------------------------------------------------
# Trivial semantic controls (RMD "Baselines" item 2; evaluation-only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrivialPredictor:
    name: str
    constant_class: int
    derivation: str


def trivial_predictors_from_training_frequencies(train_class_pixels: dict) -> tuple:
    """Both predictors are fixed by TRAINING-MASK class counts alone -- no validation
    label, no result, participates in no tuning. Derived before any model is evaluated.

    TRIVIAL_MAJORITY is the RMD's majority-class baseline (glossary: "assigns the most
    frequent training class to every evaluated pixel"). Because background dominates
    and is excluded from structural mIoU, its structural score is 0 by construction --
    the RMD says so and calls it "only a pipeline sanity check".

    TRIVIAL_STRUCTURAL_MAJORITY is the same construction restricted to the classes the
    PRIMARY metric actually scores. It exists because a floor of 0 cannot discriminate,
    and it is fixed by the same frozen training counts, so it cannot be chosen to
    flatter a result.
    """
    counts = {int(k): int(v) for k, v in train_class_pixels.items()}
    overall = max(counts, key=lambda c: (counts[c], -c))
    structural = max(
        (c for c in counts if c in STRUCTURAL_IDS), key=lambda c: (counts[c], -c)
    )
    return (
        TrivialPredictor(
            name="TRIVIAL_MAJORITY",
            constant_class=overall,
            derivation="argmax over training-mask pixel counts, classes 0-4",
        ),
        TrivialPredictor(
            name="TRIVIAL_STRUCTURAL_MAJORITY",
            constant_class=structural,
            derivation="argmax over training-mask pixel counts, structural classes 1-4",
        ),
    )


def constant_prediction_confusion(target: torch.Tensor, valid: torch.Tensor,
                                  constant_class: int, num_classes: int = 5) -> torch.Tensor:
    pred = torch.full_like(target, int(constant_class))
    return view_confusion(pred, target, valid, num_classes=num_classes)


# ---------------------------------------------------------------------------
# PR5-A imbalance evidence rule -- PREREGISTERED, evaluated mechanically
# ---------------------------------------------------------------------------


def _spearman_frequency_vs_iou(summary: dict) -> Optional[float]:
    """Rank correlation between training-mask class frequency and observed IoU over the
    four structural classes. Uses the repository's own estimator, not a new one."""
    from icshm.diagnostics.stats import spearman

    frequencies, ious = [], []
    for class_id in STRUCTURAL_IDS:
        iou = summary["per_class_iou"].get(str(class_id))
        frequency = summary["train_frequency"].get(str(class_id))
        if iou is None or frequency is None:
            return None
        frequencies.append(frequency)
        ious.append(iou)
    result = spearman(frequencies, ious)
    return result.get("rho")


def imbalance_triggers(per_regime: dict, thresholds: dict) -> dict:
    """The three preregistered triggers of docs/PROJECT_SEMANTIC_PR5A_PREREGISTRATION.md
    section 9. Every threshold is an argument, read from the sealed preregistration --
    none is written into this code, so none can be moved after seeing a number."""
    fired = {}

    collapse = []
    for regime, summary in per_regime.items():
        ious = {c: summary["per_class_iou"].get(str(c)) for c in STRUCTURAL_IDS}
        defined = {c: v for c, v in ious.items() if v is not None}
        if not defined:
            continue
        working = [c for c, v in defined.items() if v >= thresholds["working_class_iou"]]
        for class_id, value in defined.items():
            if value < thresholds["collapsed_class_iou"] and working and working != [class_id]:
                collapse.append({"regime": regime, "class_id": class_id,
                                 "class": CLASS_NAMES[class_id], "iou": value,
                                 "working_classes": sorted(working)})
    fired["T1_rare_class_collapse"] = {"fired": bool(collapse), "evidence": collapse}

    # T2, as corrected by AMENDMENT A1 (docs/PROJECT_SEMANTIC_T2_AMENDMENT.md).
    #
    # The sealed PR5-A wording made T2 a conjunction of a mass under-prediction and
    # a recall/precision asymmetry. Those are THE SAME QUANTITY: precision = TP/pred
    # and recall = TP/gt, so recall/precision = pred/gt; and the two frequencies share
    # the total-valid-pixel denominator, so predicted_frequency/gt_frequency = pred/gt
    # as well. With both thresholds sealed at the same value, `(A<r) AND (A<r)` == `(A<r)`.
    # The branch semantics are therefore UNCHANGED -- see the amendment's section 4,
    # and tests/test_project_semantic_t2_amendment.py, which proves the equivalence on
    # PR5-A's real numbers and on a synthetic sweep rather than on one case.
    #
    # `recall_precision_ratio` is retained in the sealed preregistration (deleting a
    # field from a hashed artifact would be an edit to sealed evidence) and is asserted
    # equal here: two thresholds for one quantity IS the defect, so a config that sets
    # them apart must fail loudly instead of silently reviving the broken reading.
    mass_ratio_limit = thresholds["predicted_frequency_ratio"]
    superseded_limit = thresholds.get("recall_precision_ratio", mass_ratio_limit)
    if superseded_limit != mass_ratio_limit:
        raise ValueError(
            "T2 thresholds disagree: predicted_frequency_ratio="
            f"{mass_ratio_limit!r} but recall_precision_ratio={superseded_limit!r}. "
            "Amendment A1 established that these gate the same quantity (pred/gt), so "
            "they cannot differ without making the rule ill-defined. Set them equal, or "
            "raise a new amendment that names the quantity the second threshold gates."
        )

    under = []
    for regime, summary in per_regime.items():
        for class_id in STRUCTURAL_IDS:
            gt = summary["ground_truth_frequency"].get(str(class_id))
            pred = summary["predicted_frequency"].get(str(class_id))
            recall = summary["per_class_recall"].get(str(class_id))
            precision = summary["per_class_precision"].get(str(class_id))
            if None in (gt, pred, recall, precision) or gt == 0:
                continue
            if pred < mass_ratio_limit * gt:
                under.append({"regime": regime, "class_id": class_id, "class": CLASS_NAMES[class_id],
                              "gt_frequency": gt, "predicted_frequency": pred,
                              "recall": recall, "precision": precision})
    fired["T2_systematic_under_prediction"] = {"fired": bool(under), "evidence": under}

    rhos, lowest_is_rarest = {}, {}
    for regime, summary in per_regime.items():
        rho = _spearman_frequency_vs_iou(summary)
        rhos[regime] = rho
        defined = {c: summary["per_class_iou"].get(str(c)) for c in STRUCTURAL_IDS}
        defined = {c: v for c, v in defined.items() if v is not None}
        rarest = min(
            (c for c in STRUCTURAL_IDS if summary["train_frequency"].get(str(c)) is not None),
            key=lambda c: summary["train_frequency"][str(c)], default=None,
        )
        lowest_is_rarest[regime] = bool(
            defined and rarest is not None and rarest in defined
            and defined[rarest] == min(defined.values())
        )
    ordered = (
        len(rhos) > 0
        and all(rho is not None and rho >= thresholds["frequency_iou_rho"] for rho in rhos.values())
        and all(lowest_is_rarest.values())
    )
    fired["T3_frequency_ordered_failure"] = {
        "fired": bool(ordered), "spearman_rho": rhos,
        "rarest_class_has_lowest_iou": lowest_is_rarest,
    }

    fired["any"] = any(entry["fired"] for key, entry in fired.items() if key.startswith("T"))
    return fired


def competence_floor(per_regime: dict, trivial: dict, thresholds: dict) -> dict:
    """The predeclared "competent semantic baseline" of RMD table `tab:operational-terms`,
    made numeric before the result: beats the structural trivial control in BOTH regimes,
    and at least `min_working_classes` structural classes reach `working_class_iou` in BOTH."""
    clauses, holds = {}, True
    for regime, summary in per_regime.items():
        model_miou = summary["structural_miou"]
        floor = trivial[regime]["TRIVIAL_STRUCTURAL_MAJORITY"]["structural_miou"]
        beats = model_miou is not None and floor is not None and model_miou > floor
        working = [
            c for c in STRUCTURAL_IDS
            if (summary["per_class_iou"].get(str(c)) or 0.0) >= thresholds["working_class_iou"]
        ]
        enough = len(working) >= thresholds["min_working_classes"]
        clauses[regime] = {
            "structural_miou": model_miou,
            "trivial_structural_majority_miou": floor,
            "beats_trivial_structural_majority": beats,
            "working_classes": working,
            "min_working_classes": thresholds["min_working_classes"],
            "enough_working_classes": enough,
        }
        holds = holds and beats and enough
    return {"holds": holds, "per_regime": clauses}
