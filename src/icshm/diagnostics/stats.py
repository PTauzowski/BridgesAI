"""Paired-bootstrap and rank-association helpers for Experiment 0.

Every SH condition renders the exact same camera from the exact same
checkpoint, so all SH comparisons are PAIRED and are resampled over views, not
over pixels or Gaussians. The resulting intervals describe how the measured
per-view effect would vary across a different draw of validation views from the
same frozen split. They are DIAGNOSTIC intervals: they say nothing about
training-run-to-training-run variability, which would need repeated training.
"""

import numpy as np

BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_CONFIDENCE = 0.95
BOOTSTRAP_SEED = 20260902
# A bootstrap interval over near-constant inputs collapses onto floating-point
# dust: both bounds land at ~1e-17 and a naive `ci_low > 0` sign test calls that
# a significant effect. `excludes_zero` therefore requires the interval to clear
# zero by one part per billion of the data's own magnitude -- far below any
# physically meaningful contrast, far above float64 round-off (~1e-16 relative).
ZERO_EXCLUSION_RELATIVE_TOLERANCE = 1e-9


def _excludes_zero(ci_low: float, ci_high: float, scale: float) -> bool:
    tolerance = ZERO_EXCLUSION_RELATIVE_TOLERANCE * max(abs(float(scale)), 1e-300)
    return bool(ci_low > tolerance or ci_high < -tolerance)


def _percentile_interval(samples: np.ndarray, confidence: float) -> tuple:
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(samples, alpha)), float(np.quantile(samples, 1.0 - alpha))


def paired_bootstrap_mean(
    deltas, samples: int = BOOTSTRAP_SAMPLES, confidence: float = BOOTSTRAP_CONFIDENCE,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Bootstrap the mean of paired per-view differences, resampling views.

    `excludes_zero` is a SIGN test on the interval, not a materiality test: a
    tiny effect measured with tiny variance legitimately excludes zero. Callers
    must pair it with their own effect-size threshold, which is what
    `icshm.diagnostics.branch_rule` does.
    """
    values = np.asarray([float(d) for d in deltas], dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None, "excludes_zero": False}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(samples, values.size))
    means = values[draws].mean(axis=1)
    low, high = _percentile_interval(means, confidence)
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "ci_low": low,
        "ci_high": high,
        "confidence": confidence,
        "bootstrap_samples": samples,
        "excludes_zero": _excludes_zero(low, high, np.abs(values).max()),
    }


def bootstrap_difference_in_means(
    group_a, group_b, samples: int = BOOTSTRAP_SAMPLES, confidence: float = BOOTSTRAP_CONFIDENCE,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Bootstrap `mean(group_a) - mean(group_b)` for two independent view groups.

    Used for difference-in-differences (does SH truncation help weak-support
    views more than well-supported ones?) and for tail-versus-non-tail contrasts.
    """
    a = np.asarray([float(x) for x in group_a], dtype=np.float64)
    b = np.asarray([float(x) for x in group_b], dtype=np.float64)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return {"n_a": int(a.size), "n_b": int(b.size), "difference": None,
                "ci_low": None, "ci_high": None, "excludes_zero": False}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, a.size, size=(samples, a.size))
    means_a = a[draws].mean(axis=1)
    draws = rng.integers(0, b.size, size=(samples, b.size))
    means_b = b[draws].mean(axis=1)
    low, high = _percentile_interval(means_a - means_b, confidence)
    scale = max(float(np.abs(a).max()), float(np.abs(b).max()))
    return {
        "n_a": int(a.size), "n_b": int(b.size),
        "mean_a": float(a.mean()), "mean_b": float(b.mean()),
        "difference": float(a.mean() - b.mean()),
        "ci_low": low, "ci_high": high, "confidence": confidence,
        "bootstrap_samples": samples,
        "excludes_zero": _excludes_zero(low, high, scale),
    }


def spearman(x, y) -> dict:
    """Spearman rank correlation with its two-sided p-value.

    Association only. Nothing here licenses a causal reading -- see the
    Experiment 0 report's evidence-discipline section.
    """
    from scipy import stats as scipy_stats

    a = np.asarray([float(v) for v in x], dtype=np.float64)
    b = np.asarray([float(v) for v in y], dtype=np.float64)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if a.size < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return {"n": int(a.size), "rho": None, "p_value": None}
    result = scipy_stats.spearmanr(a, b)
    return {"n": int(a.size), "rho": float(result.statistic), "p_value": float(result.pvalue)}


def describe(values) -> dict:
    """Descriptive distribution summary; NaN-safe, returns None-filled dict when empty."""
    array = np.asarray([float(v) for v in values], dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"count": 0}
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std_population": float(array.std(ddof=0)),
        "min": float(array.min()),
        "q01": float(np.quantile(array, 0.01)),
        "q05": float(np.quantile(array, 0.05)),
        "q10": float(np.quantile(array, 0.10)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q75": float(np.quantile(array, 0.75)),
        "q90": float(np.quantile(array, 0.90)),
        "q95": float(np.quantile(array, 0.95)),
        "q99": float(np.quantile(array, 0.99)),
        "max": float(array.max()),
    }
