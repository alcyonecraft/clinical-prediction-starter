"""Shared Soft-Academic styling and calibration helpers for Alcyone Clinical Prediction Kit."""

from __future__ import annotations

import matplotlib as mpl
import numpy as np

PALETTE = {
    "teal_fill": "#C4ECDA",
    "teal_stroke": "#2F868D",
    "slate_fill": "#DAE2F5",
    "slate_stroke": "#4B6EB0",
    "coral_fill": "#F5B7BE",
    "coral_stroke": "#C24B56",
    "violet_fill": "#E1DFEE",
    "violet_stroke": "#77609B",
    "amber_fill": "#FCE0C9",
    "amber_stroke": "#D47A38",
    "sage_fill": "#DDF0D8",
    "sage_stroke": "#548B50",
    "neutral_fill": "#D5D6DC",
    "neutral_stroke": "#6C6F78",
    "ink": "#1F2226",
    "text": "#3A3A3A",
}


def apply_alcyone_style(base_pt: float = 10.5) -> None:
    """Apply print-calibrated Soft-Academic Matplotlib rcParams."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "font.size": base_pt,
            "axes.labelsize": base_pt + 0.7,
            "axes.titlesize": base_pt + 1.2,
            "xtick.labelsize": max(9.5, base_pt - 0.5),
            "ytick.labelsize": max(9.5, base_pt - 0.5),
            "legend.fontsize": max(9.2, base_pt - 0.8),
            "axes.edgecolor": PALETTE["text"],
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "text.color": PALETTE["text"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["text"],
            "ytick.color": PALETTE["text"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )


def generate_synthetic_cohort(seed: int = 2026) -> dict[str, np.ndarray]:
    """Generate deterministic synthetic training (n=600) and external (n=300) cohorts."""
    rng = np.random.default_rng(seed)
    n_train, n_ext = 600, 300

    def _sim(n: int, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        age = rng.normal(61.0 + shift * 2.0, 9.5, n).clip(32, 86)
        biomarker = rng.normal(0.15 + shift * 0.1, 1.0, n)
        stage = rng.choice([1, 2, 3, 4], size=n, p=[0.28, 0.34, 0.24, 0.14])
        invasion = rng.binomial(1, 0.28, n)
        comorb = rng.integers(0, 4, n)
        lin = (
            -4.15
            + 0.042 * age
            + 0.95 * biomarker
            + 0.58 * (stage - 1)
            + 0.85 * invasion
            + 0.34 * comorb
        )
        p_true = 1.0 / (1.0 + np.exp(-lin))
        y = rng.binomial(1, p_true)
        # Full model prediction vs simpler baseline prediction
        p_full = 1.0 / (1.0 + np.exp(-(lin - 0.12 * shift)))
        p_base = 1.0 / (1.0 + np.exp(-(-3.1 + 0.038 * age + 0.48 * (stage - 1))))
        X = np.column_stack([age, biomarker, stage, invasion, comorb])
        return X, y, p_full, p_base

    X_tr, y_tr, p_tr_full, p_tr_base = _sim(n_train, shift=0.0)
    X_ex, y_ex, p_ex_full, p_ex_base = _sim(n_ext, shift=0.35)
    return {
        "X_train": X_tr,
        "y_train": y_tr,
        "p_train_full": p_tr_full,
        "p_train_base": p_tr_base,
        "X_ext": X_ex,
        "y_ext": y_ex,
        "p_ext_full": p_ex_full,
        "p_ext_base": p_ex_base,
    }


def compute_auroc(y: np.ndarray, p: np.ndarray) -> float:
    """Compute AUROC via Mann-Whitney U rank statistic."""
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def calibration_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Compute Brier score, calibration slope, and calibration-in-the-large (CITL)."""
    eps = 1e-6
    p_clip = np.clip(p, eps, 1.0 - eps)
    logit_p = np.log(p_clip / (1.0 - p_clip))
    brier = float(np.mean((p_clip - y) ** 2))
    # IRLS logistic fit for y ~ intercept + slope * logit_p
    a, b = 0.0, 1.0
    for _ in range(18):
        eta = a + b * logit_p
        mu = 1.0 / (1.0 + np.exp(-np.clip(eta, -20, 20)))
        w = np.clip(mu * (1.0 - mu), 1e-6, None)
        z = eta + (y - mu) / w
        X = np.column_stack([np.ones_like(logit_p), logit_p])
        XtW = X.T * w
        beta = np.linalg.solve(XtW @ X + 1e-8 * np.eye(2), XtW @ z)
        a, b = float(beta[0]), float(beta[1])
    citl = float(np.mean(y) - np.mean(p_clip))
    return {"brier": brier, "slope": b, "citl": citl, "auroc": compute_auroc(y, p)}


def decision_curve(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Net Benefit for model, treat-all, and treat-none across thresholds."""
    n = float(len(y))
    prev = float(np.mean(y))
    nb_model = np.zeros_like(thresholds, dtype=float)
    nb_all = np.zeros_like(thresholds, dtype=float)
    for idx, pt in enumerate(thresholds):
        tp = float(np.sum((p >= pt) & (y == 1)))
        fp = float(np.sum((p >= pt) & (y == 0)))
        w = pt / (1.0 - pt)
        nb_model[idx] = (tp / n) - (fp / n) * w
        nb_all[idx] = prev - (1.0 - prev) * w
    nb_none = np.zeros_like(thresholds, dtype=float)
    return nb_model, nb_all, nb_none
