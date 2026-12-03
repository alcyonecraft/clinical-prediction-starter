"""Template 01: TRIPOD Calibration Curve with Bootstrap 95% CI & Rug Distribution."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from alcyone_pred_style import (
    PALETTE,
    apply_alcyone_style,
    calibration_metrics,
    generate_synthetic_cohort,
)


def binned_calibration(y: np.ndarray, p: np.ndarray, n_bins: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute quantile-binned observed proportions and bootstrap 95% CIs."""
    edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = 0.0
    edges[-1] = 1.0
    mean_p, mean_y, lo_y, hi_y = [], [], [], []
    rng = np.random.default_rng(42)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        if np.sum(mask) < 4:
            continue
        pb = p[mask]
        yb = y[mask]
        mp = float(np.mean(pb))
        my = float(np.mean(yb))
        boot = [float(np.mean(rng.choice(yb, size=len(yb), replace=True))) for _ in range(300)]
        mean_p.append(mp)
        mean_y.append(my)
        lo_y.append(float(np.percentile(boot, 2.5)))
        hi_y.append(float(np.percentile(boot, 97.5)))
    return np.array(mean_p), np.array(mean_y), np.array(lo_y), np.array(hi_y)


def plot_calibration(out_dir: Path) -> None:
    apply_alcyone_style(10.5)
    data = generate_synthetic_cohort()

    fig = plt.figure(figsize=(9.2, 6.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[4.3, 1.0], hspace=0.12)
    ax = fig.add_subplot(gs[0])
    ax_hist = fig.add_subplot(gs[1], sharex=ax)

    # Ideal diagonal
    ax.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["neutral_stroke"], linewidth=1.2, label="Ideal calibration (slope = 1.00)")

    # Training cohort
    mp_tr, my_tr, lo_tr, hi_tr = binned_calibration(data["y_train"], data["p_train_full"])
    m_tr = calibration_metrics(data["y_train"], data["p_train_full"])
    ax.fill_between(mp_tr, lo_tr, hi_tr, color=PALETTE["slate_fill"], alpha=0.55)
    ax.plot(
        mp_tr,
        my_tr,
        "-o",
        color=PALETTE["slate_stroke"],
        markerfacecolor=PALETTE["slate_fill"],
        markeredgewidth=1.4,
        markersize=5.8,
        linewidth=1.9,
        label=f"Development (n=600) | AUC {m_tr['auroc']:.3f} | Brier {m_tr['brier']:.3f}",
    )

    # External validation cohort
    mp_ex, my_ex, lo_ex, hi_ex = binned_calibration(data["y_ext"], data["p_ext_full"])
    m_ex = calibration_metrics(data["y_ext"], data["p_ext_full"])
    ax.fill_between(mp_ex, lo_ex, hi_ex, color=PALETTE["teal_fill"], alpha=0.55)
    ax.plot(
        mp_ex,
        my_ex,
        "-s",
        color=PALETTE["teal_stroke"],
        markerfacecolor=PALETTE["teal_fill"],
        markeredgewidth=1.4,
        markersize=5.6,
        linewidth=2.1,
        label=f"External Validation (n=300) | AUC {m_ex['auroc']:.3f} | Brier {m_ex['brier']:.3f}",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Observed Event Proportion")
    ax.tick_params(labelbottom=False)
    ax.legend(loc="upper left", handlelength=2.2)

    # Metrics summary box (unboxed clean callout)
    summary_text = (
        f"External Calibration\n"
        f"Slope = {m_ex['slope']:.2f}  |  CITL = {m_ex['citl']:+.3f}\n"
        f"Brier = {m_ex['brier']:.3f}  |  Shaded = 95% CI"
    )
    ax.text(
        0.97,
        0.06,
        summary_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5,
        color=PALETTE["ink"],
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F7F8FA", edgecolor=PALETTE["neutral_fill"], linewidth=0.8),
    )

    # Probability distribution strip below
    bins = np.linspace(0.0, 1.0, 26)
    ax_hist.hist(
        data["p_ext_full"][data["y_ext"] == 0],
        bins=bins,
        color=PALETTE["slate_fill"],
        edgecolor=PALETTE["slate_stroke"],
        linewidth=0.7,
        alpha=0.85,
        label="Non-event (Y=0)",
    )
    ax_hist.hist(
        data["p_ext_full"][data["y_ext"] == 1],
        bins=bins,
        color=PALETTE["coral_fill"],
        edgecolor=PALETTE["coral_stroke"],
        linewidth=0.7,
        alpha=0.75,
        label="Event (Y=1)",
    )
    ax_hist.set_xlabel("Predicted 3-Year Risk Probability")
    ax_hist.set_ylabel("Count")
    ax_hist.legend(loc="upper right", ncol=2, fontsize=9.0)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "01_calibration_curve.png", dpi=400)
    fig.savefig(out_dir / "01_calibration_curve.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plot_calibration(Path(__file__).resolve().parent / "examples")
