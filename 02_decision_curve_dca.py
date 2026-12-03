"""Template 02: Decision Curve Analysis (DCA) with Net Benefit Gain Zone."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from alcyone_pred_style import (
    PALETTE,
    apply_alcyone_style,
    decision_curve,
    generate_synthetic_cohort,
)


def plot_dca(out_dir: Path) -> None:
    apply_alcyone_style(10.5)
    data = generate_synthetic_cohort()
    y_ex = data["y_ext"]
    thresholds = np.linspace(0.05, 0.78, 74)

    nb_full, nb_all, nb_none = decision_curve(y_ex, data["p_ext_full"], thresholds)
    nb_base, _, _ = decision_curve(y_ex, data["p_ext_base"], thresholds)

    fig, ax = plt.subplots(figsize=(9.2, 5.4))

    ax.plot(thresholds, nb_all, linestyle="--", color=PALETTE["coral_stroke"], linewidth=1.4, label="Treat All")
    ax.plot(thresholds, nb_none, linestyle=":", color=PALETTE["neutral_stroke"], linewidth=1.5, label="Treat None")
    ax.plot(thresholds, nb_base, color=PALETTE["slate_stroke"], linewidth=2.0, label="Clinical Baseline Model")
    ax.plot(thresholds, nb_full, color=PALETTE["teal_stroke"], linewidth=2.4, label="Full Biomarker + Clinical Model")

    # Shade net-benefit gain over both baseline & treat-all/none
    ref_curve = np.maximum.reduce([nb_base, nb_all, nb_none])
    gain_mask = nb_full > ref_curve
    ax.fill_between(
        thresholds,
        ref_curve,
        nb_full,
        where=gain_mask,
        interpolate=True,
        color=PALETTE["teal_fill"],
        alpha=0.55,
        label="Net-Benefit Gain Zone",
    )

    # Annotate useful threshold span in clean lower-left whitespace
    if np.any(gain_mask):
        lo_t = thresholds[gain_mask][0]
        hi_t = thresholds[gain_mask][-1]
        mid_t = 0.44
        ax.annotate(
            f"Net-benefit gain zone\n($p_t$ = {lo_t:.2f} to {hi_t:.2f})",
            xy=(mid_t, float(np.interp(mid_t, thresholds, nb_full))),
            xytext=(0.12, 0.10),
            fontsize=9.5,
            color=PALETTE["ink"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["teal_stroke"], lw=1.2),
        )

    ax.set_xlim(0.05, 0.78)
    ax.set_ylim(-0.04, max(0.28, float(np.max(nb_all)) + 0.04))
    ax.set_xlabel("Threshold Probability ($p_t$)")
    ax.set_ylabel("Net Benefit")
    ax.legend(loc="upper right")

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "02_decision_curve_dca.png", dpi=400)
    fig.savefig(out_dir / "02_decision_curve_dca.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plot_dca(Path(__file__).resolve().parent / "examples")
