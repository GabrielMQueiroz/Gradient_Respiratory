"""
Generate a dedicated 4-panel figure visualizing the difference between
Ground-Truth (Expert Panel) and Estimated Respiratory Rate across all N=332
Mendeley pediatric clinical videos.

Outputs:
  - experiments/figures/fig13_gt_vs_estimated_difference.png
  - experiments/figures/fig13_gt_vs_estimated_difference.pdf
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from sttensor.benchmarks import setup_publication_style


def main() -> None:
    setup_publication_style()

    df = pd.read_csv(os.path.join("experiments", "results", "mendeley_benchmark.csv"))
    df["diff_evm"] = df["rr_windowed_rpm"] - df["gt_rpm"]
    df["abs_err_evm"] = np.abs(df["diff_evm"])
    df["diff_legacy"] = df["rr_legacy_eulerian"] - df["gt_rpm"]

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.4), dpi=200)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: All 332 Subjects Sorted by Ground Truth RR + Error Stems
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    dfs = df.sort_values("gt_rpm").reset_index(drop=True)
    x_idx = np.arange(len(dfs))
    gt_s = dfs["gt_rpm"].values
    est_s = dfs["rr_windowed_rpm"].values
    abs_s = dfs["abs_err_evm"].values

    # Color-coded error stems
    for mask, col, lbl in [
        (abs_s <= 5.0, "#2e7d32", f"|Error| ≤ 5 RPM (n={(abs_s <= 5.0).sum()}, {100*np.mean(abs_s<=5.0):.1f}%)"),
        ((abs_s > 5.0) & (abs_s <= 15.0), "#fb8c00", f"5 < |Error| ≤ 15 RPM (n={((abs_s>5)&(abs_s<=15)).sum()})"),
        (abs_s > 15.0, "#c62828", f"|Error| > 15 RPM (n={(abs_s > 15.0).sum()})"),
    ]:
        xs = x_idx[mask]
        ax.vlines(xs, gt_s[mask], est_s[mask], color=col, alpha=0.55, linewidth=0.9)
        ax.scatter(xs, est_s[mask], color=col, s=11, alpha=0.85, edgecolors="none", label=lbl)

    ax.plot(x_idx, gt_s, color="black", linewidth=2.0, label="Ground Truth (Expert Panel)", zorder=5)
    ax.set_xlabel("Subjects Sorted by Reference RR (1 to 332)")
    ax.set_ylabel("Respiratory Rate (RPM)")
    ax.set_ylim(10, 102)
    ax.set_title("A. Per-Subject Ground Truth vs. Estimated RR (All N = 332)", fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8, loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.3)

    # ------------------------------------------------------------------
    # Panel B: Signed Error Distribution (Estimated - Ground Truth)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    bins = np.linspace(-55, 55, 45)
    d_evm = df["diff_evm"].values
    d_leg = df["diff_legacy"].values

    ax.axvspan(-5, 5, color="#c8e6c9", alpha=0.45, label="±5 RPM clinical band")
    ax.axvspan(-3, 3, color="#81c784", alpha=0.35, label="±3 RPM tight band")
    ax.hist(d_leg, bins=bins, density=True, color="#90a4ae", alpha=0.40, edgecolor="none", label=f"Legacy EVM (bias={np.mean(d_leg):+.1f})")
    ax.hist(d_evm, bins=bins, density=True, color="#1b5e20", alpha=0.65, edgecolor="white", linewidth=0.4, label=f"Selective EVM (bias={np.mean(d_evm):+.2f})")

    grid = np.linspace(-55, 55, 400)
    kde_evm = gaussian_kde(d_evm)
    kde_leg = gaussian_kde(d_leg)
    ax.plot(grid, kde_evm(grid), color="#1b5e20", linewidth=2.0)
    ax.plot(grid, kde_leg(grid), color="#546e7a", linestyle="--", linewidth=1.6)
    ax.axvline(0.0, color="black", linestyle="-", linewidth=1.1)

    ax.set_xlim(-55, 55)
    ax.set_ylim(0, 0.135)
    ax.set_xlabel("Signed Difference: Estimated − Ground Truth (RPM)")
    ax.set_ylabel("Probability Density")
    ax.set_title("B. Residual Error Distribution (Zero-Centered vs. Biased Baseline)", fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.8, loc="upper left", framealpha=0.95)
    ax.grid(True, linestyle="--", alpha=0.3)

    # ------------------------------------------------------------------
    # Panel C: Signed Difference Across Pediatric RR Regimes
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    regime_bins = [0, 30, 45, 60, 120]
    regime_labels = ["Slow/Normal\n(16–30)", "Moderate\n(30–45)", "Fast\n(45–60)", "Severe\n(60–96.5)"]
    df["regime"] = pd.cut(df["gt_rpm"], bins=regime_bins, labels=regime_labels)

    box_data = [df.loc[df["regime"] == lbl, "diff_evm"].values for lbl in regime_labels]
    bp = ax.boxplot(
        box_data,
        tick_labels=regime_labels,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.8),
        boxprops=dict(facecolor="#a5d6a7", edgecolor="#1b5e20", linewidth=1.2),
        whiskerprops=dict(color="#1b5e20"),
        capprops=dict(color="#1b5e20"),
    )
    rng = np.random.default_rng(42)
    for i, vals in enumerate(box_data, 1):
        jitter = rng.normal(0, 0.08, size=len(vals))
        ax.scatter(np.full_like(vals, i) + jitter, vals, s=12, alpha=0.45, color="#1b5e20", edgecolors="none")
        mae_r = float(np.mean(np.abs(vals)))
        med_r = float(np.median(np.abs(vals)))
        ax.text(i, 42, f"n={len(vals)}\nMAE={mae_r:.1f}\nMed={med_r:.1f}", ha="center", va="top", fontsize=7.8,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.9))

    ax.axhline(0.0, color="black", linestyle="-", linewidth=1.1)
    ax.axhspan(-5.0, 5.0, color="#c8e6c9", alpha=0.3)
    ax.set_ylim(-65, 48)
    ax.set_xlabel("Ground-Truth Respiratory Rate Regime (RPM)")
    ax.set_ylabel("Signed Difference: Estimated − GT (RPM)")
    ax.set_title("C. Signed Error Across Breathing-Rate Regimes", fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # ------------------------------------------------------------------
    # Panel D: Representative Paired Dumbbell Chart (12 Stratified Subjects)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    pick_idx = np.linspace(5, len(dfs) - 6, 12, dtype=int)
    sub = dfs.iloc[pick_idx].reset_index(drop=True)
    y_pos = np.arange(len(sub))

    for i, row in sub.iterrows():
        gt_v = float(row["gt_rpm"])
        est_v = float(row["rr_windowed_rpm"])
        delta = est_v - gt_v
        col = "#2e7d32" if abs(delta) <= 5.0 else ("#fb8c00" if abs(delta) <= 15.0 else "#c62828")
        ax.plot([gt_v, est_v], [i, i], color=col, linewidth=2.2, alpha=0.85)
        ax.text(max(gt_v, est_v) + 1.8, i, f"{delta:+.1f}", va="center", ha="left", fontsize=8, color=col, fontweight="bold")

    ax.scatter(sub["gt_rpm"], y_pos, color="black", s=55, marker="o", zorder=5, label="Ground Truth (GT)")
    ax.scatter(sub["rr_windowed_rpm"], y_pos, color="#0d47a1", s=65, marker="^", edgecolor="white", linewidth=0.5, zorder=6, label="Estimated (Windowed SNR-Med)")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"ID-{int(cid)}" for cid in sub["child_id"]], fontsize=8.5)
    ax.set_xlim(12, 102)
    ax.set_xlabel("Respiratory Rate (RPM)")
    ax.set_title("D. Paired GT vs. Estimate on 12 Stratified Subjects ($\\Delta$ in RPM)", fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.2, loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    fig.suptitle(
        "Ground Truth vs. Estimated Respiratory Rate Difference Analysis (Mendeley Pediatric Dataset, N = 332)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_png = os.path.join("experiments", "figures", "fig13_gt_vs_estimated_difference.png")
    out_pdf = os.path.join("experiments", "figures", "fig13_gt_vs_estimated_difference.pdf")
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
