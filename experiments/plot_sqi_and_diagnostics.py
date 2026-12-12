"""
Generate Figure 6 for paper/main.tex:
  A. SQI Confidence Gating: Coverage (%) vs. MAE (RPM), 95% LoA half-width, and Pearson r (N=332)
  B. Calibrated SQI Separation: Accurate (|err| <= 5 RPM) vs. Inaccurate (|err| > 5 RPM) clips
  C. Illumination / Auto-Exposure Spike Diagnosis (Bad vs. Good performers from luminosity_analysis.csv)

Outputs:
  - experiments/figures/fig16_sqi_and_diagnostics.png / .pdf
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from sttensor.benchmarks import setup_publication_style


def main() -> None:
    setup_publication_style()

    bench = pd.read_csv(os.path.join("experiments", "results", "mendeley_benchmark.csv"))
    luma = pd.read_csv(os.path.join("experiments", "results", "luminosity_analysis.csv"))

    gt = bench["gt_rpm"].values
    pred = bench["rr_windowed_rpm"].values
    abs_err = np.abs(pred - gt)
    diff = pred - gt
    sqi = bench["sqi"].values

    # Compute smooth coverage curve from 100% down to 50%
    covs = np.linspace(100, 50, 26)
    maes, loas, rs = [], [], []
    for c in covs:
        thr = float(np.quantile(sqi, 1.0 - c / 100.0)) if c < 100 else -1.0
        m = sqi >= thr
        maes.append(float(np.mean(abs_err[m])))
        loas.append(float(1.96 * np.std(diff[m])))
        rs.append(float(np.corrcoef(gt[m], pred[m])[0, 1]))

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7), dpi=200)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Coverage vs MAE & 95% LoA
    # ------------------------------------------------------------------
    ax = axes[0]
    ax.plot(covs, maes, color="#0d47a1", linewidth=2.3, marker="o", markersize=3.5, label="MAE (RPM)")
    ax.plot(covs, loas, color="#c62828", linewidth=2.0, linestyle="--", marker="s", markersize=3.0, label="95% LoA (±RPM)")
    ax.axvline(80, color="#2e7d32", linestyle=":", linewidth=1.4)
    ax.text(82.0, 14.8, "80% cov.\nMAE=2.86\nr=0.94", ha="right", va="top", fontsize=7.8, color="#1b5e20", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#a5d6a7", alpha=0.9))
    ax.set_xlim(102, 48)  # 100% on left -> stricter gating on right
    ax.set_ylim(0, 16.0)
    ax.set_xlabel("Retained Clinical Coverage (%)")
    ax.set_ylabel("Error / 95% LoA Half-Width (RPM)")
    ax.set_title("A. SQI Gating: Coverage vs. Accuracy", fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.2, loc="lower left")
    ax.grid(True, linestyle="--", alpha=0.3)

    # Secondary axis for Pearson r
    ax2 = ax.twinx()
    ax2.plot(covs, rs, color="#2e7d32", linewidth=1.8, linestyle="-.", label="Pearson r")
    ax2.set_ylim(0.80, 1.00)
    ax2.set_ylabel("Pearson r", color="#2e7d32")
    ax2.tick_params(axis="y", labelcolor="#2e7d32")

    # ------------------------------------------------------------------
    # Panel B: SQI Distribution for Accurate vs Inaccurate Clips
    # ------------------------------------------------------------------
    ax = axes[1]
    sqi_good = sqi[abs_err <= 5.0]
    sqi_bad = sqi[abs_err > 5.0]
    _, p_sqi = stats.mannwhitneyu(sqi_good, sqi_bad, alternative="greater")

    bins = np.linspace(0.0, 1.0, 21)
    ax.hist(sqi_good, bins=bins, density=True, color="#2e7d32", alpha=0.60, edgecolor="white",
            label=f"|Err| ≤ 5 RPM (n={len(sqi_good)}, med={np.median(sqi_good):.2f})")
    ax.hist(sqi_bad, bins=bins, density=True, color="#c62828", alpha=0.55, edgecolor="white",
            label=f"|Err| > 5 RPM (n={len(sqi_bad)}, med={np.median(sqi_bad):.2f})")
    ax.axvline(0.42, color="black", linestyle="--", linewidth=1.2, label="80% cov. threshold (0.42)")
    ax.set_ylim(0, 6.2)
    ax.set_xlabel("Signal Quality Index (SQI)")
    ax.set_ylabel("Probability Density")
    ax.set_title(f"B. SQI Separation (MW p = {p_sqi:.1e})", fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.6, loc="upper left", framealpha=0.95)
    ax.grid(True, linestyle="--", alpha=0.3)

    # ------------------------------------------------------------------
    # Panel C: Illumination Spike Diagnosis (99th-Pct Frame Jump)
    # ------------------------------------------------------------------
    ax = axes[2]
    g_luma = luma[luma["group"].str.startswith("Good")]["p99_jump"].values
    b_luma = luma[luma["group"].str.startswith("Bad")]["p99_jump"].values
    _, p_luma = stats.mannwhitneyu(b_luma, g_luma, alternative="greater")

    ax.boxplot(
        [g_luma, b_luma],
        tick_labels=["Clean / Low-Err\n(n=25)", "High-Err Outliers\n(n=25)"],
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.8),
        boxprops=dict(facecolor="#cfd8dc", edgecolor="#37474f"),
    )
    rng = np.random.default_rng(7)
    ax.scatter(1 + rng.normal(0, 0.06, len(g_luma)), g_luma, color="#2e7d32", s=22, alpha=0.75)
    ax.scatter(2 + rng.normal(0, 0.06, len(b_luma)), b_luma, color="#c62828", s=22, alpha=0.75)
    ax.set_ylabel("99th-Pct Frame-to-Frame Luminosity Jump")
    ax.set_title(f"C. Auto-Exposure Spikes (MW p = {p_luma:.4f})", fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle(
        "Clinical Reliability Analysis: SQI Confidence Gating & Illumination Spike Diagnostics (N = 332)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_png = os.path.join("experiments", "figures", "fig16_sqi_and_diagnostics.png")
    out_pdf = os.path.join("experiments", "figures", "fig16_sqi_and_diagnostics.pdf")
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
