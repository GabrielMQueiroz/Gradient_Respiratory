"""
Generate publication-quality 4-panel figure for Experiment 08:
Mendeley Pediatric Respiratory Rate Benchmark (N=332 clinical videos, DOI: 10.17632/72dd3rkttf.2).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sttensor.benchmarks import setup_publication_style


def main() -> None:
    setup_publication_style()

    bench_path = os.path.join("experiments", "results", "mendeley_benchmark.csv")
    df = pd.read_csv(bench_path)
    gt = df["gt_rpm"].values

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), dpi=200)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Method Comparison (MAE, Median AE, Within ±5 RPM)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    methods = [
        ("Legacy\nEulerian", "rr_legacy_eulerian", "#9e9e9e"),
        ("Raw Temp.\nDiff", "rr_raw_diff", "#b0bec5"),
        ("Eigenvalue\n$\\lambda_1(2f\\to f)$", "rr_lambda1_2f", "#ffb74d"),
        ("Online\nGoertzel", "rr_selective_goertzel", "#42a5f5"),
        ("Selective\nFused", "rr_selective_fused", "#26a69a"),
        ("Selective\nSigned EVM", "rr_evm_signed", "#1b5e20"),
    ]
    labels = [m[0] for m in methods]
    maes = [float(np.mean(np.abs(df[m[1]].values - gt))) for m in methods]
    meds = [float(np.median(np.abs(df[m[1]].values - gt))) for m in methods]
    colors = [m[2] for m in methods]

    x = np.arange(len(methods))
    w = 0.36
    b1 = ax.bar(x - w / 2, maes, width=w, color=colors, edgecolor="black", linewidth=0.6, label="MAE (RPM)")
    b2 = ax.bar(
        x + w / 2,
        meds,
        width=w,
        color=colors,
        alpha=0.45,
        edgecolor="black",
        linewidth=0.6,
        hatch="//",
        label="Median AE (RPM)",
    )
    for bar, val in zip(b1, maes):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for bar, val in zip(b2, meds):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Absolute Error (RPM)")
    ax.set_ylim(0, max(maes) * 1.18)
    ax.set_title("A. Error Comparison Across Methods (N = 332)", fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel B: Ground Truth vs Predicted Scatter (Legacy vs Improved)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    pred_leg = df["rr_legacy_eulerian"].values
    pred_sel = df["rr_evm_signed"].values
    r_leg = float(np.corrcoef(gt, pred_leg)[0, 1])
    r_sel = float(np.corrcoef(gt, pred_sel)[0, 1])

    lims = [12, 102]
    ax.fill_between(lims, [lims[0] - 5, lims[1] - 5], [lims[0] + 5, lims[1] + 5], color="#c8e6c9", alpha=0.45, label="±5 RPM clinical band")
    ax.plot(lims, lims, "k--", linewidth=1.2, alpha=0.75, label="Identity (y = x)")
    ax.scatter(gt, pred_leg, s=16, alpha=0.30, color="#78909c", edgecolors="none", label=f"Legacy Eulerian (r = {r_leg:.2f})")
    ax.scatter(gt, pred_sel, s=22, alpha=0.75, color="#1b5e20", edgecolors="white", linewidth=0.3, label=f"Selective Signed EVM (r = {r_sel:.2f})")

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Reference Respiratory Rate — Expert Panel (RPM)")
    ax.set_ylabel("Estimated Respiratory Rate (RPM)")
    ax.set_title("B. Clinical Agreement: Legacy vs. Selective Spatio-Temporal EVM", fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8, loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.3)

    # ------------------------------------------------------------------
    # Panel C: Bland-Altman Plot (Selective Signed EVM)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    mean_rr = 0.5 * (gt + pred_sel)
    diff_rr = pred_sel - gt
    bias = float(np.mean(diff_rr))
    sd = float(np.std(diff_rr))
    loa_hi = bias + 1.96 * sd
    loa_lo = bias - 1.96 * sd

    facilities = df["facility"].unique()
    fac_colors = ["#1565c0", "#ef6c00", "#2e7d32"]
    for fac, col in zip(facilities, fac_colors):
        mask = df["facility"].values == fac
        short_fac = fac.replace("Institute of Child & Mother Health", "ICMH Hospital") \
                       .replace("Zakiganj Upazila Health Complex", "Zakiganj UHC") \
                       .replace("Community Clinics in Zakiganj", "Community Clinics")
        ax.scatter(mean_rr[mask], diff_rr[mask], s=22, alpha=0.65, color=col, edgecolors="white", linewidth=0.3, label=f"{short_fac} (n={mask.sum()})")

    ax.axhline(bias, color="black", linestyle="-", linewidth=1.2, label=f"Bias = {bias:+.2f} RPM")
    ax.axhline(loa_hi, color="#c62828", linestyle="--", linewidth=1.0, label=f"95% LoA = [{loa_lo:+.1f}, {loa_hi:+.1f}]")
    ax.axhline(loa_lo, color="#c62828", linestyle="--", linewidth=1.0)
    ax.axhspan(-5.0, 5.0, color="#c8e6c9", alpha=0.25)

    ax.set_xlabel("Mean of Reference & Estimated RR (RPM)")
    ax.set_ylabel("Error: Estimated − Reference (RPM)")
    ax.set_title("C. Bland-Altman Agreement by Clinical Site (Selective Signed EVM)", fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.8, loc="lower left", ncol=2)
    ax.grid(True, linestyle="--", alpha=0.3)

    # ------------------------------------------------------------------
    # Panel D: Cumulative Error Distribution (CDF)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    thresholds = np.linspace(0, 30, 301)
    cdf_specs = [
        ("Selective Signed EVM (PCA)", "rr_evm_signed", "#1b5e20", "-", 2.2),
        ("Selective Fused (EVM + $\\lambda_1$)", "rr_selective_fused", "#26a69a", "--", 1.9),
        ("Selective Online DampedGoertzel", "rr_selective_goertzel", "#1976d2", "-.", 1.9),
        ("Raw Temporal Diff", "rr_raw_diff", "#78909c", ":", 1.6),
        ("Legacy EulerianEngine", "rr_legacy_eulerian", "#d32f2f", ":", 1.8),
    ]
    for label, col_name, color, ls, lw in cdf_specs:
        abs_err = np.abs(df[col_name].values - gt)
        cdf = [100.0 * np.mean(abs_err <= t) for t in thresholds]
        w5 = 100.0 * np.mean(abs_err <= 5.0)
        ax.plot(thresholds, cdf, color=color, linestyle=ls, linewidth=lw, label=f"{label} ({w5:.1f}% ≤ 5 RPM)")

    ax.axvline(3.0, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axvline(5.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.text(2.7, 12, "±3 RPM", fontsize=7.8, color="gray", ha="right")
    ax.text(5.3, 12, "±5 RPM", fontsize=8, color="black", fontweight="bold", ha="left")

    ax.set_xlim(0, 30)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Absolute Error Tolerance (RPM)")
    ax.set_ylabel("Subjects Within Tolerance (%)")
    ax.set_title("D. Cumulative Accuracy Curve Across Error Tolerances", fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(
        "Mendeley Pediatric Respiratory Rate Benchmark (N = 332 Clinical Videos, 16.0–96.5 RPM, 720p @ 25 fps)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_dir = os.path.join("experiments", "figures")
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, "fig08_mendeley_benchmark.png")
    pdf_path = os.path.join(out_dir, "fig08_mendeley_benchmark.pdf")
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
