"""
Clean, uncluttered publication figures and age-stratified analysis for Experiment 14
(Depth-Analysis ROI & YOLO-Seg Comparison on Directional EVM, Mendeley N = 48).

Generates:
  - experiments/figures/fig14a_roi_method_comparison.png / .pdf
  - experiments/figures/fig14b_age_stratified_comparison.png / .pdf
  - experiments/results/exp14_age_stratified_summary.csv
  - Appends age-stratified table to experiments/results/exp14_depth_roi_report.md
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(REPO_ROOT, "experiments", "results")
FIGURES_DIR = os.path.join(REPO_ROOT, "experiments", "figures")
CSV_PATH = os.path.join(RESULTS_DIR, "exp14_depth_roi_comparison.csv")

# Colorblind-safe Okabe-Ito / publication palette
PALETTE = {
    "baseline": "#3B5B92",     # slate blue
    "seg_gated": "#E69F00",    # warm amber/orange
    "depth_gated": "#009E73",  # bluish green
    "depth_seg": "#0072B2",    # strong blue
    "multi": "#7A5195",        # muted purple
    "depth_psd": "#D55E00",    # vermillion
    "depth_adp": "#B91C1C",    # deep crimson
}


def setup_clean_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.labelsize": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def metric_row(gt: np.ndarray, pred: np.ndarray) -> dict:
    err = np.abs(pred - gt)
    r = float(np.corrcoef(gt, pred)[0, 1]) if len(gt) > 2 and np.std(pred) > 1e-6 and np.std(gt) > 1e-6 else np.nan
    return {
        "n": int(len(gt)),
        "mae": float(np.mean(err)),
        "medae": float(np.median(err)),
        "rmse": float(np.sqrt(np.mean((pred - gt) ** 2))),
        "w5": float(100.0 * np.mean(err <= 5.0)),
        "r": r,
    }


def make_fig14a_method_comparison(df: pd.DataFrame) -> None:
    """Clean 3-panel overall method comparison with generous whitespace."""
    gt = df["gt_rpm"].values
    fig = plt.figure(figsize=(16.5, 5.8), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.05, 1.15], wspace=0.34)

    # ------------------------------------------------------------------
    # Panel A: Horizontal MAE ranking with inline <=5 RPM & Pearson r
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    items = [
        ("YOLO-Seg ∩ Dual-IIR\n(Windowed EVM)", "seg_gated_win", PALETTE["seg_gated"]),
        ("Depth-ROI ∩ Dual-IIR\n(Pure 4×4 EVM)", "depth_gated_evm", PALETTE["depth_gated"]),
        ("Depth + YOLO-Seg ∩ Dual-IIR\n(Windowed EVM)", "depth_seg_gated_win", PALETTE["depth_seg"]),
        ("Baseline Dual-IIR\n(Windowed EVM)", "base_win", PALETTE["baseline"]),
        ("Multimodal Fusion\n(EVM + Depth PSD)", "multi_base_win", PALETTE["multi"]),
        ("Standalone Depth ROI\n(Welch PSD)", "depth_roi_psd", PALETTE["depth_psd"]),
        ("Standalone Depth ROI\n(Adaptive Hysteresis)", "depth_roi_adaptive", PALETTE["depth_adp"]),
    ]

    labels, maes, w5s, rs, cols = [], [], [], [], []
    for lbl, col_name, color in items:
        m = metric_row(gt, df[col_name].values)
        labels.append(lbl)
        maes.append(m["mae"])
        w5s.append(m["w5"])
        rs.append(m["r"])
        cols.append(color)

    y = np.arange(len(labels))
    bars = ax.barh(y, maes, height=0.62, color=cols, alpha=0.90, edgecolor="#222222", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 36.5)
    ax.set_xlabel("Mean Absolute Error — MAE (RPM)")
    ax.set_title("A. Overall Accuracy Ranking (N = 48)", pad=10, loc="left")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    for b, mae, w5, r in zip(bars, maes, w5s, rs):
        r_str = f"r={r:.2f}" if np.isfinite(r) else "r=—"
        ax.text(
            mae + 0.45,
            b.get_y() + b.get_height() / 2.0,
            f"{mae:.2f}  ({w5:.0f}% ≤5, {r_str})",
            va="center",
            ha="left",
            fontsize=8.3,
            color="#1F2937",
        )

    # ------------------------------------------------------------------
    # Panel B: ROI Strategy Ablation (Pure 4x4 EVM vs. Windowed f+2f)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    strategies = [
        ("Dual-IIR\n(Baseline)", "base_evm", "base_win"),
        ("YOLO-Seg\n∩ Dual-IIR", "seg_gated_evm", "seg_gated_win"),
        ("Depth-ROI\n∩ Dual-IIR", "depth_gated_evm", "depth_gated_win"),
        ("Depth+Seg\n∩ Dual-IIR", "depth_seg_gated_evm", "depth_seg_gated_win"),
    ]
    x = np.arange(len(strategies))
    width = 0.36
    evm_maes = [float(np.mean(np.abs(df[c1].values - gt))) for _, c1, _ in strategies]
    win_maes = [float(np.mean(np.abs(df[c2].values - gt))) for _, _, c2 in strategies]

    b1 = ax.bar(x - width / 2, evm_maes, width, label="Pure 4×4 Directional EVM", color="#60A5FA", edgecolor="#1E3A8A", linewidth=0.7)
    b2 = ax.bar(x + width / 2, win_maes, width, label="Windowed SNR-Median (f+2f)", color="#1D4ED8", edgecolor="#1E3A8A", linewidth=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in strategies], fontsize=9)
    ax.set_ylim(0, 8.2)
    ax.set_ylabel("MAE (RPM)")
    ax.set_title("B. ROI Gating Effect on EVM Stages", pad=10, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8.5)

    for b, v in zip(b1, evm_maes):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E40AF")
    for b, v in zip(b2, win_maes):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#111827")

    # ------------------------------------------------------------------
    # Panel C: Clean Predicted vs. Ground-Truth Scatter
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    ax.plot([12, 100], [12, 100], linestyle="--", color="#4B5563", linewidth=1.1, label="Identity (y = x)")
    ax.fill_between([12, 100], [7, 95], [17, 105], color="#9CA3AF", alpha=0.16, label="±5 RPM band")

    ax.scatter(
        gt, df["depth_roi_psd"].values,
        s=32, alpha=0.50, color=PALETTE["depth_psd"], marker="x", linewidths=1.3,
        label=f"Depth ROI PSD (MAE={np.mean(np.abs(df['depth_roi_psd']-gt)):.2f})",
    )
    ax.scatter(
        gt, df["base_win"].values,
        s=38, alpha=0.68, color=PALETTE["baseline"], edgecolors="white", linewidths=0.4,
        label=f"Baseline Win EVM (MAE={np.mean(np.abs(df['base_win']-gt)):.2f})",
    )
    ax.scatter(
        gt, df["seg_gated_win"].values,
        s=44, alpha=0.82, color=PALETTE["seg_gated"], marker="^", edgecolors="#7C2D12", linewidths=0.45,
        label=f"YOLO-Seg ∩ IIR Win (MAE={np.mean(np.abs(df['seg_gated_win']-gt)):.2f})",
    )

    # Annotate rescued extreme tachypnea outlier (ID-1358, GT=96.5)
    row_out = df[df["child_id"] == 1358]
    if len(row_out) == 1:
        gx = float(row_out["gt_rpm"].iloc[0])
        gy_base = float(row_out["base_win"].iloc[0])
        gy_seg = float(row_out["seg_gated_win"].iloc[0])
        ax.annotate(
            "ID-1358 rescued\n(32 → 86 RPM)",
            xy=(gx, gy_seg - 1.5),
            xytext=(68, 56),
            fontsize=8.3,
            color="#92400E",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#D97706", lw=0.7),
            arrowprops=dict(arrowstyle="->", color="#92400E", lw=1.1, connectionstyle="arc3,rad=0.15"),
        )
        ax.annotate(
            "",
            xy=(gx, gy_seg - 2.0),
            xytext=(gx, gy_base + 2.0),
            arrowprops=dict(arrowstyle="->", color="#6B7280", ls=":", lw=1.0),
        )

    ax.set_xlim(12, 102)
    ax.set_ylim(12, 102)
    ax.set_xlabel("Ground-Truth RR (RPM)")
    ax.set_ylabel("Estimated RR (RPM)")
    ax.set_title("C. Predicted vs. Ground-Truth RR", pad=10, loc="left")
    ax.grid(True, linestyle="--", alpha=0.30)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=8.0)

    fig.suptitle(
        "Depth-Analysis ROI & YOLO-Seg Gating on Directional EVM (Mendeley Pediatric Dataset, N = 48)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    os.makedirs(FIGURES_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        out = os.path.join(FIGURES_DIR, f"fig14a_roi_method_comparison.{ext}")
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def make_fig14b_age_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Clean 2-panel age-stratified comparison + CSV summary table."""
    bins = [-0.1, 2.0, 12.0, 24.0, 100.0]
    grp_labels = [
        "<2 mo\n(Neonate)",
        "2–11 mo\n(Infant)",
        "12–23 mo\n(Toddler)",
        "24–59 mo\n(Child)",
    ]
    grp_plain = ["<2 mo (Neonate)", "2-11 mo (Infant)", "12-23 mo (Toddler)", "24-59 mo (Child)"]

    df = df.copy()
    df["age_group"] = pd.cut(df["age_months"], bins=bins, labels=grp_plain, right=False)

    methods_age = [
        ("Baseline EVM (Windowed)", "base_win", PALETTE["baseline"]),
        ("YOLO-Seg ∩ Dual-IIR (Win)", "seg_gated_win", PALETTE["seg_gated"]),
        ("Depth-ROI ∩ Dual-IIR (EVM)", "depth_gated_evm", PALETTE["depth_gated"]),
        ("Depth+Seg ∩ Dual-IIR (Win)", "depth_seg_gated_win", PALETTE["depth_seg"]),
        ("Standalone Depth (Welch PSD)", "depth_roi_psd", PALETTE["depth_psd"]),
        ("Standalone Depth (Adaptive)", "depth_roi_adaptive", PALETTE["depth_adp"]),
    ]

    # Build age-stratified summary table
    summary_rows = []
    for g_name in grp_plain:
        sub = df[df["age_group"] == g_name]
        gt_g = sub["gt_rpm"].values
        for m_label, m_col, _ in methods_age:
            st = metric_row(gt_g, sub[m_col].values)
            summary_rows.append(
                {
                    "age_group": g_name,
                    "n_videos": st["n"],
                    "mean_gt_rpm": float(np.mean(gt_g)),
                    "method": m_label,
                    "mae_rpm": st["mae"],
                    "median_ae_rpm": st["medae"],
                    "rmse_rpm": st["rmse"],
                    "within_5rpm_pct": st["w5"],
                    "pearson_r": st["r"],
                }
            )
    age_df = pd.DataFrame(summary_rows)
    age_csv = os.path.join(RESULTS_DIR, "exp14_age_stratified_summary.csv")
    age_df.to_csv(age_csv, index=False)

    # ------------------------------------------------------------------
    # Plot 2 spacious panels: (A) Grouped MAE by Age Group, (B) Within ±5 RPM by Age Group + Error vs Age
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.28})

    # Panel A: Grouped MAE across the 4 pediatric age strata (5 methods, excluding Adaptive 22+ RPM to keep y-axis crisp, or annotate it)
    plot_methods = methods_age[:5]
    x = np.arange(len(grp_plain))
    n_m = len(plot_methods)
    width = 0.155
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * width

    for idx_m, (m_label, m_col, color) in enumerate(plot_methods):
        vals = []
        for g_name in grp_plain:
            sub = df[df["age_group"] == g_name]
            vals.append(float(np.mean(np.abs(sub[m_col].values - sub["gt_rpm"].values))))
        bars = ax1.bar(
            x + offsets[idx_m], vals, width=width * 0.92,
            label=m_label, color=color, alpha=0.90, edgecolor="#222222", linewidth=0.5
        )
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.35,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                rotation=0,
                color="#1F2937",
            )

    counts = [int((df["age_group"] == g).sum()) for g in grp_plain]
    mean_gts = [float(df[df["age_group"] == g]["gt_rpm"].mean()) for g in grp_plain]
    xtick_lbls = [f"{lbl}\nn={c}, GT̄={mg:.0f}" for lbl, c, mg in zip(grp_labels, counts, mean_gts)]
    ax1.set_xticks(x)
    ax1.set_xticklabels(xtick_lbls, fontsize=9)
    ax1.set_ylabel("Mean Absolute Error — MAE (RPM)")
    ax1.set_ylim(0, max(24.0, age_df[age_df["method"] != "Standalone Depth (Adaptive)"]["mae_rpm"].max() * 1.18))
    ax1.set_title("A. Respiratory Rate Error (MAE) by Pediatric Age Group", pad=10, loc="left")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=8.3, ncol=1)

    # Panel B: Within ±5 RPM Clinical Accuracy (%) by Age Group (line/marker profile — super clean & readable)
    markers = ["o", "^", "s", "D", "x"]
    for idx_m, (m_label, m_col, color) in enumerate(plot_methods):
        w5_vals = []
        for g_name in grp_plain:
            sub = df[df["age_group"] == g_name]
            err = np.abs(sub[m_col].values - sub["gt_rpm"].values)
            w5_vals.append(float(100.0 * np.mean(err <= 5.0)))
        ls = "--" if "Standalone" in m_label else "-"
        lw = 1.8 if "Standalone" in m_label else 2.3
        ax2.plot(
            x, w5_vals, marker=markers[idx_m], markersize=7.5, linestyle=ls, linewidth=lw,
            color=color, label=m_label, alpha=0.92
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(xtick_lbls, fontsize=9)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Clinical Accuracy: Within ±5 RPM (%)")
    ax2.set_title("B. Clinical Agreement (≤5 RPM) Across Age Strata", pad=10, loc="left")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.axhline(80.0, color="#6B7280", linestyle=":", linewidth=1.0, label="80% reference")
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.suptitle(
        "Age-Stratified Comparison: Directional EVM + Depth/YOLO-Seg ROI vs. Standalone Depth (Mendeley N = 48)",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    for ext in ("png", "pdf"):
        out = os.path.join(FIGURES_DIR, f"fig14b_age_stratified_comparison.{ext}")
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    return age_df


def append_age_table_to_report(age_df: pd.DataFrame) -> None:
    report_path = os.path.join(RESULTS_DIR, "exp14_depth_roi_report.md")
    if not os.path.exists(report_path):
        return
    with open(report_path, "r", encoding="utf-8") as f:
        text = f.read()

    marker = "## 3. Age-Stratified Performance Comparison"
    if marker in text:
        text = text[: text.index(marker)].rstrip() + "\n\n"
    else:
        text = text.rstrip() + "\n\n"

    # Pivot table of MAE (and Within ±5 RPM) by age group
    lines = [
        f"{marker}\n",
        "### MAE (RPM) by Pediatric Age Group\n",
    ]
    piv_mae = age_df.pivot(index="method", columns="age_group", values="mae_rpm")
    cols = ["<2 mo (Neonate)", "2-11 mo (Infant)", "12-23 mo (Toddler)", "24-59 mo (Child)"]
    piv_mae = piv_mae[cols]
    lines.append("| Method | " + " | ".join(cols) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(cols)) + " |")
    for m, row in piv_mae.iterrows():
        lines.append("| " + str(m) + " | " + " | ".join(f"{row[c]:.2f}" for c in cols) + " |")

    lines.append("\n### Within ±5 RPM (%) by Pediatric Age Group\n")
    piv_w5 = age_df.pivot(index="method", columns="age_group", values="within_5rpm_pct")[cols]
    lines.append("| Method | " + " | ".join(cols) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(cols)) + " |")
    for m, row in piv_w5.iterrows():
        lines.append("| " + str(m) + " | " + " | ".join(f"{row[c]:.1f}%" for c in cols) + " |")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(text + "\n".join(lines) + "\n")


def main() -> None:
    setup_clean_style()
    df = pd.read_csv(CSV_PATH)
    make_fig14a_method_comparison(df)
    age_df = make_fig14b_age_comparison(df)
    append_age_table_to_report(age_df)

    cols = ["<2 mo (Neonate)", "2-11 mo (Infant)", "12-23 mo (Toddler)", "24-59 mo (Child)"]
    print("=== MAE (RPM) by Age Group ===")
    print(age_df.pivot(index="method", columns="age_group", values="mae_rpm")[cols].to_string(float_format=lambda v: f"{v:.2f}"))
    print("\n=== Within ±5 RPM (%) by Age Group ===")
    print(age_df.pivot(index="method", columns="age_group", values="within_5rpm_pct")[cols].to_string(float_format=lambda v: f"{v:.1f}%"))
    print("\nSaved clean figures:")
    print(f"  {os.path.join(FIGURES_DIR, 'fig14a_roi_method_comparison.png')}")
    print(f"  {os.path.join(FIGURES_DIR, 'fig14b_age_stratified_comparison.png')}")


if __name__ == "__main__":
    main()
