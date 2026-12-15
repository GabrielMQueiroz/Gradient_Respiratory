"""
Generate the capstone narrative figure (fig16_methods_story_and_complementarity.png / .pdf)
telling the full empirical story of:
  A. Method Progression (MAE from naive RGB -> Dual-IIR Directional EVM -> Depth-ROI / SQI Fallback)
  B. Why Each Method Is Strong Standalone — And Where It Breaks (Clean vs. Difficult & Neonate vs. Pediatric)
  C. Complementarity in Action: Top Rescued Clinical Clips on N = 332 (Baseline |Err| -> Depth-ROI |Err|)
  D. Operating Regime & Trade-off (SQI-Triggered Fallback: 0 ms GPU on 74% clean clips, safety net on 26% low-SQI clips)
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(REPO_ROOT, "experiments", "results")
FIGURES_DIR = os.path.join(REPO_ROOT, "experiments", "figures")


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.labelsize": 10.0,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.frameon": True,
            "legend.framealpha": 0.93,
            "legend.edgecolor": "#CCCCCC",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def main() -> None:
    setup_style()
    df332 = pd.read_csv(os.path.join(RESULTS_DIR, "exp15_full_mendeley_depth_fallback.csv"))
    df48 = pd.read_csv(os.path.join(RESULTS_DIR, "exp14_depth_roi_comparison.csv"))
    m_sum = pd.read_csv(os.path.join(RESULTS_DIR, "mendeley_summary.csv"))

    gt332 = df332["gt_rpm"].values
    eb_win = np.abs(df332["base_win"].values - gt332)
    ed_win = np.abs(df332["dep_win"].values - gt332)
    eb_evm = np.abs(df332["base_evm"].values - gt332)
    low_sqi = df332["base_sqi"].values < 0.45
    fb45_err = np.where(low_sqi, ed_win, eb_win)

    # Pull exact baseline numbers from mendeley_summary.csv (N=332)
    raw_mae = float(m_sum.loc[m_sum["method"].str.contains("Raw Temporal Diff"), "mae_rpm"].iloc[0])
    leg_mae = float(m_sum.loc[m_sum["method"].str.contains("Legacy Eulerian"), "mae_rpm"].iloc[0])
    # Standalone Depth PSD on N=48 (all & neonates <2 mo)
    gt48 = df48["gt_rpm"].values
    dep_psd_all = float(np.mean(np.abs(df48["depth_roi_psd"].values - gt48)))
    neo48 = df48["age_months"].values < 2.0
    dep_psd_neo = float(np.mean(np.abs(df48.loc[neo48, "depth_roi_psd"].values - gt48[neo48])))
    dep_psd_old = float(np.mean(np.abs(df48.loc[~neo48, "depth_roi_psd"].values - gt48[~neo48])))

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.6), dpi=300)
    plt.subplots_adjust(wspace=0.32, hspace=0.34)

    # ==================================================================
    # Panel A (Top-Left): Method-by-Method Gain Progression (MAE, RPM)
    # ==================================================================
    ax = axes[0, 0]
    prog_items = [
        ("Legacy Eulerian\n(Un-gated Dual-IIR, N=332)", leg_mae, "#9CA3AF", "Baseline RGB"),
        ("Raw Frame Diff\n(|I_t − I_{t-1}|, N=332)", raw_mae, "#9CA3AF", "Baseline RGB"),
        ("Standalone Depth ROI\n(Welch PSD, N=48)", dep_psd_all, "#D97706", "Depth-only (3D)"),
        ("Directional EVM\n(4×4 Cross-Spectral, N=332)", float(np.mean(eb_evm)), "#3B82F6", "Gradient EVM"),
        ("Dual-IIR Windowed\n(f+2f SNR-Median, N=332)", float(np.mean(eb_win)), "#1D4ED8", "Gradient EVM"),
        ("SQI Fallback τ=0.45\n(26% GPU Depth, N=332)", float(np.mean(fb45_err)), "#7C3AED", "Complementary"),
        ("Always-On Depth-ROI\n∩ Dual-IIR (N=332)", float(np.mean(ed_win)), "#059669", "Complementary"),
    ]
    y = np.arange(len(prog_items))
    vals = [p[1] for p in prog_items]
    cols = [p[2] for p in prog_items]
    bars = ax.barh(y, vals, height=0.62, color=cols, alpha=0.90, edgecolor="#1F2937", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([p[0] for p in prog_items], fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 18.8)
    ax.set_xlabel("Mean Absolute Error — MAE (RPM)")
    ax.set_title("A. Accuracy Progression Across Method Families", pad=10, loc="left")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    for idx_b, (b, v) in enumerate(zip(bars, vals)):
        if idx_b <= 1:
            note = f"{v:.2f}"
        elif idx_b == 2:
            note = f"{v:.2f}  (4.06 on neonates)"
        elif idx_b in (3, 4):
            pct = 100.0 * (v - raw_mae) / raw_mae
            note = f"{v:.2f}  ({pct:.0f}% vs Raw)"
        elif idx_b == 5:
            note = f"{v:.2f}  (−0.09, 18/10 rescued)"
        else:
            note = f"{v:.2f}  (−0.13, 31/19, p=0.073)"
        ax.text(v + 0.25, b.get_y() + b.get_height() / 2.0, note, va="center", ha="left", fontsize=8.1, color="#111827")

    # ==================================================================
    # Panel B (Top-Right): Why Standalone Methods Work — And Where They Break
    # ==================================================================
    ax = axes[0, 1]
    regimes = [
        "Clean Scenes\n(SQI ≥ 0.45, n=245)",
        "Difficult Scenes\n(SQI < 0.45, n=87)",
        "Neonates <2 mo\n(Stationary, n=4)",
        "Active 2–59 mo\n(Handheld, n=44)",
    ]
    evm_reg = [
        float(np.mean(eb_win[~low_sqi])),
        float(np.mean(eb_win[low_sqi])),
        float(np.mean(np.abs(df48.loc[neo48, "base_win"].values - gt48[neo48]))),
        float(np.mean(np.abs(df48.loc[~neo48, "base_win"].values - gt48[~neo48]))),
    ]
    # Depth-ROI gated on clean/difficult (N=332) and Standalone Depth PSD on neonate/active (N=48)
    comp_or_dep = [
        float(np.mean(ed_win[~low_sqi])),
        float(np.mean(ed_win[low_sqi])),
        dep_psd_neo,
        dep_psd_old,
    ]

    x = np.arange(len(regimes))
    w = 0.35
    b_left = ax.bar(x - w / 2, evm_reg, width=w, color="#2563EB", alpha=0.88, edgecolor="#1E3A8A", linewidth=0.6, label="Dual-IIR Directional EVM (Windowed)")
    bar_cols_r = ["#059669", "#059669", "#D97706", "#D97706"]
    b_right = ax.bar(x + w / 2, comp_or_dep, width=w, color=bar_cols_r, alpha=0.88, edgecolor="#1F2937", linewidth=0.6)

    # Custom legend entries for green & amber
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#2563EB", edgecolor="#1E3A8A", label="Dual-IIR Directional EVM (Standalone)"),
        Patch(facecolor="#059669", edgecolor="#1F2937", label="Depth-ROI ∩ Dual-IIR (N=332)"),
        Patch(facecolor="#D97706", edgecolor="#1F2937", label="Standalone Depth ROI PSD (N=48)"),
    ]
    ax.axvline(1.5, color="#9CA3AF", linestyle="--", linewidth=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=8.7)
    ax.set_ylabel("MAE (RPM)")
    ax.set_ylim(0, 16.5)
    ax.set_title("B. Standalone Strengths vs. Failure Regimes", pad=10, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(handles=handles, loc="upper left", fontsize=8.2)

    for b, v in zip(b_left, evm_reg):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E40AF")
    for b, v in zip(b_right, comp_or_dep):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#111827")

    # ==================================================================
    # Panel C (Bottom-Left): Complementarity in Action — Top N=332 Rescues
    # ==================================================================
    ax = axes[1, 0]
    df_r = df332.copy()
    df_r["eb"] = eb_win
    df_r["ed"] = ed_win
    df_r["gain"] = df_r["eb"] - df_r["ed"]
    # Select top 6 clean rescues where Depth-ROI brought error down substantially
    top6 = df_r[df_r["ed"] < 15.0].sort_values("gain", ascending=False).head(6).reset_index(drop=True)

    y_r = np.arange(len(top6))
    for i, row in top6.iterrows():
        e0, e1 = float(row["eb"]), float(row["ed"])
        # Connecting arrow from Baseline error -> Depth-ROI error
        ax.annotate(
            "",
            xy=(e1 + 0.55, i),
            xytext=(e0 - 0.55, i),
            arrowprops=dict(arrowstyle="->", color="#059669", lw=2.0),
        )
        ax.scatter(e0, i, s=68, color="#DC2626", zorder=4, label="Baseline Dual-IIR |Err|" if i == 0 else "")
        ax.scatter(e1, i, s=68, color="#059669", marker="^", zorder=5, label="Depth-ROI ∩ Dual-IIR |Err|" if i == 0 else "")
        sqi_tag = "Low SQI" if row["base_sqi"] < 0.45 else "High SQI"
        ax.text(e0 + 0.7, i, f"{e0:.1f} → {e1:.1f}  (−{e0-e1:.1f}, {sqi_tag})", va="center", ha="left", fontsize=8.1, color="#1F2937")

    yt_lbls = [f"ID-{int(r['child_id'])} ({r['age_months']:.0f}m, GT={r['gt_rpm']:.0f})" for _, r in top6.iterrows()]
    ax.set_yticks(y_r)
    ax.set_yticklabels(yt_lbls, fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 52.0)
    ax.set_ylim(6.0, -0.6)
    ax.set_xlabel("Absolute Error |Est − GT| (RPM)")
    ax.set_title("C. Complementarity in Action: Largest Clutter Rescues (N = 332)", pad=10, loc="left")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.0)
    ax.text(
        0.98, 0.30,
        "Full N=332 tally:\n31 rescued (>2 RPM)\n19 worsened (>2 RPM)\n282 unchanged (±2 RPM)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.9,
        color="#374151", bbox=dict(boxstyle="round,pad=0.3", fc="#F9FAFB", ec="#D1D5DB", lw=0.8),
    )

    # ==================================================================
    # Panel D (Bottom-Right): Recommended Practical Architecture & Gains
    # ==================================================================
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("D. Practical Deployment: SQI-Triggered Complementary Pipeline", pad=10, loc="left")

    def draw_box(x0, y0, bw, bh, title, body, fc, ec, title_col="#111827"):
        box = FancyBboxPatch((x0, y0), bw, bh, boxstyle="round,pad=0.02,rounding_size=0.03", facecolor=fc, edgecolor=ec, linewidth=1.4, transform=ax.transAxes)
        ax.add_patch(box)
        ax.text(x0 + 0.025, y0 + bh - 0.038, title, transform=ax.transAxes, fontsize=9.2, fontweight="bold", color=title_col, va="top")
        ax.text(x0 + 0.025, y0 + bh - 0.095, body, transform=ax.transAxes, fontsize=8.0, color="#1F2937", va="top", linespacing=1.30)

    # Top box: Default fast CPU path
    draw_box(
        0.02, 0.72, 0.96, 0.23,
        "1. Default Path: Dual-IIR Directional EVM (CPU-only, ~3.1 ms/frame)",
        "• Training-free, rotation-invariant cross-spectral (vx, vy) + windowed (f+2f) fusion\n"
        "• Computes calibrated Signal Quality Index (SQI ∈ [0, 1]) online",
        fc="#EFF6FF", ec="#2563EB", title_col="#1E40AF",
    )

    # Left branch: Clean scenes (73.8%)
    draw_box(
        0.02, 0.30, 0.45, 0.32,
        "2a. Clean Scene (SQI ≥ 0.45)",
        "• 73.8% of clinical clips (245/332)\n"
        "• Keep Baseline Dual-IIR as-is\n"
        "• MAE = 2.77 RPM | 0 ms GPU cost\n"
        "• Avoids depth-gating regressions",
        fc="#F0FDF4", ec="#16A34A", title_col="#166534",
    )

    # Right branch: Difficult scenes (26.2%)
    draw_box(
        0.53, 0.30, 0.45, 0.32,
        "2b. Difficult Scene (SQI < 0.45)",
        "• 26.2% of clinical clips (87/332)\n"
        "• Trigger Plateau Depth-ROI ∩ IIR\n"
        "• MAE: 7.97 → 7.63 RPM (−0.33)\n"
        "• 18 rescued vs. 10 worsened (1.8:1)",
        fc="#FEF3C7", ec="#D97706", title_col="#92400E",
    )

    # Arrows from box 1 to 2a and 2b
    ax.annotate("", xy=(0.24, 0.63), xytext=(0.38, 0.71), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="#16A34A", lw=1.8))
    ax.annotate("", xy=(0.76, 0.63), xytext=(0.62, 0.71), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.8))

    # Bottom takeaway banner
    draw_box(
        0.02, 0.02, 0.96, 0.22,
        "Key Empirical Takeaway (Full N = 332 Mendeley Benchmark)",
        "• Dual-IIR EVM delivers the main leap over naive RGB (13.21 → 4.13 RPM, −69%).\n"
        "• Depth-ROI is not a standalone replacement on handheld video, nor a significant\n"
        "  global jump (p = 0.073), but acts as a low-cost 3D foreground safety net\n"
        "  on cluttered/low-SQI scenes (amortized 0.4 ms/frame GPU).",
        fc="#F5F3FF", ec="#7C3AED", title_col="#5B21B6",
    )

    fig.suptitle(
        "From Standalone Strengths to Selective Complementarity: Dual-IIR Directional EVM & Depth-Analysis ROI",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    os.makedirs(FIGURES_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        out = os.path.join(FIGURES_DIR, f"fig16_methods_story_and_complementarity.{ext}")
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved story figure: {os.path.join(FIGURES_DIR, 'fig16_methods_story_and_complementarity.png')}", flush=True)


if __name__ == "__main__":
    main()
