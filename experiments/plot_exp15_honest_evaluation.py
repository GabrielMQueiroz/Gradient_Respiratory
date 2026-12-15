"""
Honest, statistically rigorous publication figures for Experiment 15
(Full N = 332 Mendeley Benchmark of Sigmoid-Plateau Depth-ROI & SQI Fallback).

Generates:
  - experiments/figures/fig15a_paired_error_and_forest.png / .pdf
      Panel A: Paired per-video error scatter (Baseline vs. Depth-ROI ∩ Dual-IIR),
               colored by Low vs. High Baseline SQI (shows rescues vs. regressions).
      Panel B: Forest plot of paired ΔMAE with 95% bootstrap CIs across Overall,
               Scene Difficulty (Low/High SQI), and Merged Age Strata (0-11m, 12-23m, 24-59m).
  - experiments/figures/fig15b_sqi_fallback_operating_curve.png / .pdf
      Panel A: SQI fallback threshold sweep (Overall MAE vs. % videos invoking GPU depth).
      Panel B: Clean vs. Difficult scene MAE comparison with 95% CIs.
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(REPO_ROOT, "experiments", "results")
FIGURES_DIR = os.path.join(REPO_ROOT, "experiments", "figures")
CSV_PATH = os.path.join(RESULTS_DIR, "exp15_full_mendeley_depth_fallback.csv")


def setup_style() -> None:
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
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.frameon": True,
            "legend.framealpha": 0.93,
            "legend.edgecolor": "#CCCCCC",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def boot_delta_ci(err_ref: np.ndarray, err_new: np.ndarray, n_boot: int = 5000, seed: int = 42):
    d = err_new - err_ref
    mean_d = float(np.mean(d))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = np.mean(d[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean_d, float(lo), float(hi)


def boot_mean_ci(vals: np.ndarray, n_boot: int = 5000, seed: int = 42):
    m = float(np.mean(vals))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boots = np.mean(vals[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return m, float(lo), float(hi)


def make_fig15a(df: pd.DataFrame, sqi_thr: float = 0.45) -> None:
    gt = df["gt_rpm"].values
    # Choose the primary comparison pair (Windowed f+2f)
    eb = np.abs(df["base_win"].values - gt)
    ed = np.abs(df["dep_win"].values - gt)
    low_sqi = df["base_sqi"].values < sqi_thr

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(17.2, 6.5), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.62}
    )

    # ------------------------------------------------------------------
    # Panel A: Paired Per-Video Error Scatter (Baseline vs Depth-ROI)
    # ------------------------------------------------------------------
    lim = min(65.0, max(float(np.max(eb)), float(np.max(ed))) * 1.06)
    ax1.plot([0, lim], [0, lim], "k--", linewidth=1.1, alpha=0.65, label="No change (y = x)")
    ax1.fill_between([0, lim], [0, max(0, lim - 2)], [2, lim + 2], color="#9CA3AF", alpha=0.14, label="±2 RPM band")

    ax1.scatter(
        eb[~low_sqi], ed[~low_sqi],
        s=26, alpha=0.58, color="#3B82F6", edgecolors="white", linewidths=0.35,
        label=f"Clean scenes (SQI ≥ {sqi_thr:.2f}, n={int(np.sum(~low_sqi))})",
    )
    ax1.scatter(
        eb[low_sqi], ed[low_sqi],
        s=36, alpha=0.82, color="#DC2626", marker="^", edgecolors="#7F1D1D", linewidths=0.45,
        label=f"Difficult scenes (SQI < {sqi_thr:.2f}, n={int(np.sum(low_sqi))})",
    )

    n_rescued = int(np.sum((eb - ed) > 2.0))
    n_worsened = int(np.sum((ed - eb) > 2.0))
    ax1.text(
        0.97, 0.05,
        f"Rescued (>2 RPM): {n_rescued} videos\n(below diagonal)",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.8, fontweight="bold",
        color="#047857", bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#10B981", lw=0.8),
    )
    ax1.text(
        0.04, 0.72,
        f"Worsened (>2 RPM): {n_worsened} videos\n(above diagonal)",
        transform=ax1.transAxes, ha="left", va="top", fontsize=8.6,
        color="#991B1B", bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#F87171", lw=0.8),
    )

    # Annotate top 2 biggest rescues with non-overlapping offsets
    rescue_idx = np.argsort(eb - ed)[::-1][:2]
    offsets_ann = [(26.0, 11.5), (36.0, 14.5)]
    for k_r, r_i in enumerate(rescue_idx):
        if (eb[r_i] - ed[r_i]) > 8.0:
            cid = int(df["child_id"].iloc[r_i])
            tx, ty = offsets_ann[k_r]
            ax1.annotate(
                f"ID-{cid}",
                xy=(eb[r_i], ed[r_i]),
                xytext=(tx, ty),
                fontsize=8.2, fontweight="bold", color="#065F46",
                arrowprops=dict(arrowstyle="->", color="#065F46", lw=0.9),
            )

    ax1.set_xlim(-0.8, lim)
    ax1.set_ylim(-0.8, lim)
    ax1.set_xlabel("Baseline Dual-IIR |Error| (RPM)")
    ax1.set_ylabel("Depth-ROI ∩ Dual-IIR |Error| (RPM)")
    ax1.set_title(f"A. Paired Per-Video Absolute Error (N = {len(df)})", pad=10, loc="left")
    ax1.grid(True, linestyle="--", alpha=0.30)
    ax1.legend(loc="upper left", fontsize=8.2)

    # ------------------------------------------------------------------
    # Panel B: Forest Plot of Paired ΔMAE (95% Bootstrap CI)
    # ------------------------------------------------------------------
    # Ensure fallback column exists
    fb_win = np.where(low_sqi, df["dep_win"].values, df["base_win"].values)
    fb_hyb = np.where(low_sqi, df["dep_evm"].values, df["base_win"].values)

    forest_specs = [
        (f"Always-On Pure EVM (N={len(df)})", np.abs(df["base_evm"].values - gt), np.abs(df["dep_evm"].values - gt), "#0F766E"),
        (f"Always-On Windowed (N={len(df)})", eb, ed, "#1D4ED8"),
        (f"SQI Fallback τ={sqi_thr:.2f} Win (N={len(df)})", eb, np.abs(fb_win - gt), "#7C3AED"),
        (f"SQI Fallback τ={sqi_thr:.2f} Hybrid (N={len(df)})", eb, np.abs(fb_hyb - gt), "#9333EA"),
        (None, None, None, None),  # divider
        (f"Difficult: SQI < {sqi_thr:.2f} (n={int(np.sum(low_sqi))})", eb[low_sqi], ed[low_sqi], "#DC2626"),
        (f"Clean: SQI ≥ {sqi_thr:.2f} (n={int(np.sum(~low_sqi))})", eb[~low_sqi], ed[~low_sqi], "#2563EB"),
        (None, None, None, None),  # divider
        (f"Age 0–11 mo (n={int((df['age_months']<12).sum())})", eb[df["age_months"].values < 12], ed[df["age_months"].values < 12], "#059669"),
        (f"Age 12–23 mo (n={int(((df['age_months']>=12)&(df['age_months']<24)).sum())})", eb[(df["age_months"].values >= 12) & (df["age_months"].values < 24)], ed[(df["age_months"].values >= 12) & (df["age_months"].values < 24)], "#059669"),
        (f"Age 24–59 mo (n={int((df['age_months']>=24).sum())})", eb[df["age_months"].values >= 24], ed[df["age_months"].values >= 24], "#059669"),
    ]

    y_ticks, y_labels = [], []
    y_pos = 0
    all_lo, all_hi = [], []
    for lbl, er, en, col in forest_specs:
        if lbl is None:
            ax2.axhline(y_pos - 0.5, color="#D1D5DB", linestyle="-", linewidth=0.9)
            continue
        dm, lo, hi = boot_delta_ci(er, en)
        all_lo.append(lo)
        all_hi.append(hi)
        ax2.errorbar(
            dm, y_pos, xerr=[[dm - lo], [hi - dm]],
            fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4.0, markersize=6.5,
        )
        ax2.text(
            hi + 0.15, y_pos,
            f"{dm:+.2f} [{lo:+.2f}, {hi:+.2f}]",
            va="center", ha="left", fontsize=8.1, color="#1F2937",
        )
        y_ticks.append(y_pos)
        y_labels.append(lbl)
        y_pos += 1

    ax2.axvline(0.0, color="#111827", linestyle="--", linewidth=1.1)
    ax2.set_yticks(y_ticks)
    ax2.set_yticklabels(y_labels, fontsize=8.6)
    ax2.invert_yaxis()
    x_min = min(-1.5, min(all_lo) - 0.6)
    x_max = max(2.2, max(all_hi) + 2.6)
    ax2.set_xlim(x_min, x_max)
    ax2.set_xlabel("Paired ΔMAE (RPM) with 95% Bootstrap CI  (< 0 = Better than Baseline)")
    ax2.set_title("B. Paired Effect Size (ΔMAE) by Overall, Difficulty & Age", pad=10, loc="left")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        f"Honest Paired Evaluation: Sigmoid-Plateau Depth-ROI & SQI Fallback (Full Mendeley Dataset, N = {len(df)})",
        fontsize=12.8, fontweight="bold", y=1.01,
    )
    os.makedirs(FIGURES_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES_DIR, f"fig15a_paired_error_and_forest.{ext}"), bbox_inches="tight")
    plt.close(fig)


def make_fig15b(df: pd.DataFrame, sqi_thr: float = 0.45) -> None:
    gt = df["gt_rpm"].values
    eb = np.abs(df["base_win"].values - gt)
    ed = np.abs(df["dep_win"].values - gt)
    ed_evm = np.abs(df["dep_evm"].values - gt)
    sqis = df["base_sqi"].values

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.30}
    )

    # ------------------------------------------------------------------
    # Panel A: SQI Threshold Operating Curve (MAE vs % Videos Using GPU Depth)
    # ------------------------------------------------------------------
    taus = np.linspace(0.0, 1.0, 41)
    mae_fb_win, mae_fb_hyb, pct_gpu = [], [], []
    for t in taus:
        use_d = sqis < t
        mae_fb_win.append(float(np.mean(np.where(use_d, ed, eb))))
        mae_fb_hyb.append(float(np.mean(np.where(use_d, ed_evm, eb))))
        pct_gpu.append(float(100.0 * np.mean(use_d)))

    ax1_r = ax1.twinx()
    l1, = ax1.plot(taus, mae_fb_win, color="#1D4ED8", linewidth=2.3, label="SQI Fallback (Windowed Depth-ROI)")
    l2, = ax1.plot(taus, mae_fb_hyb, color="#059669", linewidth=2.0, linestyle="--", label="SQI Fallback (Hybrid: Pure EVM Depth-ROI)")
    l3, = ax1_r.plot(taus, pct_gpu, color="#D97706", linewidth=1.9, linestyle=":", label="% Videos Invoking GPU Depth")
    ax1.axvline(sqi_thr, color="#6B7280", linestyle="-.", linewidth=1.1, label=f"Operating point τ = {sqi_thr:.2f}")

    ax1.set_xlabel("Baseline SQI Threshold τ (Depth invoked when SQI < τ)")
    ax1.set_ylabel("Overall MAE (RPM)", color="#1D4ED8")
    ax1_r.set_ylabel("Videos Invoking GPU Depth (%)", color="#D97706")
    ax1_r.set_ylim(0, 105)
    ax1_r.spines["top"].set_visible(False)
    ax1.set_title("A. SQI-Triggered Depth Fallback Operating Curve", pad=10, loc="left")
    ax1.grid(True, linestyle="--", alpha=0.35)
    lines = [l1, l2, l3]
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.3)

    # ------------------------------------------------------------------
    # Panel B: Clean vs. Difficult Scene MAE (with 95% Bootstrap CIs)
    # ------------------------------------------------------------------
    low = sqis < sqi_thr
    high = ~low
    fb_win = np.where(low, ed, eb)

    groups = [f"Difficult Scenes\n(SQI < {sqi_thr:.2f}, n={int(np.sum(low))})", f"Clean Scenes\n(SQI ≥ {sqi_thr:.2f}, n={int(np.sum(high))})"]
    x = np.arange(2)
    w = 0.25

    specs = [
        ("Baseline Dual-IIR", [eb[low], eb[high]], "#3B82F6"),
        ("Always-On Depth-ROI", [ed[low], ed[high]], "#10B981"),
        (f"SQI Fallback (τ={sqi_thr:.2f})", [fb_win[low], fb_win[high]], "#7C3AED"),
    ]
    for k, (lbl, arrs, col) in enumerate(specs):
        means, err_lo, err_hi = [], [], []
        for a in arrs:
            m, lo, hi = boot_mean_ci(a)
            means.append(m)
            err_lo.append(m - lo)
            err_hi.append(hi - m)
        pos = x + (k - 1) * w
        bars = ax2.bar(pos, means, width=w * 0.9, color=col, alpha=0.88, edgecolor="#1F2937", linewidth=0.6, label=lbl)
        ax2.errorbar(pos, means, yerr=[err_lo, err_hi], fmt="none", ecolor="#111827", elinewidth=1.4, capsize=3.5)
        for b, m, hi_e in zip(bars, means, err_hi):
            ax2.text(b.get_x() + b.get_width() / 2, m + hi_e + 0.25, f"{m:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=9.2)
    ax2.set_ylabel("MAE (RPM) with 95% Bootstrap CI")
    ax2.set_ylim(0, max(float(np.mean(eb[low])) * 1.45, 10.0))
    ax2.set_title("B. Scene-Difficulty Breakdown (Clean vs. Difficult)", pad=10, loc="left")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.suptitle(
        f"SQI-Triggered Depth Fallback: Compute Efficiency & Scene-Difficulty Analysis (N = {len(df)})",
        fontsize=12.6, fontweight="bold", y=1.01,
    )
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES_DIR, f"fig15b_sqi_fallback_operating_curve.{ext}"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    df = pd.read_csv(CSV_PATH)
    make_fig15a(df, sqi_thr=0.45)
    make_fig15b(df, sqi_thr=0.45)
    print("Saved:")
    print(f"  {os.path.join(FIGURES_DIR, 'fig15a_paired_error_and_forest.png')}")
    print(f"  {os.path.join(FIGURES_DIR, 'fig15b_sqi_fallback_operating_curve.png')}")


if __name__ == "__main__":
    main()
