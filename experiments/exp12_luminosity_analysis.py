"""
Experiment 12: Luminosity & Auto-Exposure Spike Analysis on Worst vs. Best Performers.

Investigates whether global illumination fluctuations / camera auto-exposure spikes
correlate with high respiratory rate estimation error in the Mendeley pediatric dataset.

Outputs:
  - experiments/results/luminosity_analysis.csv
  - experiments/figures/fig14_luminosity_spike_analysis.png / .pdf
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import os
from typing import Dict, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from sttensor.benchmarks import setup_publication_style


def _analyze_luma(task: Tuple[int, str, float, float, float, str]) -> Dict[str, object]:
    child_id, group, gt_rpm, est_rpm, abs_err, video_path = task
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    means = []
    p95s = []
    n = 0
    max_frames = int(round(fps * 60.0))
    while n < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        # Downsample heavily for fast global luminosity statistics
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        means.append(float(np.mean(gray)))
        p95s.append(float(np.percentile(gray, 95)))
        n += 1
    cap.release()

    luma = np.array(means, dtype=np.float64)
    dluma = np.diff(luma)
    abs_dl = np.abs(dluma)
    mad_dl = float(np.median(abs_dl)) * 1.4826 + 1e-6

    # Luminosity spike count: sudden jumps > max(1.5 gray levels, 5 * MAD)
    spike_thresh = max(1.5, 5.0 * mad_dl)
    n_spikes = int(np.sum(abs_dl > spike_thresh))
    max_jump = float(np.max(abs_dl)) if abs_dl.size else 0.0
    p99_jump = float(np.percentile(abs_dl, 99)) if abs_dl.size else 0.0
    luma_std = float(np.std(luma))
    luma_range = float(np.max(luma) - np.min(luma))
    saturated_frac = float(np.mean(np.array(p95s) > 240.0))

    # Global luminosity AC power inside the respiratory band (0.23 - 1.67 Hz)
    luma_detrend = luma - np.mean(luma)
    freqs = np.fft.rfftfreq(len(luma_detrend), d=1.0 / fps)
    psd = np.abs(np.fft.rfft(luma_detrend)) ** 2 / max(len(luma_detrend), 1)
    resp_band = (freqs >= 0.23) & (freqs <= 1.67)
    resp_luma_power = float(np.sum(psd[resp_band])) if np.any(resp_band) else 0.0

    return {
        "child_id": child_id,
        "group": group,
        "gt_rpm": gt_rpm,
        "est_rpm": est_rpm,
        "abs_err": abs_err,
        "mean_luma": float(np.mean(luma)),
        "luma_std": luma_std,
        "luma_range": luma_range,
        "max_jump": max_jump,
        "p99_jump": p99_jump,
        "n_spikes": n_spikes,
        "saturated_frac": saturated_frac,
        "resp_luma_power": resp_luma_power,
        "_luma_trace": luma,
        "_fps": fps,
    }


def main() -> None:
    setup_publication_style()
    bench = pd.read_csv(os.path.join("experiments", "results", "mendeley_benchmark.csv"))
    bench["abs_err"] = np.abs(bench["rr_evm_signed"] - bench["gt_rpm"])

    mp4s = glob.glob(os.path.join("data", "mendeley_72dd3rkttf", "**", "*.mp4"), recursive=True)
    vmap = {os.path.splitext(os.path.basename(p))[0]: p for p in mp4s}
    bench["video_path"] = bench["filename"].astype(str).map(vmap)

    # Top 25 worst performers vs Top 25 best performers
    worst = bench.sort_values("abs_err", ascending=False).head(25).copy()
    worst["group"] = "Bad Performers (Top 25 Error)"
    best = bench.sort_values("abs_err", ascending=True).head(25).copy()
    best["group"] = "Good Performers (Top 25 Best)"
    sel = pd.concat([worst, best], ignore_index=True)

    tasks = [
        (int(r["child_id"]), str(r["group"]), float(r["gt_rpm"]), float(r["rr_evm_signed"]), float(r["abs_err"]), str(r["video_path"]))
        for _, r in sel.iterrows()
    ]

    print(f"Analyzing luminosity & spikes on {len(tasks)} videos (25 worst vs 25 best)...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        futs = [pool.submit(_analyze_luma, t) for t in tasks]
        for fut in as_completed(futs):
            results.append(fut.result())

    traces = {r["child_id"]: (r.pop("_luma_trace"), r.pop("_fps")) for r in results}
    res_df = pd.DataFrame(results).sort_values("abs_err", ascending=False).reset_index(drop=True)
    os.makedirs(os.path.join("experiments", "results"), exist_ok=True)
    res_df.to_csv(os.path.join("experiments", "results", "luminosity_analysis.csv"), index=False)

    bad = res_df[res_df["group"].str.startswith("Bad")]
    good = res_df[res_df["group"].str.startswith("Good")]

    print("\n=== Luminosity & Illumination Spike Comparison (25 Bad vs 25 Good) ===")
    metrics = [
        ("mean_luma", "Mean Brightness (0-255)"),
        ("luma_std", "Global Luminosity Std"),
        ("luma_range", "Global Luminosity Range"),
        ("max_jump", "Max Frame-to-Frame Jump"),
        ("p99_jump", "99th-Pct Frame Jump"),
        ("n_spikes", "Luminosity Spike Count"),
        ("resp_luma_power", "In-Band (0.23-1.67 Hz) Luma Power"),
    ]
    stat_rows = []
    for col, label in metrics:
        u_stat, p_val = stats.mannwhitneyu(bad[col], good[col], alternative="two-sided")
        rho, p_rho = stats.spearmanr(res_df[col], res_df["abs_err"])
        print(
            f"  {label:35s} | Bad med={bad[col].median():7.2f} (mean={bad[col].mean():7.2f}) | "
            f"Good med={good[col].median():7.2f} (mean={good[col].mean():7.2f}) | "
            f"MW p={p_val:.4f} | Spearman r={rho:+.2f} (p={p_rho:.4f})"
        )
        stat_rows.append((col, label, p_val, rho))

    # Pick the worst-performer with highest luminosity spikes as visual example
    ex_bad = bad.sort_values("n_spikes", ascending=False).iloc[0]
    ex_good = good.sort_values("n_spikes", ascending=True).iloc[0]

    # Plot 3-panel diagnostic figure
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: Max Frame-to-Frame Luminosity Jump (Bad vs Good)
    ax = axes[0]
    p_mj = [r[2] for r in stat_rows if r[0] == "max_jump"][0]
    ax.boxplot(
        [good["max_jump"].values, bad["max_jump"].values],
        tick_labels=["Good Performers\n(n=25)", "Bad Performers\n(n=25)"],
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.8),
        boxprops=dict(facecolor="#cfd8dc", edgecolor="#37474f"),
    )
    rng = np.random.default_rng(0)
    ax.scatter(1 + rng.normal(0, 0.06, len(good)), good["max_jump"], color="#2e7d32", s=22, alpha=0.75)
    ax.scatter(2 + rng.normal(0, 0.06, len(bad)), bad["max_jump"], color="#c62828", s=22, alpha=0.75)
    ax.set_ylabel("Max Frame-to-Frame Luminosity Jump (gray)")
    ax.set_title(f"A. Sudden Luminosity Jumps (MW p = {p_mj:.4f})", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel B: In-Band Luminosity Fluctuation Power vs Abs Error
    ax = axes[1]
    rho_p = [r[3] for r in stat_rows if r[0] == "resp_luma_power"][0]
    ax.scatter(good["resp_luma_power"] + 1e-2, good["abs_err"], color="#2e7d32", s=30, alpha=0.8, label="Good (n=25)")
    ax.scatter(bad["resp_luma_power"] + 1e-2, bad["abs_err"], color="#c62828", s=30, alpha=0.8, label="Bad (n=25)")
    ax.set_xscale("log")
    ax.set_xlabel("In-Band (0.23–1.67 Hz) Global Luminosity Power (log)")
    ax.set_ylabel("Absolute RR Error (RPM)")
    ax.set_title(f"B. Exposure/Lighting Flicker vs. Error (ρ = {rho_p:+.2f})", fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.3)

    # Panel C: Example Luminosity Spike Trace (Bad vs Good Video)
    ax = axes[2]
    tr_b, fps_b = traces[int(ex_bad["child_id"])]
    tr_g, fps_g = traces[int(ex_good["child_id"])]
    tb = np.arange(len(tr_b)) / fps_b
    tg = np.arange(len(tr_g)) / fps_g
    ax.plot(tb, tr_b - np.median(tr_b), color="#c62828", linewidth=1.2,
            label=f"Bad: ID-{int(ex_bad['child_id'])} (Err={ex_bad['abs_err']:.1f} RPM, spikes={int(ex_bad['n_spikes'])})")
    ax.plot(tg, tr_g - np.median(tr_g), color="#2e7d32", linewidth=1.2, alpha=0.85,
            label=f"Good: ID-{int(ex_good['child_id'])} (Err={ex_good['abs_err']:.1f} RPM, spikes={int(ex_good['n_spikes'])})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Global Mean Luminosity Shift (Δ gray)")
    ax.set_title("C. Example Global Luminosity Spikes Over 60 s", fontweight="bold")
    ax.legend(frameon=True, fontsize=7.8, loc="lower left")
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("Luminosity & Auto-Exposure Spike Diagnosis: Bad vs. Good Performers", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_png = os.path.join("experiments", "figures", "fig14_luminosity_spike_analysis.png")
    out_pdf = os.path.join("experiments", "figures", "fig14_luminosity_spike_analysis.pdf")
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"\nSaved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
