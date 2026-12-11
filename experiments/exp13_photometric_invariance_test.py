"""
Experiment 13: A/B Test of Log-Intensity Photometric Invariance on the 25 Worst
(Luminosity-Spike Prone) + 25 Best Performers from the Mendeley Dataset.

Compares photometric_norm=False vs photometric_norm=True across:
  - Selective Signed EVM (PCA)
  - Selective Fused (f + 2f)
  - Windowed SNR-Median (f + 2f)

Outputs:
  - experiments/results/photometric_invariance_ab.csv
  - experiments/figures/fig15_photometric_invariance_ab.png / .pdf
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import os
import time
from typing import Dict, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from sttensor.benchmarks import setup_publication_style
from sttensor.respiratory import SelectiveRespiratoryConfig, SelectiveRespiratoryEstimator


def _eval_ab(task: Tuple[int, str, float, str]) -> Dict[str, object]:
    child_id, group, gt_rpm, video_path = task
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    max_frames = int(round(fps * 60.0))

    est_off = SelectiveRespiratoryEstimator(
        SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0, photometric_norm=False)
    )
    est_on = SelectiveRespiratoryEstimator(
        SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0, photometric_norm=True)
    )

    n = 0
    while n < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        est_off.process_frame(frame)
        est_on.process_frame(frame)
        n += 1
    cap.release()

    r_off = est_off.estimate_rr()
    r_on = est_on.estimate_rr()

    return {
        "child_id": child_id,
        "group": group,
        "gt_rpm": gt_rpm,
        "off_evm": r_off["rr_evm_rpm"],
        "on_evm": r_on["rr_evm_rpm"],
        "off_fused": r_off["rr_fused_rpm"],
        "on_fused": r_on["rr_fused_rpm"],
        "off_win": r_off["rr_windowed_rpm"],
        "on_win": r_on["rr_windowed_rpm"],
    }


def main() -> None:
    setup_publication_style()
    luma_df = pd.read_csv(os.path.join("experiments", "results", "luminosity_analysis.csv"))
    mp4s = glob.glob(os.path.join("data", "mendeley_72dd3rkttf", "**", "*.mp4"), recursive=True)
    # Map by child_id folder name (ID-XXXX)
    vmap = {}
    for p in mp4s:
        parent = os.path.basename(os.path.dirname(p))
        if parent.startswith("ID-"):
            vmap[int(parent.split("-")[1])] = p

    tasks = [
        (int(r["child_id"]), str(r["group"]), float(r["gt_rpm"]), vmap[int(r["child_id"])])
        for _, r in luma_df.iterrows()
        if int(r["child_id"]) in vmap
    ]

    print(f"Running Photometric Log-Norm A/B test on {len(tasks)} videos (25 bad + 25 good)...", flush=True)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        futs = [pool.submit(_eval_ab, t) for t in tasks]
        for done, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if done % 10 == 0 or done == len(tasks):
                print(f"  Completed {done}/{len(tasks)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join("experiments", "results", "photometric_invariance_ab.csv"), index=False)

    print("\n=== Photometric Log-Intensity Normalization A/B Results ===")
    for grp_name, sub in [
        ("Bad Performers (n=25)", df[df["group"].str.startswith("Bad")]),
        ("Good Performers (n=25)", df[df["group"].str.startswith("Good")]),
        ("Combined (n=50)", df),
    ]:
        gt = sub["gt_rpm"].values
        print(f"\n--- {grp_name} ---")
        for label, c_off, c_on in [
            ("Signed EVM (PCA)", "off_evm", "on_evm"),
            ("Fused (f + 2f)", "off_fused", "on_fused"),
            ("Windowed SNR-Median", "off_win", "on_win"),
        ]:
            e_off = np.abs(sub[c_off].values - gt)
            e_on = np.abs(sub[c_on].values - gt)
            w5_off = 100.0 * np.mean(e_off <= 5.0)
            w5_on = 100.0 * np.mean(e_on <= 5.0)
            _, p_w = stats.wilcoxon(e_off, e_on) if np.any(e_off != e_on) else (0.0, 1.0)
            print(
                f"  {label:20s} | OFF: MAE={np.mean(e_off):5.2f}, Med={np.median(e_off):4.2f}, <=5={w5_off:5.1f}% "
                f"| ON (Log-Norm): MAE={np.mean(e_on):5.2f}, Med={np.median(e_on):4.2f}, <=5={w5_on:5.1f}% "
                f"| delta={np.mean(e_on)-np.mean(e_off):+5.2f} (p={p_w:.4f})"
            )

    # Save before/after figure on the 25 bad performers
    bad = df[df["group"].str.startswith("Bad")].copy()
    bad["err_off"] = np.abs(bad["off_win"] - bad["gt_rpm"])
    bad["err_on"] = np.abs(bad["on_win"] - bad["gt_rpm"])
    bad = bad.sort_values("err_off", ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: Summary bar chart on Bad Performers
    ax = axes[0]
    gt_b = bad["gt_rpm"].values
    labels = ["Signed EVM", "Fused (f+2f)", "Windowed\nSNR-Median"]
    m_off = [np.mean(np.abs(bad[c].values - gt_b)) for c in ["off_evm", "off_fused", "off_win"]]
    m_on = [np.mean(np.abs(bad[c].values - gt_b)) for c in ["on_evm", "on_fused", "on_win"]]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, m_off, w, color="#b0bec5", edgecolor="black", linewidth=0.6, label="Standard Linear Intensity")
    b2 = ax.bar(x + w / 2, m_on, w, color="#1b5e20", edgecolor="black", linewidth=0.6, label="Log-Intensity Photometric Norm")
    for bar, v in zip(b1, m_off):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    for bar, v in zip(b2, m_on):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("MAE on 25 Luminosity-Spike Videos (RPM)")
    ax.set_title("A. Impact of Log-Intensity Norm on Bad Performers", fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel B: Per-video error change (Windowed SNR-Median OFF vs ON)
    ax = axes[1]
    y = np.arange(len(bad))
    for i, r in bad.iterrows():
        col = "#2e7d32" if r["err_on"] < r["err_off"] else "#c62828"
        ax.plot([r["err_off"], r["err_on"]], [i, i], color=col, linewidth=1.6, alpha=0.8)
    ax.scatter(bad["err_off"], y, color="#78909c", s=28, label="Linear Intensity (OFF)", zorder=4)
    ax.scatter(bad["err_on"], y, color="#1b5e20", s=34, marker="^", label="Log-Intensity Norm (ON)", zorder=5)
    ax.axvline(5.0, color="black", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_yticks(y[::2])
    ax.set_yticklabels([f"ID-{int(c)}" for c in bad["child_id"].iloc[::2]], fontsize=7.5)
    ax.set_xlabel("Absolute RR Error (RPM)")
    ax.set_title("B. Per-Video Error Shift (Green = Improved, Red = Worse)", fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5, loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    plt.tight_layout()
    out_png = os.path.join("experiments", "figures", "fig15_photometric_invariance_ab.png")
    out_pdf = os.path.join("experiments", "figures", "fig15_photometric_invariance_ab.pdf")
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"\nSaved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
