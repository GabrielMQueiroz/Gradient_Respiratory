"""
Experiment 09: Ablation Study Testing the Asymmetric Breathing (f + 2f) Eigenvalue Hypothesis.

Tests on a stratified clinical sample from Mendeley (DOI: 10.17632/72dd3rkttf.2):
  1. Selective Signed EVM (PCA, f only)
  2. Despiked Eigenvalue lambda1 (fundamental f)
  3. Despiked Eigenvalue lambda1 (2nd harmonic 2f -> f)
  4. Fused (EVM + lambda1 2f only)
  5. Fused (EVM + lambda1 f + 2f asymmetric)
  6. Windowed SNR-Median (f + 2f across overlapping 16s windows)
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import os
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

from sttensor.respiratory import (
    SelectiveRespiratoryConfig,
    SelectiveRespiratoryEstimator,
)


def _eval_one(task: Tuple[int, int, str, float, str, float]) -> Dict[str, object]:
    idx, child_id, facility, gt_rpm, video_path, max_seconds = task
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    max_frames = int(round(fps * max_seconds))

    est = SelectiveRespiratoryEstimator(
        SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0)
    )
    n = 0
    while n < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        est.process_frame(frame)
        n += 1
    cap.release()

    res = est.estimate_rr()
    return {
        "_idx": idx,
        "child_id": child_id,
        "facility": facility,
        "gt_rpm": gt_rpm,
        **res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Test f + 2f asymmetric eigenvalue fusion hypothesis.")
    parser.add_argument("--data-root", default=os.path.join("data", "mendeley_72dd3rkttf"))
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    dtas = glob.glob(os.path.join(args.data_root, "**", "*.dta"), recursive=True)
    mp4s = glob.glob(os.path.join(args.data_root, "**", "*.mp4"), recursive=True)
    video_map = {os.path.splitext(os.path.basename(p))[0]: p for p in mp4s}

    meta = pd.read_stata(dtas[0])
    meta["video_path"] = meta["filename"].astype(str).map(video_map)
    meta = meta.dropna(subset=["video_path", "respiratory_rate"]).reset_index(drop=True)

    if args.limit > 0 and args.limit < len(meta):
        meta_sorted = meta.sort_values("respiratory_rate").reset_index(drop=True)
        idx = np.linspace(0, len(meta_sorted) - 1, args.limit, dtype=int)
        subset = meta_sorted.iloc[idx].reset_index(drop=True)
    else:
        subset = meta

    tasks = [
        (
            int(i),
            int(row["child_id"]),
            str(row["facility_code"]),
            float(row["respiratory_rate"]),
            str(row["video_path"]),
            float(args.max_seconds),
        )
        for i, row in subset.iterrows()
    ]

    print(f"Testing f + 2f hypothesis on {len(tasks)} stratified clinical videos (workers={args.workers})...", flush=True)
    t0 = time.perf_counter()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_eval_one, t) for t in tasks]
        for done, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            if done % 8 == 0 or done == len(tasks):
                print(
                    f"[{done:02d}/{len(tasks)}] ID-{rec['child_id']} GT={rec['gt_rpm']:5.1f} | "
                    f"EVM={rec['rr_evm_rpm']:5.1f} | Lam(f)={rec['rr_lambda1_f_rpm']:5.1f} | "
                    f"Lam(2f)={rec['rr_lambda1_half_rpm']:5.1f} | Fused(2f)={rec['rr_fused_2f_rpm']:5.1f} | "
                    f"Fused(f+2f)={rec['rr_fused_rpm']:5.1f} | WinMed={rec['rr_windowed_rpm']:5.1f} "
                    f"({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )

    df = pd.DataFrame(sorted(records, key=lambda r: r["_idx"])).drop(columns=["_idx"])
    os.makedirs(os.path.join("experiments", "results"), exist_ok=True)
    df.to_csv(os.path.join("experiments", "results", "f_plus_2f_ablation.csv"), index=False)

    gt = df["gt_rpm"].values
    specs = [
        ("Eigenvalue lambda1 (2f -> f only)", "rr_lambda1_half_rpm"),
        ("Eigenvalue lambda1 (fundamental f)", "rr_lambda1_f_rpm"),
        ("Selective Signed EVM (PCA, f only)", "rr_evm_rpm"),
        ("Fused (EVM + lambda1 2f only)", "rr_fused_2f_rpm"),
        ("Fused (EVM + lambda1 f + 2f)", "rr_fused_rpm"),
        ("Windowed SNR-Median (f + 2f)", "rr_windowed_rpm"),
    ]
    rows = []
    for label, col in specs:
        pred = df[col].values
        err = np.abs(pred - gt)
        rows.append(
            {
                "method": label,
                "mae_rpm": float(np.mean(err)),
                "median_ae_rpm": float(np.median(err)),
                "rmse_rpm": float(np.sqrt(np.mean((pred - gt) ** 2))),
                "within_3rpm_pct": float(100.0 * np.mean(err <= 3.0)),
                "within_5rpm_pct": float(100.0 * np.mean(err <= 5.0)),
                "pearson_r": float(np.corrcoef(gt, pred)[0, 1]),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join("experiments", "results", "f_plus_2f_summary.csv"), index=False)
    print("\n=== f + 2f Asymmetric Eigenvalue Hypothesis Ablation (N = %d) ===" % len(df))
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
