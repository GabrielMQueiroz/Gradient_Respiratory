"""
Experiment 08: Unified Clinical Benchmark on Mendeley Pediatric Respiratory Dataset
(N=332 clinical videos, DOI: 10.17632/72dd3rkttf.2).

Evaluates the unified Tier-1 SelectiveRespiratoryEstimator:
  - Linear mean-ratio photometric normalization
  - Fixed-grid soft spatial mask + respiratory-band Dual-IIR coarse gating
  - Global background camera-motion subtraction
  - 4x4 spatial cell bank + cross-spectral dominant-eigenvalue PSD
  - Harmonic-ratio-gated asymmetric (f + 2f) eigenvalue fusion + 16s SNR-weighted median
  - Truly causal dual-axis streaming DampedGoertzelBank + calibrated SQI

Reuses precomputed raw_diff and legacy_eulerian baselines from existing CSV when
available (unless --recompute-baselines is passed), and reports both 100% coverage
and SQI-gated (80% / 90% coverage) clinical accuracy.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch

from sttensor.eulerian import EulerianConfig, EulerianEngine
from sttensor.respiratory import (
    SelectiveRespiratoryConfig,
    SelectiveRespiratoryEstimator,
)


def find_mendeley_dataset(data_root: str) -> Tuple[str, Dict[str, str]]:
    dtas = glob.glob(os.path.join(data_root, "**", "*.dta"), recursive=True)
    if not dtas:
        raise FileNotFoundError(f"No .dta metadata file found under {data_root}")
    mp4s = glob.glob(os.path.join(data_root, "**", "*.mp4"), recursive=True)
    if not mp4s:
        raise FileNotFoundError(f"No .mp4 video files found under {data_root}")
    video_map = {os.path.splitext(os.path.basename(p))[0]: p for p in mp4s}
    return dtas[0], video_map


def estimate_psd_peak_rpm(
    signal: np.ndarray, fps: float, min_rpm: float = 14.0, max_rpm: float = 100.0
) -> float:
    x = np.asarray(signal, dtype=np.float64)
    if x.size < 32:
        return 0.0
    x = x - np.median(x)
    mad = float(np.median(np.abs(x))) * 1.4826 + 1e-9
    x = np.clip(x, -3.5 * mad, 3.5 * mad)

    nyq = 0.5 * fps
    lo = np.clip((min_rpm / 60.0) / nyq, 1e-4, 0.95)
    hi = np.clip((max_rpm / 60.0) / nyq, lo + 1e-4, 0.98)
    sos = butter(3, [lo, hi], btype="bandpass", output="sos")
    if x.size > 24:
        x = sosfiltfilt(sos, x)

    nperseg = min(len(x), max(64, int(fps * 20)))
    nfft = max(2048, nperseg * 4)
    freqs, psd = welch(x, fs=fps, window="hann", nperseg=nperseg, noverlap=nperseg // 2, nfft=nfft)
    band = (freqs >= min_rpm / 60.0) & (freqs <= max_rpm / 60.0)
    if not np.any(band):
        return 0.0
    return float(freqs[band][int(np.argmax(psd[band]))] * 60.0)


def _evaluate_row(
    task: Tuple[int, int, str, str, float, float, str, float, bool, Optional[float], Optional[float]]
) -> Dict[str, object]:
    (
        idx, child_id, filename, facility, age_months, gt_rpm,
        video_path, max_seconds, recompute_baselines, cached_raw, cached_legacy,
    ) = task
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0:
        fps = 25.0
    max_frames = int(round(fps * max_seconds))

    sel_est = SelectiveRespiratoryEstimator(
        SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0)
    )

    run_base = recompute_baselines or cached_raw is None or cached_legacy is None
    legacy_engine = EulerianEngine(width=240, height=135) if run_base else None
    legacy_cfg = EulerianConfig() if run_base else None
    raw_trace: List[float] = []
    leg_trace: List[float] = []
    prev_small = None

    t_sel = 0.0
    n_frames = 0
    while n_frames < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if run_base and legacy_engine is not None and legacy_cfg is not None:
            small = cv2.resize(frame, (240, 135), interpolation=cv2.INTER_AREA)
            gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev_small is not None:
                raw_trace.append(float(np.mean(np.abs(gray_s - prev_small))))
            prev_small = gray_s
            _, _, _, ms, _, _ = legacy_engine.process(small, legacy_cfg)
            leg_trace.append(ms)

        t0 = time.perf_counter()
        sel_est.process_frame(frame)
        t_sel += time.perf_counter() - t0
        n_frames += 1

    cap.release()

    t0 = time.perf_counter()
    sel_res = sel_est.estimate_rr()
    t_sel += time.perf_counter() - t0

    rr_raw = estimate_psd_peak_rpm(np.array(raw_trace), fps) if run_base else float(cached_raw)
    rr_leg = estimate_psd_peak_rpm(np.array(leg_trace[1:]), fps) if run_base else float(cached_legacy)

    return {
        "_idx": idx,
        "child_id": child_id,
        "filename": filename,
        "facility": facility,
        "age_months": age_months,
        "gt_rpm": gt_rpm,
        "n_frames": n_frames,
        "fps": fps,
        "rr_raw_diff": rr_raw,
        "rr_legacy_eulerian": rr_leg,
        "rr_evm_signed": sel_res["rr_evm_rpm"],
        "rr_lambda1_f": sel_res["rr_lambda1_f_rpm"],
        "rr_lambda1_2f": sel_res["rr_lambda1_half_rpm"],
        "rr_selective_fused": sel_res["rr_fused_rpm"],
        "rr_windowed_rpm": sel_res["rr_windowed_rpm"],
        "rr_selective_goertzel": sel_res["rr_online_goertzel_rpm"],
        "snr_fused": sel_res["snr"],
        "sqi": sel_res["sqi"],
        "ms_per_frame_selective": 1000.0 * t_sel / max(n_frames, 1),
    }


def summarize_metrics(df: pd.DataFrame, methods: List[Tuple[str, str]]) -> pd.DataFrame:
    rows = []
    gt = df["gt_rpm"].values
    for label, col in methods:
        pred = df[col].values
        err = np.abs(pred - gt)
        corr = float(np.corrcoef(gt, pred)[0, 1]) if np.std(pred) > 1e-6 else 0.0
        rows.append(
            {
                "method": label,
                "mae_rpm": float(np.mean(err)),
                "median_ae_rpm": float(np.median(err)),
                "rmse_rpm": float(np.sqrt(np.mean((pred - gt) ** 2))),
                "within_3rpm_pct": float(100.0 * np.mean(err <= 3.0)),
                "within_5rpm_pct": float(100.0 * np.mean(err <= 5.0)),
                "pearson_r": corr,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Mendeley pediatric RR benchmark.")
    parser.add_argument("--data-root", default=os.path.join("data", "mendeley_72dd3rkttf"))
    parser.add_argument("--limit", type=int, default=0, help="0 = all 332 videos")
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--recompute-baselines", action="store_true")
    args = parser.parse_args()

    dta_path, video_map = find_mendeley_dataset(args.data_root)
    meta = pd.read_stata(dta_path)
    meta["video_path"] = meta["filename"].astype(str).map(video_map)
    meta = meta.dropna(subset=["video_path", "respiratory_rate"]).reset_index(drop=True)

    # Load cached baselines if present
    csv_path = os.path.join("experiments", "results", "mendeley_benchmark.csv")
    base_map: Dict[int, Tuple[float, float]] = {}
    if not args.recompute_baselines and os.path.exists(csv_path):
        old_df = pd.read_csv(csv_path)
        if {"child_id", "rr_raw_diff", "rr_legacy_eulerian"}.issubset(old_df.columns):
            for _, r in old_df.iterrows():
                base_map[int(r["child_id"])] = (float(r["rr_raw_diff"]), float(r["rr_legacy_eulerian"]))

    if args.limit > 0 and args.limit < len(meta):
        meta_sorted = meta.sort_values("respiratory_rate").reset_index(drop=True)
        idx = np.linspace(0, len(meta_sorted) - 1, args.limit, dtype=int)
        subset = meta_sorted.iloc[idx].reset_index(drop=True)
    else:
        subset = meta

    n_workers = max(1, min(args.workers, len(subset)))
    print(
        f"Running unified Tier-1 benchmark on {len(subset)} Mendeley videos "
        f"(workers={n_workers}, cached_baselines={len(base_map)})...",
        flush=True,
    )

    tasks = []
    for i, row in subset.iterrows():
        cid = int(row["child_id"])
        c_raw, c_leg = base_map.get(cid, (None, None))
        tasks.append(
            (
                int(i), cid, str(row["filename"]), str(row["facility_code"]),
                float(row["age"]), float(row["respiratory_rate"]), str(row["video_path"]),
                float(args.max_seconds), bool(args.recompute_baselines), c_raw, c_leg,
            )
        )

    os.makedirs(os.path.join("experiments", "results"), exist_ok=True)
    records = []
    t_start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_evaluate_row, t) for t in tasks]
        for done, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            records.append(rec)
            if done % 20 == 0 or done == len(subset) or done <= 4:
                elapsed = time.perf_counter() - t_start
                eta = (len(subset) - done) / max(done / max(elapsed, 1e-6), 1e-6)
                print(
                    f"[{done:03d}/{len(subset)}] ID-{rec['child_id']} GT={rec['gt_rpm']:5.1f} | "
                    f"EVM={rec['rr_evm_signed']:5.1f} | Fused={rec['rr_selective_fused']:5.1f} | "
                    f"WinMed={rec['rr_windowed_rpm']:5.1f} | Goertzel={rec['rr_selective_goertzel']:5.1f} | "
                    f"SQI={rec['sqi']:.2f} | elapsed={elapsed:.0f}s ETA={eta:.0f}s",
                    flush=True,
                )
            if done % 30 == 0:
                pd.DataFrame(sorted(records, key=lambda r: r["_idx"])).drop(columns=["_idx"]).to_csv(
                    csv_path, index=False
                )

    out_df = pd.DataFrame(sorted(records, key=lambda r: r["_idx"])).drop(columns=["_idx"])
    out_df.to_csv(csv_path, index=False)

    methods = [
        ("Raw Temporal Diff (|I_t - I_{t-1}|)", "rr_raw_diff"),
        ("Legacy EulerianEngine (Dual-IIR)", "rr_legacy_eulerian"),
        ("Selective Eigenvalue lambda1 (2f->f)", "rr_lambda1_2f"),
        ("Causal Dual-Axis DampedGoertzel", "rr_selective_goertzel"),
        ("Selective Cross-Spectral EVM (4x4)", "rr_evm_signed"),
        ("Selective Fused (Gated f+2f)", "rr_selective_fused"),
        ("Selective Windowed SNR-Median (f+2f)", "rr_windowed_rpm"),
    ]
    summary = summarize_metrics(out_df, methods)
    summary.to_csv(os.path.join("experiments", "results", "mendeley_summary.csv"), index=False)

    print("\n=== Unified Tier-1 Mendeley Pediatric RR Benchmark (N = %d) ===" % len(out_df))
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # SQI coverage-vs-accuracy report
    print("\n=== SQI-Gated Coverage vs. Accuracy (Selective Windowed SNR-Median) ===")
    sqi_rows = []
    for cov in [100, 90, 80, 70]:
        q = 1.0 - cov / 100.0
        thr = float(out_df["sqi"].quantile(q)) if cov < 100 else -1.0
        sub = out_df[out_df["sqi"] >= thr]
        err = np.abs(sub["rr_windowed_rpm"].values - sub["gt_rpm"].values)
        diff = sub["rr_windowed_rpm"].values - sub["gt_rpm"].values
        r_val = float(np.corrcoef(sub["gt_rpm"].values, sub["rr_windowed_rpm"].values)[0, 1])
        sqi_rows.append({
            "coverage_pct": cov,
            "n_videos": int(len(sub)),
            "sqi_threshold": max(thr, 0.0),
            "mae_rpm": float(np.mean(err)),
            "median_ae_rpm": float(np.median(err)),
            "rmse_rpm": float(np.sqrt(np.mean(diff ** 2))),
            "loa_95_halfwidth": float(1.96 * np.std(diff)),
            "within_5rpm_pct": float(100.0 * np.mean(err <= 5.0)),
            "pearson_r": r_val,
        })
    sqi_df = pd.DataFrame(sqi_rows)
    sqi_df.to_csv(os.path.join("experiments", "results", "mendeley_sqi_coverage.csv"), index=False)
    print(sqi_df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nSaved results to {csv_path}")


if __name__ == "__main__":
    main()
