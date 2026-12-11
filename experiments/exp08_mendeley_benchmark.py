"""
Experiment 08: Clinical Benchmark on Mendeley Pediatric Respiratory Dataset (DOI: 10.17632/72dd3rkttf.2).

Compares respiratory rate (RR) estimation accuracy and computational cost across:
  1. raw_diff          : Full-frame/resized raw temporal difference |I_t - I_{t-1}| + Welch PSD
  2. legacy_eulerian   : Legacy EulerianEngine (Dual-IIR + static Sobel coherence + unsigned mean)
  3. lambda1_2f        : Selective-zone spatio-temporal tensor lambda1 shift (2f harmonic -> f)
  4. selective_fused   : Improved SelectiveRespiratoryEstimator (coarse-to-fine ST gating +
                         signed gradient-projected Eulerian + lambda1 f/2f harmonic fusion)
  5. selective_goertzel: Streaming online DampedGoertzelBank on the selective-zone signal

Usage:
    python experiments/exp08_mendeley_benchmark.py --limit 24
    python experiments/exp08_mendeley_benchmark.py --limit 0   # run all 332 videos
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
from scipy.signal import butter, sosfiltfilt, welch

from sttensor.eulerian import EulerianConfig, EulerianEngine
from sttensor.respiratory import (
    SelectiveRespiratoryConfig,
    SelectiveRespiratoryEstimator,
)


def find_mendeley_dataset(data_root: str) -> Tuple[str, Dict[str, str]]:
    """Locate the .dta metadata file and map video stems to .mp4 paths."""
    dtas = glob.glob(os.path.join(data_root, "**", "*.dta"), recursive=True)
    if not dtas:
        raise FileNotFoundError(f"No .dta metadata file found under {data_root}")
    mp4s = glob.glob(os.path.join(data_root, "**", "*.mp4"), recursive=True)
    if not mp4s:
        raise FileNotFoundError(f"No .mp4 video files found under {data_root}")

    video_map: Dict[str, str] = {}
    for p in mp4s:
        stem = os.path.splitext(os.path.basename(p))[0]
        video_map[stem] = p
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


def evaluate_video(
    video_path: str,
    max_seconds: float = 60.0,
    min_rpm: float = 14.0,
    max_rpm: float = 100.0,
) -> Dict[str, float]:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0:
        fps = 25.0
    max_frames = int(round(fps * max_seconds))

    # Instantiate estimators
    legacy_engine = EulerianEngine(width=240, height=135)
    legacy_cfg = EulerianConfig()

    sel_est = SelectiveRespiratoryEstimator(
        SelectiveRespiratoryConfig(fps=fps, min_rpm=min_rpm, max_rpm=max_rpm)
    )

    raw_diff_trace: List[float] = []
    legacy_trace: List[float] = []

    prev_small: np.ndarray = None  # type: ignore[assignment]
    t_raw = 0.0
    t_legacy = 0.0
    t_selective = 0.0
    n_frames = 0

    while n_frames < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Baseline raw temporal difference (resized to 240x135 for fair comparison)
        t0 = time.perf_counter()
        small = cv2.resize(frame, (240, 135), interpolation=cv2.INTER_AREA)
        gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev_small is not None:
            raw_diff_trace.append(float(np.mean(np.abs(gray_s - prev_small))))
        prev_small = gray_s
        t_raw += time.perf_counter() - t0

        # 2. Legacy EulerianEngine (on resized 240x135)
        t0 = time.perf_counter()
        _, _, _, m_scalar, _, _ = legacy_engine.process(small, legacy_cfg)
        legacy_trace.append(m_scalar)
        t_legacy += time.perf_counter() - t0

        # 3. Improved SelectiveRespiratoryEstimator (operates directly on full 1280x720 frame!)
        t0 = time.perf_counter()
        sel_est.process_frame(frame)
        t_selective += time.perf_counter() - t0

        n_frames += 1

    cap.release()

    t0 = time.perf_counter()
    rr_raw = estimate_psd_peak_rpm(np.array(raw_diff_trace), fps, min_rpm, max_rpm)
    t_raw += time.perf_counter() - t0

    t0 = time.perf_counter()
    rr_legacy = estimate_psd_peak_rpm(np.array(legacy_trace[1:]), fps, min_rpm, max_rpm)
    t_legacy += time.perf_counter() - t0

    t0 = time.perf_counter()
    sel_res = sel_est.estimate_rr()
    t_selective += time.perf_counter() - t0

    denom = max(n_frames, 1)
    return {
        "n_frames": n_frames,
        "fps": fps,
        "rr_raw_diff": rr_raw,
        "rr_legacy_eulerian": rr_legacy,
        "rr_evm_signed": sel_res["rr_evm_rpm"],
        "rr_lambda1_2f": sel_res["rr_lambda1_half_rpm"],
        "rr_selective_fused": sel_res["rr_fused_rpm"],
        "rr_selective_goertzel": sel_res["rr_online_goertzel_rpm"],
        "snr_fused": sel_res["snr"],
        "ms_per_frame_raw": 1000.0 * t_raw / denom,
        "ms_per_frame_legacy": 1000.0 * t_legacy / denom,
        "ms_per_frame_selective": 1000.0 * t_selective / denom,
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


def _evaluate_row(task: Tuple[int, int, str, str, float, float, str, float]) -> Dict[str, object]:
    idx, child_id, filename, facility, age_months, gt_rpm, video_path, max_seconds = task
    cv2.setNumThreads(1)
    res = evaluate_video(video_path, max_seconds=max_seconds)
    return {
        "_idx": idx,
        "child_id": child_id,
        "filename": filename,
        "facility": facility,
        "age_months": age_months,
        "gt_rpm": gt_rpm,
        **res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark sttensor on Mendeley pediatric RR dataset.")
    parser.add_argument(
        "--data-root",
        default=os.path.join("data", "mendeley_72dd3rkttf"),
        help="Path to extracted Mendeley dataset directory.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=24,
        help="Number of stratified videos to evaluate (0 = all 332 videos).",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=60.0,
        help="Max seconds per video to process.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Number of parallel worker processes (default: min(8, cpu_count)).",
    )
    args = parser.parse_args()

    dta_path, video_map = find_mendeley_dataset(args.data_root)
    meta = pd.read_stata(dta_path)
    meta["video_path"] = meta["filename"].astype(str).map(video_map)
    meta = meta.dropna(subset=["video_path", "respiratory_rate"]).reset_index(drop=True)

    # Stratified sample across respiratory rate quantiles when limit > 0
    if args.limit > 0 and args.limit < len(meta):
        meta_sorted = meta.sort_values("respiratory_rate").reset_index(drop=True)
        idx = np.linspace(0, len(meta_sorted) - 1, args.limit, dtype=int)
        subset = meta_sorted.iloc[idx].reset_index(drop=True)
    else:
        subset = meta

    n_workers = max(1, min(args.workers, len(subset)))
    print(
        f"Evaluating {len(subset)} videos from Mendeley dataset "
        f"(GT RR range: {subset['respiratory_rate'].min():.1f} - {subset['respiratory_rate'].max():.1f} RPM, "
        f"workers={n_workers})...",
        flush=True,
    )

    os.makedirs(os.path.join("experiments", "results"), exist_ok=True)
    csv_path = os.path.join("experiments", "results", "mendeley_benchmark.csv")

    tasks = [
        (
            int(i),
            int(row["child_id"]),
            str(row["filename"]),
            str(row["facility_code"]),
            float(row["age"]),
            float(row["respiratory_rate"]),
            str(row["video_path"]),
            float(args.max_seconds),
        )
        for i, row in subset.iterrows()
    ]

    records = []
    t_start = time.perf_counter()

    if n_workers == 1:
        for done, task in enumerate(tasks, 1):
            rec = _evaluate_row(task)
            records.append(rec)
            print(
                f"[{done:03d}/{len(subset)}] ID-{rec['child_id']} GT={rec['gt_rpm']:5.1f} | "
                f"Raw={rec['rr_raw_diff']:5.1f} | LegacyEVM={rec['rr_legacy_eulerian']:5.1f} | "
                f"SignedEVM={rec['rr_evm_signed']:5.1f} | Lam1(2f)={rec['rr_lambda1_2f']:5.1f} | "
                f"Fused={rec['rr_selective_fused']:5.1f} | Goertzel={rec['rr_selective_goertzel']:5.1f} "
                f"({rec['ms_per_frame_selective']:.2f} ms/frame)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_evaluate_row, t) for t in tasks]
            for done, fut in enumerate(as_completed(futures), 1):
                rec = fut.result()
                records.append(rec)
                if done % 10 == 0 or done == len(subset) or done <= 5:
                    elapsed = time.perf_counter() - t_start
                    rate = done / max(elapsed, 1e-6)
                    eta = (len(subset) - done) / max(rate, 1e-6)
                    print(
                        f"[{done:03d}/{len(subset)}] ID-{rec['child_id']} GT={rec['gt_rpm']:5.1f} | "
                        f"SignedEVM={rec['rr_evm_signed']:5.1f} | Fused={rec['rr_selective_fused']:5.1f} | "
                        f"Lam1(2f)={rec['rr_lambda1_2f']:5.1f} | Goertzel={rec['rr_selective_goertzel']:5.1f} "
                        f"| elapsed={elapsed:.0f}s ETA={eta:.0f}s",
                        flush=True,
                    )
                if done % 25 == 0:
                    pd.DataFrame(sorted(records, key=lambda r: r["_idx"])).drop(columns=["_idx"]).to_csv(
                        csv_path, index=False
                    )

    out_df = pd.DataFrame(sorted(records, key=lambda r: r["_idx"])).drop(columns=["_idx"])
    out_df.to_csv(csv_path, index=False)

    methods = [
        ("Raw Temporal Diff (|I_t - I_{t-1}|)", "rr_raw_diff"),
        ("Legacy EulerianEngine (Dual-IIR)", "rr_legacy_eulerian"),
        ("Selective Signed EVM (PCA)", "rr_evm_signed"),
        ("Selective Eigenvalue lambda1 (2f->f)", "rr_lambda1_2f"),
        ("Selective Fused (EVM + lambda1 f/2f)", "rr_selective_fused"),
        ("Selective Online DampedGoertzel", "rr_selective_goertzel"),
    ]
    summary = summarize_metrics(out_df, methods)
    summary_path = os.path.join("experiments", "results", "mendeley_summary.csv")
    summary.to_csv(summary_path, index=False)

    print("\n=== Mendeley Pediatric RR Benchmark Summary ===")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(
        f"\nMean runtime (ms/frame): "
        f"raw={out_df['ms_per_frame_raw'].mean():.2f}, "
        f"legacy_evm={out_df['ms_per_frame_legacy'].mean():.2f}, "
        f"selective_st={out_df['ms_per_frame_selective'].mean():.2f} "
        f"(~{1000.0 / max(out_df['ms_per_frame_selective'].mean(), 1e-3):.0f} FPS)"
    )
    print(f"Saved per-video results to {csv_path}")


if __name__ == "__main__":
    main()
