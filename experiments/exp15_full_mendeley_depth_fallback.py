"""
Experiment 15: Full N = 332 Mendeley Clinical Benchmark of Sigmoid-Plateau
Depth-ROI Gating & SQI-Triggered Depth Fallback on Directional EVM.

Evaluates every video in the Mendeley Pediatric Respiratory Dataset
(DOI: 10.17632/72dd3rkttf.2, N = 332) comparing:
  1. Baseline Dual-IIR Directional EVM (Pure 4x4 & Windowed f+2f)
  2. Always-On Sigmoid-Plateau Depth-ROI ∩ Dual-IIR (Pure 4x4 & Windowed f+2f)
  3. SQI-Triggered Depth Fallback (invokes Depth Anything V2 ONLY when
     baseline SQI < threshold, keeping 0 ms NN overhead on clean videos)

Uses background video-decoding prefetch + batched FP16 GPU Depth Anything V2
(vits, 392x392, spatial ROI stride 1/12 ~2.1 Hz) with automatic CSV checkpointing
and resume support.

Outputs:
  - experiments/results/exp15_full_mendeley_depth_fallback.csv
  - experiments/results/exp15_full_mendeley_report.md
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from sttensor.respiratory import (
    SelectiveRespiratoryConfig,
    SelectiveRespiratoryEstimator,
)
from sttensor.depth_roi import (
    build_plateau_depth_roi,
    compute_roi_depth_overlap,
)


class FastDepthExtractor:
    """Batched FP16 GPU Depth Anything V2 (vits) spatial ROI extractor."""

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: Optional[str] = None,
        batch_size: int = 32,
        input_size: int = 392,
    ):
        from transformers import AutoModelForDepthEstimation

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = int(batch_size)
        self.input_size = int(input_size)

        print(f"[INFO] Loading {model_id} on {self.device} (input={self.input_size})...", flush=True)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.inference_mode()
    def infer_batch(self, frames_bgr: List[np.ndarray], target_hw: Tuple[int, int]) -> List[np.ndarray]:
        th, tw = target_hw
        ds = self.input_size
        out_maps: List[np.ndarray] = []
        for i in range(0, len(frames_bgr), self.batch_size):
            batch = frames_bgr[i : i + self.batch_size]
            arr = np.stack([f[:, :, ::-1] for f in batch], axis=0)
            t = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device, non_blocking=True)
            t = t.permute(0, 3, 1, 2).float().div_(255.0)
            t = torch.nn.functional.interpolate(t, size=(ds, ds), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
            pixel_values = (t - self._mean) / self._std
            if self.device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pred = self.model(pixel_values=pixel_values).predicted_depth
            else:
                pred = self.model(pixel_values=pixel_values).predicted_depth
            pred_r = torch.nn.functional.interpolate(
                pred.unsqueeze(1).float(), size=(th, tw), mode="bilinear", align_corners=False
            ).squeeze(1)
            pred_np = pred_r.cpu().numpy().astype(np.float32)
            for j in range(pred_np.shape[0]):
                out_maps.append(pred_np[j])
        return out_maps


def decode_video_task(
    video_path: str, max_seconds: float, nn_step: int, proc_width: int
) -> Tuple[List[np.ndarray], List[np.ndarray], float, int, int]:
    """Decode one video in a worker thread into grayscale EVM frames + sampled RGB frames."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0:
        fps = 25.0
    max_frames = int(round(fps * max_seconds))

    gray_frames: List[np.ndarray] = []
    sampled_bgr: List[np.ndarray] = []
    th, tw = 0, 0
    nn_scale, nn_w, nn_h = 1.0, 0, 0

    idx = 0
    while idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if idx == 0:
            h0, w0 = frame.shape[:2]
            if w0 <= proc_width:
                th, tw = h0, w0
            else:
                tw = proc_width
                th = max(16, int(round(h0 * (proc_width / float(w0)))))
            nn_scale = min(1.0, 448.0 / float(max(h0, w0)))
            nn_w = max(64, int(round(w0 * nn_scale)))
            nn_h = max(64, int(round(h0 * nn_scale)))

        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if frame.shape[1] > proc_width:
            gray_s = cv2.resize(gray_full, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
        else:
            gray_s = gray_full.astype(np.float32)
        gray_frames.append(gray_s)

        if idx % nn_step == 0:
            if nn_scale < 1.0:
                sampled_bgr.append(cv2.resize(frame, (nn_w, nn_h), interpolation=cv2.INTER_AREA))
            else:
                sampled_bgr.append(frame)
        idx += 1
    cap.release()
    return gray_frames, sampled_bgr, float(fps), th, tw


def bootstrap_delta_ci(
    err_ref: np.ndarray, err_new: np.ndarray, n_boot: int = 5000, seed: int = 42
) -> Tuple[float, float, float, float]:
    """Return (delta_mae, ci_lo, ci_hi, wilcoxon_p) where delta < 0 means improvement."""
    diff = err_new - err_ref
    d_mean = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n < 3:
        return d_mean, d_mean, d_mean, 1.0
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    if np.allclose(diff, 0.0):
        p_val = 1.0
    else:
        _, p_val = stats.wilcoxon(err_new, err_ref)
    return d_mean, float(lo), float(hi), float(p_val)


def summarize_group(df: pd.DataFrame, col_ref: str, col_new: str, label: str) -> Dict[str, object]:
    gt = df["gt_rpm"].values
    er = np.abs(df[col_ref].values - gt)
    en = np.abs(df[col_new].values - gt)
    d_mae, ci_lo, ci_hi, p_val = bootstrap_delta_ci(er, en)
    return {
        "stratum": label,
        "n": int(len(df)),
        "mae_ref": float(np.mean(er)),
        "mae_new": float(np.mean(en)),
        "delta_mae": d_mae,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "medae_ref": float(np.median(er)),
        "medae_new": float(np.median(en)),
        "rmse_ref": float(np.sqrt(np.mean((df[col_ref].values - gt) ** 2))),
        "rmse_new": float(np.sqrt(np.mean((df[col_new].values - gt) ** 2))),
        "w5_ref_pct": float(100.0 * np.mean(er <= 5.0)),
        "w5_new_pct": float(100.0 * np.mean(en <= 5.0)),
        "r_ref": float(np.corrcoef(gt, df[col_ref].values)[0, 1]) if len(gt) > 2 else 0.0,
        "r_new": float(np.corrcoef(gt, df[col_new].values)[0, 1]) if len(gt) > 2 else 0.0,
        "rescued_gt2_n": int(np.sum((er - en) > 2.0)),
        "worsened_gt2_n": int(np.sum((en - er) > 2.0)),
        "wilcoxon_p": p_val,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Full N=332 Mendeley Plateau Depth-ROI & SQI Fallback Benchmark.")
    parser.add_argument("--data-root", default=os.path.join(REPO_ROOT, "data", "mendeley_72dd3rkttf"))
    parser.add_argument("--limit", type=int, default=0, help="0 = all 332 videos")
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--nn-step", type=int, default=12, help="Spatial ROI depth stride (~2.1 Hz at 25 FPS)")
    parser.add_argument("--depth-size", type=int, default=392)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--proc-width", type=int, default=240)
    parser.add_argument("--resume", action="store_true", help="Resume from existing CSV")
    args = parser.parse_args()

    dtas = glob.glob(os.path.join(args.data_root, "**", "*.dta"), recursive=True)
    mp4s = glob.glob(os.path.join(args.data_root, "**", "*.mp4"), recursive=True)
    video_map = {os.path.splitext(os.path.basename(p))[0]: p for p in mp4s}

    meta = pd.read_stata(dtas[0])
    meta["video_path"] = meta["filename"].astype(str).map(video_map)
    meta = meta.dropna(subset=["video_path", "respiratory_rate"]).reset_index(drop=True)

    if args.limit > 0 and args.limit < len(meta):
        meta_s = meta.sort_values("respiratory_rate").reset_index(drop=True)
        idx = np.linspace(0, len(meta_s) - 1, args.limit, dtype=int)
        subset = meta_s.iloc[idx].reset_index(drop=True)
    else:
        subset = meta

    results_dir = os.path.join(REPO_ROOT, "experiments", "results")
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "exp15_full_mendeley_depth_fallback.csv")

    records: List[Dict[str, object]] = []
    done_ids = set()
    if args.resume and os.path.exists(csv_path):
        prev = pd.read_csv(csv_path)
        records = prev.to_dict("records")
        done_ids = set(int(x) for x in prev["child_id"].values)
        print(f"[INFO] Resuming from {csv_path}: {len(done_ids)} already completed.", flush=True)

    pending = [row for _, row in subset.iterrows() if int(row["child_id"]) not in done_ids]
    print(
        f"=== Experiment 15: Full Mendeley Plateau Depth-ROI & SQI Fallback ===\n"
        f"Total target: {len(subset)} | Pending: {len(pending)} | nn_step={args.nn_step} | depth_size={args.depth_size}",
        flush=True,
    )

    if pending:
        extractor = FastDepthExtractor(batch_size=args.batch_size, input_size=args.depth_size)
        t_start = time.perf_counter()

        with ThreadPoolExecutor(max_workers=2) as pool:
            # Prefetch queue of up to 2 videos ahead
            futures = {}
            for k in range(min(2, len(pending))):
                r = pending[k]
                futures[k] = pool.submit(
                    decode_video_task, str(r["video_path"]), args.max_seconds, args.nn_step, args.proc_width
                )

            for idx_p, row in enumerate(pending):
                if idx_p + 2 < len(pending):
                    r_next = pending[idx_p + 2]
                    futures[idx_p + 2] = pool.submit(
                        decode_video_task, str(r_next["video_path"]), args.max_seconds, args.nn_step, args.proc_width
                    )

                gray_frames, sampled_bgr, fps, th, tw = futures.pop(idx_p).result()
                n_frames = len(gray_frames)
                if n_frames < 32:
                    continue

                # 1) GPU Depth Anything V2 on sampled frames
                t_d0 = time.perf_counter()
                depth_maps = extractor.infer_batch(sampled_bgr, target_hw=(th, tw))
                t_depth = time.perf_counter() - t_d0

                # 2) Run Baseline Dual-IIR & Plateau Depth-ROI ∩ Dual-IIR
                cfg = SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0, proc_width=args.proc_width)
                est_base = SelectiveRespiratoryEstimator(cfg)
                est_dep = SelectiveRespiratoryEstimator(cfg)

                cur_w_dep, cur_bg_dep = build_plateau_depth_roi(depth_maps[0])
                overlaps: List[float] = []

                t_e0 = time.perf_counter()
                for f_i, g_frame in enumerate(gray_frames):
                    if f_i % args.nn_step == 0:
                        s_i = f_i // args.nn_step
                        if s_i < len(depth_maps):
                            cur_w_dep, cur_bg_dep = build_plateau_depth_roi(depth_maps[s_i])
                            if est_base._roi_energy_map is not None and f_i >= 25:
                                emap = est_base._roi_energy_map
                                p95 = float(np.percentile(emap, 95.0)) + 1e-6
                                w_iir = np.clip(emap / p95, 0.0, 1.0) ** 2
                                overlaps.append(compute_roi_depth_overlap(w_iir, cur_w_dep))
                    est_base.process_frame(g_frame)
                    est_dep.process_frame(g_frame, roi_gate=cur_w_dep, bg_mask_override=cur_bg_dep)
                t_evm = time.perf_counter() - t_e0

                rb = est_base.estimate_rr()
                rd = est_dep.estimate_rr()

                rec = {
                    "child_id": int(row["child_id"]),
                    "filename": str(row["filename"]),
                    "facility": str(row["facility_code"]),
                    "age_months": float(row["age"]),
                    "gt_rpm": float(row["respiratory_rate"]),
                    "n_frames": n_frames,
                    "fps": fps,
                    "base_evm": rb["rr_evm_rpm"],
                    "base_fused": rb["rr_fused_rpm"],
                    "base_win": rb["rr_windowed_rpm"],
                    "base_goertzel": rb["rr_online_goertzel_rpm"],
                    "base_snr": rb["snr"],
                    "base_sqi": rb["sqi"],
                    "dep_evm": rd["rr_evm_rpm"],
                    "dep_fused": rd["rr_fused_rpm"],
                    "dep_win": rd["rr_windowed_rpm"],
                    "dep_goertzel": rd["rr_online_goertzel_rpm"],
                    "dep_snr": rd["snr"],
                    "dep_sqi": rd["sqi"],
                    "roi_depth_overlap": float(np.mean(overlaps)) if overlaps else 1.0,
                    "ms_per_frame_depth": 1000.0 * t_depth / max(n_frames, 1),
                    "ms_per_frame_evm": 1000.0 * (t_evm / 2.0) / max(n_frames, 1),
                }
                records.append(rec)

                done_p = idx_p + 1
                if done_p <= 3 or done_p % 15 == 0 or done_p == len(pending):
                    elapsed = time.perf_counter() - t_start
                    rate = done_p / max(elapsed, 1e-6)
                    eta = (len(pending) - done_p) / max(rate, 1e-6)
                    print(
                        f"[{len(records):03d}/{len(subset)}] ID-{rec['child_id']} GT={rec['gt_rpm']:4.1f} | "
                        f"BaseWin={rec['base_win']:4.1f} DepWin={rec['dep_win']:4.1f} | "
                        f"BaseEVM={rec['base_evm']:4.1f} DepEVM={rec['dep_evm']:4.1f} | "
                        f"SQI={rec['base_sqi']:.2f} Ovl={rec['roi_depth_overlap']:.2f} | "
                        f"elapsed={elapsed:.0f}s ETA={eta:.0f}s",
                        flush=True,
                    )
                if done_p % 15 == 0:
                    pd.DataFrame(records).to_csv(csv_path, index=False)

    df = pd.DataFrame(records).sort_values("child_id").reset_index(drop=True)
    df.to_csv(csv_path, index=False)

    # ------------------------------------------------------------------
    # Comprehensive Honest Evaluation Report
    # ------------------------------------------------------------------
    gt = df["gt_rpm"].values
    ages = df["age_months"].values

    # Compute SQI-triggered fallback columns for tau = 0.35, 0.45, 0.55
    for tau in (0.35, 0.45, 0.55):
        tag = int(round(tau * 100))
        use_d = df["base_sqi"].values < tau
        df[f"fb{tag}_win"] = np.where(use_d, df["dep_win"].values, df["base_win"].values)
        df[f"fb{tag}_evm"] = np.where(use_d, df["dep_evm"].values, df["base_evm"].values)
        # Hybrid: on low SQI, use Depth-ROI pure EVM (or windowed) — test both
        df[f"fb{tag}_hybrid"] = np.where(use_d, df["dep_evm"].values, df["base_win"].values)

    df.to_csv(csv_path, index=False)

    # Build summary rows
    report_lines = [
        f"# Experiment 15: Full Mendeley Evaluation of Plateau Depth-ROI & SQI Fallback (N = {len(df)})\n",
        f"- **Depth model:** `depth-anything/Depth-Anything-V2-Small-hf` (`392×392`, FP16, stride `1/{args.nn_step}`)",
        f"- **Mean compute:** Depth Anything V2 = `{df['ms_per_frame_depth'].mean():.2f} ms/frame` (amortized) | Dual-IIR EVM = `{df['ms_per_frame_evm'].mean():.2f} ms/frame`\n",
        "## 1. Overall Comparison (N = %d) with Paired 95%% Bootstrap CIs vs. Baseline\n" % len(df),
    ]

    overall_specs = [
        ("Always-On Depth-ROI (Pure EVM vs Base EVM)", "base_evm", "dep_evm"),
        ("Always-On Depth-ROI (Windowed vs Base Win)", "base_win", "dep_win"),
        ("SQI Fallback τ=0.35 (Windowed vs Base Win)", "base_win", "fb35_win"),
        ("SQI Fallback τ=0.45 (Windowed vs Base Win)", "base_win", "fb45_win"),
        ("SQI Fallback τ=0.55 (Windowed vs Base Win)", "base_win", "fb55_win"),
        ("SQI Fallback τ=0.45 (Hybrid DepEVM on low SQI)", "base_win", "fb45_hybrid"),
    ]
    rows_ov = [summarize_group(df, a, b, lbl) for lbl, a, b in overall_specs]
    df_ov = pd.DataFrame(rows_ov)

    def to_md(dframe: pd.DataFrame) -> str:
        cols = list(dframe.columns)
        out = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, r in dframe.iterrows():
            vals = [f"{v:.3f}" if isinstance(v, (float, np.floating)) and abs(v) < 1 and "p" in c else (f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v)) for c, v in zip(cols, r)]
            out.append("| " + " | ".join(vals) + " |")
        return "\n".join(out)

    report_lines.append(to_md(df_ov) + "\n")

    # Scene-difficulty split (Low vs High Baseline SQI) & Merged Age Strata
    report_lines.append("## 2. Scene Difficulty & Merged Age Strata (Always-On Depth-ROI Windowed vs. Baseline Windowed)\n")
    strata_rows = [
        summarize_group(df[df["base_sqi"] < 0.45], "base_win", "dep_win", "Low SQI (<0.45) — Difficult"),
        summarize_group(df[df["base_sqi"] >= 0.45], "base_win", "dep_win", "High SQI (>=0.45) — Clean"),
        summarize_group(df[df["base_sqi"] < 0.45], "base_evm", "dep_evm", "Low SQI (<0.45) — Pure EVM"),
        summarize_group(df[df["base_sqi"] >= 0.45], "base_evm", "dep_evm", "High SQI (>=0.45) — Pure EVM"),
        summarize_group(df[df["age_months"] < 12.0], "base_win", "dep_win", "Age 0-11 mo (Neonate+Infant)"),
        summarize_group(df[(df["age_months"] >= 12.0) & (df["age_months"] < 24.0)], "base_win", "dep_win", "Age 12-23 mo (Toddler)"),
        summarize_group(df[df["age_months"] >= 24.0], "base_win", "dep_win", "Age 24-59 mo (Child)"),
    ]
    df_st = pd.DataFrame(strata_rows)
    report_lines.append(to_md(df_st) + "\n")

    # Trigger rates for SQI fallback
    report_lines.append("## 3. SQI Fallback Trigger Rate & Amortized GPU Cost\n")
    for tau in (0.35, 0.45, 0.55):
        frac = float(np.mean(df["base_sqi"].values < tau))
        amort_ms = frac * float(df["ms_per_frame_depth"].mean())
        report_lines.append(f"- **τ = {tau:.2f}:** triggers Depth on **{100.0*frac:.1f}%** of videos ({int(np.sum(df['base_sqi'] < tau))}/{len(df)}), amortized GPU cost = **{amort_ms:.2f} ms/frame**")

    report_path = os.path.join(results_dir, "exp15_full_mendeley_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    print("\n=== Experiment 15 Overall Summary (N = %d) ===" % len(df))
    print(df_ov[["stratum", "mae_ref", "mae_new", "delta_mae", "ci95_lo", "ci95_hi", "rescued_gt2_n", "worsened_gt2_n", "wilcoxon_p"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n=== Scene Difficulty & Merged Age Strata ===")
    print(df_st[["stratum", "n", "mae_ref", "mae_new", "delta_mae", "ci95_lo", "ci95_hi", "rescued_gt2_n", "worsened_gt2_n", "wilcoxon_p"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved:\n  CSV:    {csv_path}\n  Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
