"""
Experiment 14: Depth-Analysis ROI & YOLO-Seg Comparison on Directional EVM
(Mendeley Pediatric Respiratory Dataset, DOI: 10.17632/72dd3rkttf.2).

Adapts the core principles of the `breathing_estimation` library:
  1. Full-frame monocular relative depth via Depth Anything V2 (ViT-Small, `vits`)
     to preserve global ViT spatial context.
  2. YOLO-seg foreground person/torso segmentation with last-valid-mask fallback.
  3. Scale- and shift-invariant ROI-vs-Global depth z-score:
       z_map(x, y) = (D(x, y) - mu_Global) / (sigma_Global + eps)
       z_score_ROI = (mu_ROI - mu_Global) / (sigma_Global + eps)
  4. Adaptive sliding-window hysteresis classifier (OUT -> IN transition counting)
     and spectral Welch PSD estimation on the depth z_score trace.

Tests whether Depth Analysis ROI and YOLO-Seg improve Directional EVM
(`SelectiveRespiratoryEstimator`) across 9 head-to-head configurations:
  1. Baseline Directional EVM (Dual-IIR Soft ROI)               [Current Tier-1]
  2. YOLO-Seg Only + Directional EVM                            [Replaces Dual-IIR]
  3. YOLO-Seg ∩ Dual-IIR + Directional EVM                      [Seg-gated]
  4. Depth-Foreground ROI Only + Directional EVM                [Replaces Dual-IIR]
  5. Depth-Foreground ROI ∩ Dual-IIR + Directional EVM          [Depth-gated]
  6. Depth + YOLO-Seg ∩ Dual-IIR + Directional EVM              [Full depth+seg gating]
  7. Depth ROI vs Global (z_score + Adaptive Hysteresis)        [breathing_estimation main]
  8. Depth ROI vs Global (z_score + Welch PSD)                  [breathing_estimation spectral]
  9. Multimodal Fusion (Depth+Seg Gated EVM + Depth z_score PSD)
"""

import argparse
import glob
import os
import sys
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.metrics import f1_score

# Ensure Gradient_Respiratory root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from sttensor.respiratory import (
    SelectiveRespiratoryConfig,
    SelectiveRespiratoryEstimator,
)


# ---------------------------------------------------------------------------
# Exact AdaptiveThresholdClassifier from breathing_estimation
# ---------------------------------------------------------------------------
class AdaptiveThresholdClassifier:
    """Exact port of AdaptiveThresholdClassifier from breathing_estimation."""

    def __init__(
        self,
        threshold_mode: str = "adaptive",
        fixed_threshold: float = 0.0,
        baseline_window_frames: int = 30,
        smooth_frames: int = 3,
        hysteresis_k: float = 0.15,
        hysteresis_abs: float = 0.0,
        higher_is_in: bool = True,
    ):
        self.threshold_mode = threshold_mode
        self.fixed_threshold = float(fixed_threshold)
        self.baseline_window_frames = max(1, int(baseline_window_frames))
        self.smooth_frames = max(1, int(smooth_frames))
        self.hysteresis_k = max(0.0, float(hysteresis_k))
        self.hysteresis_abs = abs(float(hysteresis_abs))
        self.higher_is_in = bool(higher_is_in)
        self.smooth_buf: deque = deque(maxlen=self.smooth_frames)
        self.history: deque = deque(maxlen=self.baseline_window_frames)
        self.current_state: Optional[str] = None

    def update(self, value: float) -> str:
        val = float(value)
        if self.smooth_frames > 1:
            self.smooth_buf.append(val)
            smoothed_val = float(np.mean(self.smooth_buf))
        else:
            smoothed_val = val

        if self.threshold_mode == "fixed":
            threshold_val = self.fixed_threshold
            band = self.hysteresis_abs
        else:
            self.history.append(smoothed_val)
            arr = np.asarray(self.history, dtype=np.float64)
            threshold_val = float(np.mean(arr))
            band = self.hysteresis_k * float(np.std(arr))

        upper_band = threshold_val + band
        lower_band = threshold_val - band

        if self.current_state is None:
            if self.higher_is_in:
                self.current_state = "IN" if smoothed_val >= threshold_val else "OUT"
            else:
                self.current_state = "IN" if smoothed_val <= threshold_val else "OUT"
        else:
            if self.higher_is_in:
                if self.current_state == "OUT" and smoothed_val > upper_band:
                    self.current_state = "IN"
                elif self.current_state == "IN" and smoothed_val < lower_band:
                    self.current_state = "OUT"
            else:
                if self.current_state == "OUT" and smoothed_val < lower_band:
                    self.current_state = "IN"
                elif self.current_state == "IN" and smoothed_val > upper_band:
                    self.current_state = "OUT"

        return self.current_state


def estimate_depth_adaptive_rpm(
    z_scores: np.ndarray,
    effective_fps: float,
    baseline_window_sec: float = 5.0,
    smooth_frames: int = 3,
    hysteresis_k: float = 0.15,
) -> float:
    """Count OUT -> IN transitions using breathing_estimation's adaptive hysteresis."""
    valid = z_scores[np.isfinite(z_scores)]
    if valid.size < 10 or effective_fps <= 0:
        return 0.0
    win_frames = max(3, int(round(effective_fps * baseline_window_sec)))
    clf = AdaptiveThresholdClassifier(
        threshold_mode="adaptive",
        baseline_window_frames=win_frames,
        smooth_frames=smooth_frames,
        hysteresis_k=hysteresis_k,
        higher_is_in=True,
    )
    states = np.array([1.0 if clf.update(float(v)) == "IN" else 0.0 for v in valid])
    transitions = int(np.sum((states[:-1] == 0.0) & (states[1:] == 1.0)))
    duration_sec = float(len(valid)) / effective_fps
    if duration_sec <= 0:
        return 0.0
    return float(transitions / (duration_sec / 60.0))


def estimate_signal_psd(
    sig: np.ndarray,
    fps: float,
    min_rpm: float = 14.0,
    max_rpm: float = 100.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Bandpass + Welch PSD peak on a 1D signal (e.g., depth z_score)."""
    x = np.asarray(sig, dtype=np.float64)
    # Linearly interpolate any NaNs
    nans = ~np.isfinite(x)
    if np.all(nans) or x.size < 24:
        return np.array([]), np.array([]), 0.0
    if np.any(nans):
        idx = np.arange(x.size)
        x = np.interp(idx, idx[~nans], x[~nans])

    x = x - np.median(x)
    mad = float(np.median(np.abs(x))) * 1.4826 + 1e-9
    x = np.clip(x, -3.5 * mad, 3.5 * mad)

    nyq = 0.5 * fps
    f_lo = min_rpm / 60.0
    f_hi = max_rpm / 60.0
    lo = float(np.clip(f_lo / nyq, 1e-4, 0.95))
    hi = float(np.clip(f_hi / nyq, lo + 1e-4, 0.98))
    sos = butter(3, [lo, hi], btype="bandpass", output="sos")
    if x.size > 24:
        x = sosfiltfilt(sos, x)

    nperseg = min(len(x), max(32, int(round(fps * 20.0))))
    nfft = max(2048, nperseg * 4)
    freqs, psd = welch(x, fs=fps, window="hann", nperseg=nperseg, noverlap=nperseg // 2, nfft=nfft)
    band = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(band):
        return np.array([]), np.array([]), 0.0
    fb = freqs[band]
    pb = psd[band]
    pb_n = pb / (np.max(pb) + 1e-12)
    peak_rpm = float(fb[int(np.argmax(pb_n))] * 60.0)
    return fb, pb_n, peak_rpm


def fuse_evm_and_depth_psd(
    est: SelectiveRespiratoryEstimator,
    depth_z_scores: np.ndarray,
    depth_fps: float,
    depth_weight: float = 0.5,
) -> Tuple[float, float]:
    """Fuse in-plane directional EVM spectrum with out-of-plane Depth z_score spectrum.

    Returns (fused_global_rpm, fused_windowed_rpm).
    """
    f_lo = est.cfg.min_rpm / 60.0
    f_hi = est.cfg.max_rpm / 60.0

    vx_bp = est._bandpass_and_clean(np.array(est.evm_vx_trace[1:]), f_lo, f_hi)
    vy_bp = est._bandpass_and_clean(np.array(est.evm_vy_trace[1:]), f_lo, f_hi)
    from scipy.signal import medfilt
    lam1_desp = medfilt(np.array(est.lambda1_trace[1:], dtype=np.float64), kernel_size=3)

    cell_vx_bp = None
    cell_vy_bp = None
    if est.cfg.use_cell_bank and len(est.cell_vx_traces) > 1:
        raw_cx = np.stack(est.cell_vx_traces[1:], axis=0)
        raw_cy = np.stack(est.cell_vy_traces[1:], axis=0)
        cell_vx_bp = np.column_stack(
            [est._bandpass_and_clean(raw_cx[:, c], f_lo, f_hi) for c in range(raw_cx.shape[1])]
        )
        cell_vy_bp = np.column_stack(
            [est._bandpass_and_clean(raw_cy[:, c], f_lo, f_hi) for c in range(raw_cy.shape[1])]
        )

    f_band, _, _, _, p_evm_fused = est._compute_window_spectra(
        vx_bp, vy_bp, lam1_desp, f_lo, f_hi, cell_vx_bp, cell_vy_bp
    )
    if f_band.size == 0:
        return 0.0, 0.0

    fb_d, p_depth_n, _ = estimate_signal_psd(depth_z_scores, depth_fps, est.cfg.min_rpm, est.cfg.max_rpm)
    if fb_d.size == 0:
        r_fallback = float(f_band[int(np.argmax(p_evm_fused))] * 60.0)
        return r_fallback, r_fallback

    p_depth_interp = np.interp(f_band, fb_d, p_depth_n, left=0.0, right=0.0)
    p_multi = p_evm_fused * (1.0 + depth_weight * p_depth_interp)
    rr_global = float(f_band[int(np.argmax(p_multi))] * 60.0)

    # Windowed 16s SNR-weighted median combining EVM + Depth
    win_len = int(round(est.cfg.fps * 16.0))
    step = max(1, win_len // 2)
    win_rrs: List[float] = []
    win_snrs: List[float] = []
    ratio_fps = depth_fps / max(est.cfg.fps, 1e-6)
    if len(vx_bp) >= win_len + step:
        for start in range(0, len(vx_bp) - win_len + 1, step):
            end = start + win_len
            cx_w = cell_vx_bp[start:end] if cell_vx_bp is not None else None
            cy_w = cell_vy_bp[start:end] if cell_vy_bp is not None else None
            fb_w, _, _, _, pf_w = est._compute_window_spectra(
                vx_bp[start:end], vy_bp[start:end], lam1_desp[start:end], f_lo, f_hi, cx_w, cy_w
            )
            if fb_w.size == 0:
                continue
            d_start = int(round(start * ratio_fps))
            d_end = int(round(end * ratio_fps))
            fb_dw, pd_w, _ = estimate_signal_psd(
                depth_z_scores[d_start:d_end], depth_fps, est.cfg.min_rpm, est.cfg.max_rpm
            )
            if fb_dw.size > 0:
                pd_wi = np.interp(fb_w, fb_dw, pd_w, left=0.0, right=0.0)
                pm_w = pf_w * (1.0 + depth_weight * pd_wi)
            else:
                pm_w = pf_w
            iw = int(np.argmax(pm_w))
            win_rrs.append(float(fb_w[iw] * 60.0))
            win_snrs.append(float(pm_w[iw] / (float(np.median(pm_w)) + 1e-12)))

    if win_rrs:
        order = np.argsort(win_rrs)
        s_rr = np.array(win_rrs)[order]
        s_w = np.array(win_snrs)[order]
        cum_w = np.cumsum(s_w)
        rr_win = float(s_rr[np.searchsorted(cum_w, 0.5 * cum_w[-1])])
    else:
        rr_win = rr_global

    return rr_global, rr_win


# ---------------------------------------------------------------------------
# GPU Batched Depth Anything V2 + YOLO-Seg Extractor
# ---------------------------------------------------------------------------
class DepthAndSegExtractor:
    """Batched GPU extractor for Depth Anything V2 (vits) and YOLO-seg (person)."""

    def __init__(
        self,
        depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        yolo_model_name: str = "yolo11n-seg.pt",
        device: Optional[str] = None,
        batch_size: int = 32,
        proc_width: int = 240,
        depth_input_size: int = 392,
    ):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        from ultralytics import YOLO

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = int(batch_size)
        self.proc_width = int(proc_width)
        self.depth_input_size = int(depth_input_size)

        print(f"[INFO] Loading Depth Anything V2 ({depth_model_id}) on {self.device}...", flush=True)
        self.depth_processor = AutoImageProcessor.from_pretrained(depth_model_id)
        self.depth_model = AutoModelForDepthEstimation.from_pretrained(depth_model_id)
        self.depth_model = self.depth_model.to(self.device).eval()

        # ImageNet mean/std on device for fast GPU preprocessing (exact Depth Anything V2 spec)
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)

        print(f"[INFO] Loading YOLO-seg ({yolo_model_name}) on {self.device}...", flush=True)
        self.yolo_model = YOLO(yolo_model_name)

    @torch.inference_mode()
    def extract_batch(
        self, frames_bgr: List[np.ndarray], target_hw: Tuple[int, int]
    ) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]]]:
        """Run Depth Anything V2 and YOLO-seg on a batch of BGR frames.

        Returns:
            depth_maps: list of (H, W) float32 relative disparity maps resized to target_hw.
            seg_masks:  list of (H, W) bool person masks resized to target_hw (or None if missed).
        """
        th, tw = target_hw
        depth_maps: List[np.ndarray] = []
        seg_masks: List[Optional[np.ndarray]] = []

        # 1) Depth Anything V2 batched inference on full RGB frames (GPU-vectorized resize + norm)
        # Depth Anything V2 ViT-Small uses patch_size=14 (392 = 28*14, 518 = 37*14).
        ds = self.depth_input_size
        for i in range(0, len(frames_bgr), self.batch_size):
            batch_bgr = frames_bgr[i : i + self.batch_size]
            arr = np.stack([f[:, :, ::-1] for f in batch_bgr], axis=0)  # (B, H, W, 3) uint8
            t = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device, non_blocking=True)
            t = t.permute(0, 3, 1, 2).float().div_(255.0)
            t = torch.nn.functional.interpolate(
                t, size=(ds, ds), mode="bicubic", align_corners=False
            ).clamp_(0.0, 1.0)
            pixel_values = (t - self._mean) / self._std

            if self.device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self.depth_model(pixel_values=pixel_values)
            else:
                outputs = self.depth_model(pixel_values=pixel_values)
            pred = outputs.predicted_depth  # (B, h_d, w_d)
            pred_resized = torch.nn.functional.interpolate(
                pred.unsqueeze(1).float(),
                size=(th, tw),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
            pred_np = pred_resized.cpu().numpy().astype(np.float32)
            for j in range(pred_np.shape[0]):
                depth_maps.append(pred_np[j])

        # 2) YOLO-seg batched inference (class 0 = person)
        for i in range(0, len(frames_bgr), self.batch_size):
            batch_bgr = frames_bgr[i : i + self.batch_size]
            results = self.yolo_model.predict(
                batch_bgr,
                conf=0.25,
                classes=[0],  # person
                verbose=False,
                device=self.device,
                imgsz=320,
            )
            for r in results:
                if r.boxes is None or len(r.boxes) == 0 or r.masks is None or len(r.masks.data) == 0:
                    seg_masks.append(None)
                    continue
                # Select highest-confidence person detection (same rule as breathing_estimation)
                best_idx = int(torch.argmax(r.boxes.conf).item())
                m_raw = r.masks.data[best_idx].cpu().numpy()
                m_res = cv2.resize(m_raw, (tw, th), interpolation=cv2.INTER_NEAREST)
                m_bin = m_res > 0.5
                if np.count_nonzero(m_bin) < 16:
                    seg_masks.append(None)
                else:
                    seg_masks.append(m_bin)

        return depth_maps, seg_masks


def build_depth_roi_weight(depth: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute scale- & shift-invariant depth foreground weight W_depth in [0, 1]
    and background mask (z_map < 0) from Depth Anything V2 disparity map."""
    d = depth.astype(np.float32)
    mu = float(np.mean(d))
    sd = float(np.std(d)) + 1e-6
    z_map = (d - mu) / sd
    # Positive disparity z-score = closer to camera than global frame mean
    pos = np.maximum(z_map, 0.0)
    p95 = float(np.percentile(pos, 95.0)) + 1e-6
    w_depth = np.clip(pos / p95, 0.0, 1.0)
    bg_mask = z_map < 0.0
    return w_depth.astype(np.float32), bg_mask


def compute_depth_z_score_roi_vs_global(depth: np.ndarray, roi_mask: np.ndarray) -> float:
    """Exact z_score = (mu_ROI - mu_Global) / sigma_Global from breathing_estimation."""
    if roi_mask is None or not np.any(roi_mask):
        return float("nan")
    d = depth.astype(np.float64)
    roi_mean = float(np.mean(d[roi_mask]))
    glob_mean = float(np.mean(d))
    glob_std = float(np.std(d))
    if glob_std <= 1e-8:
        return 0.0
    return float((roi_mean - glob_mean) / glob_std)


# ---------------------------------------------------------------------------
# Video Evaluation Pipeline
# ---------------------------------------------------------------------------
def evaluate_video(
    extractor: DepthAndSegExtractor,
    video_path: str,
    max_seconds: float = 60.0,
    nn_step: int = 3,
    proc_width: int = 240,
) -> Dict[str, float]:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0:
        fps = 25.0
    max_frames = int(round(fps * max_seconds))

    frames_gray_small: List[np.ndarray] = []
    frames_sampled: List[np.ndarray] = []
    th, tw = 0, 0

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
                scale = proc_width / float(w0)
                tw = proc_width
                th = max(16, int(round(h0 * scale)))
            # Downscale sampled frames for NN to max 518px wide (eliminates 1080p RAM & PCIe overhead)
            nn_scale = min(1.0, 518.0 / float(max(h0, w0)))
            nn_w = max(64, int(round(w0 * nn_scale)))
            nn_h = max(64, int(round(h0 * nn_scale)))

        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if frame.shape[1] > proc_width:
            gray_small = cv2.resize(gray_full, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
        else:
            gray_small = gray_full.astype(np.float32)
        frames_gray_small.append(gray_small)

        if idx % nn_step == 0:
            if nn_scale < 1.0:
                frames_sampled.append(cv2.resize(frame, (nn_w, nn_h), interpolation=cv2.INTER_AREA))
            else:
                frames_sampled.append(frame)
        idx += 1
    cap.release()

    n_frames = len(frames_gray_small)
    if n_frames < 32:
        return {}

    # 1) Batched GPU extraction of Depth Anything V2 + YOLO-seg at 1/nn_step rate
    t_nn0 = time.perf_counter()
    depth_maps, seg_masks = extractor.extract_batch(frames_sampled, target_hw=(th, tw))
    t_nn = time.perf_counter() - t_nn0

    # 2) Compute per-sampled-frame depth z_score (breathing_estimation) + hold-last-valid seg mask
    effective_fps = fps / float(nn_step)
    z_scores_seg: List[float] = []
    z_scores_depth_roi: List[float] = []
    seg_detected_count = 0
    last_valid_seg: Optional[np.ndarray] = None

    resolved_segs: List[Optional[np.ndarray]] = []
    for d_map, s_mask in zip(depth_maps, seg_masks):
        if s_mask is not None:
            seg_detected_count += 1
            last_valid_seg = s_mask
            cur_seg = s_mask
        else:
            cur_seg = last_valid_seg
        resolved_segs.append(cur_seg)

        # Depth ROI vs Global z_score on YOLO-seg mask
        z_scores_seg.append(compute_depth_z_score_roi_vs_global(d_map, cur_seg))

        # Also depth ROI vs Global on pure depth-foreground mask (z > 0.5)
        d_fg = ((d_map - np.mean(d_map)) / (np.std(d_map) + 1e-6)) > 0.5
        z_scores_depth_roi.append(compute_depth_z_score_roi_vs_global(d_map, d_fg))

    z_arr_seg = np.array(z_scores_seg, dtype=np.float64)
    z_arr_dfg = np.array(z_scores_depth_roi, dtype=np.float64)
    seg_coverage_pct = 100.0 * seg_detected_count / max(len(seg_masks), 1)

    # 3) Run the 6 Directional EVM variants over the full frame stream
    cfg = SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0, proc_width=proc_width)
    est_base = SelectiveRespiratoryEstimator(cfg)
    est_seg_only = SelectiveRespiratoryEstimator(cfg)
    est_seg_gated = SelectiveRespiratoryEstimator(cfg)
    est_depth_only = SelectiveRespiratoryEstimator(cfg)
    est_depth_gated = SelectiveRespiratoryEstimator(cfg)
    est_depth_seg_gated = SelectiveRespiratoryEstimator(cfg)

    cur_d_w: Optional[np.ndarray] = None
    cur_d_bg: Optional[np.ndarray] = None
    cur_seg_f: Optional[np.ndarray] = None
    cur_seg_bg: Optional[np.ndarray] = None

    t_evm0 = time.perf_counter()
    for f_i, frame in enumerate(frames_gray_small):
        if f_i % nn_step == 0:
            s_i = f_i // nn_step
            if s_i < len(depth_maps):
                cur_d_w, cur_d_bg = build_depth_roi_weight(depth_maps[s_i])
                s_m = resolved_segs[s_i]
                if s_m is not None:
                    cur_seg_f = s_m.astype(np.float32)
                    cur_seg_bg = ~s_m
                else:
                    cur_seg_f = None
                    cur_seg_bg = None

        # (1) Baseline Directional EVM
        est_base.process_frame(frame)

        # (2) YOLO-Seg Only + Directional EVM
        est_seg_only.process_frame(frame, roi_override=cur_seg_f, bg_mask_override=cur_seg_bg)

        # (3) YOLO-Seg ∩ Dual-IIR + Directional EVM
        est_seg_gated.process_frame(frame, roi_gate=cur_seg_f, bg_mask_override=cur_seg_bg)

        # (4) Depth-Foreground ROI Only + Directional EVM
        est_depth_only.process_frame(frame, roi_override=cur_d_w, bg_mask_override=cur_d_bg)

        # (5) Depth-Foreground ROI ∩ Dual-IIR + Directional EVM
        est_depth_gated.process_frame(frame, roi_gate=cur_d_w, bg_mask_override=cur_d_bg)

        # (6) Depth + YOLO-Seg ∩ Dual-IIR + Directional EVM
        if cur_seg_f is not None and cur_d_w is not None:
            comb_gate = cur_seg_f * cur_d_w
            comb_bg = cur_seg_bg | cur_d_bg
        elif cur_d_w is not None:
            comb_gate = cur_d_w
            comb_bg = cur_d_bg
        else:
            comb_gate = cur_seg_f
            comb_bg = cur_seg_bg
        est_depth_seg_gated.process_frame(frame, roi_gate=comb_gate, bg_mask_override=comb_bg)

    t_evm = time.perf_counter() - t_evm0

    res_base = est_base.estimate_rr()
    res_seg_only = est_seg_only.estimate_rr()
    res_seg_gated = est_seg_gated.estimate_rr()
    res_depth_only = est_depth_only.estimate_rr()
    res_depth_gated = est_depth_gated.estimate_rr()
    res_depth_seg_gated = est_depth_seg_gated.estimate_rr()

    # (7) Standalone breathing_estimation: Depth ROI vs Global (Adaptive Hysteresis)
    rr_depth_adaptive = estimate_depth_adaptive_rpm(
        z_arr_seg, effective_fps=effective_fps, baseline_window_sec=5.0, smooth_frames=3, hysteresis_k=0.15
    )

    # (8) Standalone breathing_estimation spectral: Depth ROI vs Global (Welch PSD)
    _, _, rr_depth_psd = estimate_signal_psd(z_arr_seg, effective_fps, 14.0, 100.0)
    _, _, rr_depth_fg_psd = estimate_signal_psd(z_arr_dfg, effective_fps, 14.0, 100.0)

    # (9) Multimodal Fusion: Directional EVM + Depth z_score PSD
    rr_multi_base_glob, rr_multi_base_win = fuse_evm_and_depth_psd(
        est_base, z_arr_seg, effective_fps, depth_weight=0.5
    )
    rr_multi_dseg_glob, rr_multi_dseg_win = fuse_evm_and_depth_psd(
        est_depth_seg_gated, z_arr_seg, effective_fps, depth_weight=0.5
    )

    return {
        "n_frames": n_frames,
        "fps": fps,
        "seg_coverage_pct": seg_coverage_pct,
        "ms_per_frame_nn": 1000.0 * t_nn / max(n_frames, 1),
        "ms_per_frame_evm_per_variant": 1000.0 * (t_evm / 6.0) / max(n_frames, 1),
        # Cross-spectral 4x4 directional EVM (pure EVM, without f+2f windowing)
        "base_evm": res_base["rr_evm_rpm"],
        "seg_only_evm": res_seg_only["rr_evm_rpm"],
        "seg_gated_evm": res_seg_gated["rr_evm_rpm"],
        "depth_only_evm": res_depth_only["rr_evm_rpm"],
        "depth_gated_evm": res_depth_gated["rr_evm_rpm"],
        "depth_seg_gated_evm": res_depth_seg_gated["rr_evm_rpm"],
        # Full Selective Windowed SNR-Median (f+2f)
        "base_win": res_base["rr_windowed_rpm"],
        "seg_only_win": res_seg_only["rr_windowed_rpm"],
        "seg_gated_win": res_seg_gated["rr_windowed_rpm"],
        "depth_only_win": res_depth_only["rr_windowed_rpm"],
        "depth_gated_win": res_depth_gated["rr_windowed_rpm"],
        "depth_seg_gated_win": res_depth_seg_gated["rr_windowed_rpm"],
        # SQIs
        "base_sqi": res_base["sqi"],
        "seg_gated_sqi": res_seg_gated["sqi"],
        "depth_gated_sqi": res_depth_gated["sqi"],
        "depth_seg_gated_sqi": res_depth_seg_gated["sqi"],
        # Standalone breathing_estimation depth methods
        "depth_roi_adaptive": rr_depth_adaptive,
        "depth_roi_psd": rr_depth_psd,
        "depth_fg_psd": rr_depth_fg_psd,
        # Multimodal fusion (EVM + Depth z_score PSD)
        "multi_base_glob": rr_multi_base_glob,
        "multi_base_win": rr_multi_base_win,
        "multi_dseg_glob": rr_multi_dseg_glob,
        "multi_dseg_win": rr_multi_dseg_win,
    }


# ---------------------------------------------------------------------------
# Metrics, Statistical Tests & Plotting
# ---------------------------------------------------------------------------
def lins_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mx, my = float(np.mean(y_true)), float(np.mean(y_pred))
    vx, vy = float(np.var(y_true)), float(np.var(y_pred))
    if vx < 1e-12 or vy < 1e-12:
        return 0.0
    cov = float(np.mean((y_true - mx) * (y_pred - my)))
    return float((2.0 * cov) / (vx + vy + (mx - my) ** 2))


def who_fast_breathing_f1(gt: np.ndarray, pred: np.ndarray, age_months: np.ndarray) -> float:
    """WHO IMCI fast-breathing thresholds: <2m: >=60, 2-11m: >=50, 12-59m: >=40 RPM."""
    thr = np.where(age_months < 2.0, 60.0, np.where(age_months < 12.0, 50.0, 40.0))
    y_true = (gt >= thr).astype(int)
    y_pred = (pred >= thr).astype(int)
    if np.sum(y_true) == 0:
        return 0.0
    return float(f1_score(y_true, y_pred, zero_division=0))


def build_summary_table(df: pd.DataFrame, methods: List[Tuple[str, str]]) -> pd.DataFrame:
    gt = df["gt_rpm"].values
    ages = df["age_months"].values
    rows = []
    for label, col in methods:
        pred = df[col].values
        err = np.abs(pred - gt)
        corr = float(np.corrcoef(gt, pred)[0, 1]) if np.std(pred) > 1e-6 else 0.0
        rows.append(
            {
                "method": label,
                "col": col,
                "mae_rpm": float(np.mean(err)),
                "median_ae_rpm": float(np.median(err)),
                "rmse_rpm": float(np.sqrt(np.mean((pred - gt) ** 2))),
                "within_3rpm_pct": float(100.0 * np.mean(err <= 3.0)),
                "within_5rpm_pct": float(100.0 * np.mean(err <= 5.0)),
                "pearson_r": corr,
                "lins_ccc": lins_ccc(gt, pred),
                "who_f1": who_fast_breathing_f1(gt, pred, ages),
            }
        )
    return pd.DataFrame(rows)


def paired_wilcoxon_vs_baseline(
    df: pd.DataFrame, base_col: str, methods: List[Tuple[str, str]]
) -> pd.DataFrame:
    gt = df["gt_rpm"].values
    err_base = np.abs(df[base_col].values - gt)
    rows = []
    raw_p = []
    for label, col in methods:
        if col == base_col:
            continue
        err_m = np.abs(df[col].values - gt)
        diff = err_m - err_base  # negative = improvement over baseline
        if np.allclose(diff, 0.0):
            p_val = 1.0
            dz = 0.0
        else:
            _, p_val = stats.wilcoxon(err_m, err_base)
            dz = float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-12))
        raw_p.append(float(p_val))
        rows.append(
            {
                "method": label,
                "col": col,
                "delta_mae_rpm": float(np.mean(diff)),
                "improved_pct": float(100.0 * np.mean(diff < -0.25)),
                "worsened_pct": float(100.0 * np.mean(diff > 0.25)),
                "cohens_dz": dz,
                "p_raw": float(p_val),
            }
        )
    # Holm-Bonferroni correction
    m = len(raw_p)
    order = np.argsort(raw_p)
    p_holm = np.zeros(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, raw_p[idx] * (m - rank))
        running_max = max(running_max, val)
        p_holm[idx] = running_max
    for i, r in enumerate(rows):
        r["p_holm"] = float(p_holm[i])
    return pd.DataFrame(rows)


def generate_comparison_figure(
    df: pd.DataFrame, summary_win: pd.DataFrame, summary_evm: pd.DataFrame, out_path: str
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=160)

    # Panel A: MAE Comparison (Windowed & Standalone)
    ax = axes[0, 0]
    labels = summary_win["method"].tolist()
    maes = summary_win["mae_rpm"].values
    colors = ["#2b5c8f" if "Baseline" in l else "#2e8b57" if "Depth" in l and "EVM" in l else "#d97706" if "YOLO-Seg" in l else "#8b5cf6" if "Multimodal" in l else "#dc2626" for l in labels]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, maes, color=colors, alpha=0.88, edgecolor="black", linewidth=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("MAE (RPM) — Lower is Better", fontsize=10)
    ax.set_title("A. Full Pipeline & Standalone MAE (Windowed SNR-Median)", fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for b, v in zip(bars, maes):
        ax.text(v + 0.15, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=8.5)

    # Panel B: Pure Directional EVM (4x4 Cross-Spectral) ROI Ablation
    ax = axes[0, 1]
    e_labels = summary_evm["method"].tolist()
    e_maes = summary_evm["mae_rpm"].values
    e_w5 = summary_evm["within_5rpm_pct"].values
    x = np.arange(len(e_labels))
    w = 0.38
    ax2 = ax.twinx()
    b1 = ax.bar(x - w / 2, e_maes, width=w, color="#2563eb", alpha=0.85, label="MAE (RPM)")
    b2 = ax2.bar(x + w / 2, e_w5, width=w, color="#10b981", alpha=0.85, label="Within ±5 RPM (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(e_labels, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("MAE (RPM)", color="#2563eb", fontsize=9.5)
    ax2.set_ylabel("Within ±5 RPM (%)", color="#10b981", fontsize=9.5)
    ax2.set_ylim(0, 100)
    ax.set_title("B. Pure Directional EVM (4x4 Cross-Spectral) ROI Ablation", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(b1, e_maes):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    for b, v in zip(b2, e_w5):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)

    # Panel C: Ground Truth vs Predicted Scatter (Baseline vs Best Depth/Seg vs Standalone Depth)
    ax = axes[1, 0]
    gt = df["gt_rpm"].values
    # Pick best windowed ROI-enhanced variant
    cand_cols = ["seg_gated_win", "depth_gated_win", "depth_seg_gated_win", "multi_dseg_win", "multi_base_win"]
    best_col = min(cand_cols, key=lambda c: float(np.mean(np.abs(df[c].values - gt))))
    ax.plot([10, 95], [10, 95], "k--", alpha=0.5, label="Identity")
    ax.fill_between([10, 95], [5, 90], [15, 100], color="gray", alpha=0.12, label="±5 RPM band")
    ax.scatter(gt, df["base_win"].values, s=28, alpha=0.65, color="#2b5c8f", label=f"Baseline Win (MAE={np.mean(np.abs(df['base_win']-gt)):.2f})")
    ax.scatter(gt, df[best_col].values, s=28, alpha=0.70, color="#16a34a", marker="^", label=f"Best Depth/Seg ({best_col}, MAE={np.mean(np.abs(df[best_col]-gt)):.2f})")
    ax.scatter(gt, df["depth_roi_psd"].values, s=22, alpha=0.45, color="#dc2626", marker="x", label=f"Depth ROI PSD (MAE={np.mean(np.abs(df['depth_roi_psd']-gt)):.2f})")
    ax.set_xlim(12, 95)
    ax.set_ylim(12, 95)
    ax.set_xlabel("Ground Truth RR (RPM)", fontsize=10)
    ax.set_ylabel("Estimated RR (RPM)", fontsize=10)
    ax.set_title("C. Predicted vs. Ground-Truth Respiratory Rate", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel D: Paired Error Delta (Variant - Baseline) across videos
    ax = axes[1, 1]
    err_base = np.abs(df["base_win"].values - gt)
    delta_cols = [
        ("Seg-Only", "seg_only_win"),
        ("Seg-Gated", "seg_gated_win"),
        ("Depth-Only", "depth_only_win"),
        ("Depth-Gated", "depth_gated_win"),
        ("Depth+Seg", "depth_seg_gated_win"),
        ("Multi(Base+D)", "multi_base_win"),
        ("Multi(DSeg+D)", "multi_dseg_win"),
    ]
    data_box = [np.abs(df[c].values - gt) - err_base for _, c in delta_cols]
    bp = ax.boxplot(data_box, tick_labels=[l for l, _ in delta_cols], patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("#93c5fd")
        patch.set_alpha(0.75)
    ax.axhline(0.0, color="red", linestyle="--", linewidth=1.2, label="No change vs. Baseline")
    ax.set_ylabel("Δ Absolute Error (RPM)\n(< 0 = Better than Baseline)", fontsize=9.5)
    ax.set_title("D. Paired Per-Video Error Change vs. Baseline Windowed EVM", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=20, labelsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.suptitle(
        f"Depth-Analysis ROI & YOLO-Seg Ablation on Directional EVM (Mendeley Pediatric Dataset, N={len(df)})",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _df_to_md(df: pd.DataFrame, floatfmt: str = ".2f") -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append(format(float(v), floatfmt))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Depth ROI & YOLO-Seg comparison on Directional EVM.")
    parser.add_argument("--data-root", default=os.path.join(REPO_ROOT, "data", "mendeley_72dd3rkttf"))
    parser.add_argument("--limit", type=int, default=60, help="Stratified subset size (0 = all 332)")
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--nn-step", type=int, default=3, help="Depth/YOLO inference stride (breathing_estimation default=3)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--depth-size", type=int, default=392, help="ViT input size (multiple of 14, e.g. 392 or 518)")
    parser.add_argument("--depth-model", default="depth-anything/Depth-Anything-V2-Small-hf")
    parser.add_argument("--yolo-model", default="yolo11n-seg.pt")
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

    print(
        f"=== Experiment 14: Depth-Analysis ROI & YOLO-Seg on Directional EVM ===\n"
        f"Videos: {len(subset)} | Max sec: {args.max_seconds} | NN stride: 1/{args.nn_step} | Batch: {args.batch_size}",
        flush=True,
    )

    extractor = DepthAndSegExtractor(
        depth_model_id=args.depth_model,
        yolo_model_name=args.yolo_model,
        batch_size=args.batch_size,
        depth_input_size=args.depth_size,
    )

    results_dir = os.path.join(REPO_ROOT, "experiments", "results")
    figures_dir = os.path.join(REPO_ROOT, "experiments", "figures")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "exp14_depth_roi_comparison.csv")

    records: List[Dict[str, object]] = []
    t_start = time.perf_counter()

    for i, row in subset.iterrows():
        cid = int(row["child_id"])
        gt = float(row["respiratory_rate"])
        rec = evaluate_video(
            extractor=extractor,
            video_path=str(row["video_path"]),
            max_seconds=args.max_seconds,
            nn_step=args.nn_step,
        )
        if not rec:
            continue
        rec.update(
            {
                "child_id": cid,
                "filename": str(row["filename"]),
                "facility": str(row["facility_code"]),
                "age_months": float(row["age"]),
                "gt_rpm": gt,
            }
        )
        records.append(rec)

        done = len(records)
        elapsed = time.perf_counter() - t_start
        eta = (len(subset) - done) / max(done / max(elapsed, 1e-6), 1e-6)
        if done <= 3 or done % 5 == 0 or done == len(subset):
            print(
                f"[{done:03d}/{len(subset)}] ID-{cid} GT={gt:4.1f} | "
                f"Base={rec['base_win']:4.1f} | SegG={rec['seg_gated_win']:4.1f} | "
                f"DepG={rec['depth_gated_win']:4.1f} | D+SG={rec['depth_seg_gated_win']:4.1f} | "
                f"DepAdp={rec['depth_roi_adaptive']:4.1f} | DepPSD={rec['depth_roi_psd']:4.1f} | "
                f"Multi={rec['multi_dseg_win']:4.1f} | SegCov={rec['seg_coverage_pct']:4.0f}% | "
                f"elapsed={elapsed:.0f}s ETA={eta:.0f}s",
                flush=True,
            )
        if done % 10 == 0:
            pd.DataFrame(records).to_csv(csv_path, index=False)

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)

    # Summary 1: Pure Directional EVM (4x4 Cross-Spectral) ROI Ablation
    evm_methods = [
        ("Baseline Directional EVM (Dual-IIR)", "base_evm"),
        ("YOLO-Seg Only + Directional EVM", "seg_only_evm"),
        ("YOLO-Seg ∩ Dual-IIR + Directional EVM", "seg_gated_evm"),
        ("Depth-ROI Only + Directional EVM", "depth_only_evm"),
        ("Depth-ROI ∩ Dual-IIR + Directional EVM", "depth_gated_evm"),
        ("Depth+YOLO-Seg ∩ Dual-IIR + Directional EVM", "depth_seg_gated_evm"),
    ]
    summary_evm = build_summary_table(df, evm_methods)

    # Summary 2: Full Windowed SNR-Median + Standalone breathing_estimation + Multimodal
    win_methods = [
        ("Baseline Windowed EVM (Dual-IIR)", "base_win"),
        ("YOLO-Seg Only + Windowed EVM", "seg_only_win"),
        ("YOLO-Seg ∩ Dual-IIR + Windowed EVM", "seg_gated_win"),
        ("Depth-ROI Only + Windowed EVM", "depth_only_win"),
        ("Depth-ROI ∩ Dual-IIR + Windowed EVM", "depth_gated_win"),
        ("Depth+YOLO-Seg ∩ Dual-IIR + Windowed EVM", "depth_seg_gated_win"),
        ("Multimodal: Baseline EVM + Depth z_score PSD", "multi_base_win"),
        ("Multimodal: Depth+Seg EVM + Depth z_score PSD", "multi_dseg_win"),
        ("Standalone Depth ROI vs Global (Welch PSD)", "depth_roi_psd"),
        ("Standalone Depth FG (no YOLO) (Welch PSD)", "depth_fg_psd"),
        ("Standalone Depth ROI vs Global (Adaptive Hyst.)", "depth_roi_adaptive"),
    ]
    summary_win = build_summary_table(df, win_methods)

    wilcox_evm = paired_wilcoxon_vs_baseline(df, "base_evm", evm_methods)
    wilcox_win = paired_wilcoxon_vs_baseline(df, "base_win", win_methods)

    summary_all = pd.concat([summary_evm, summary_win], ignore_index=True)
    summary_csv = os.path.join(results_dir, "exp14_depth_roi_summary.csv")
    summary_all.to_csv(summary_csv, index=False)

    # Generate comparison plot
    fig_path = os.path.join(figures_dir, "fig14_depth_roi_comparison.png")
    generate_comparison_figure(df, summary_win, summary_evm, fig_path)

    # Write Markdown report
    report_path = os.path.join(results_dir, "exp14_depth_roi_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Experiment 14: Depth-Analysis ROI & YOLO-Seg Comparison on Directional EVM (N = {len(df)})\n\n")
        f.write(f"- **Depth model:** `{args.depth_model}` (full-frame inference, stride 1/{args.nn_step})\n")
        f.write(f"- **Segmentation model:** `{args.yolo_model}` (`person` class, mean detection coverage: {df['seg_coverage_pct'].mean():.1f}%)\n")
        f.write(f"- **Compute cost:** NN (Depth+YOLO-seg) = {df['ms_per_frame_nn'].mean():.2f} ms/frame (amortized over stride {args.nn_step}) vs. Directional EVM = {df['ms_per_frame_evm_per_variant'].mean():.2f} ms/frame\n\n")
        f.write("## 1. Pure Directional EVM (4x4 Cross-Spectral) ROI Ablation\n\n")
        f.write(_df_to_md(summary_evm.drop(columns=["col"]), ".2f") + "\n\n")
        f.write("### Paired Wilcoxon vs. Baseline Directional EVM\n\n")
        f.write(_df_to_md(wilcox_evm.drop(columns=["col"]), ".3f") + "\n\n")
        f.write("## 2. Full Windowed Pipeline, Multimodal Fusion & Standalone `breathing_estimation`\n\n")
        f.write(_df_to_md(summary_win.drop(columns=["col"]), ".2f") + "\n\n")
        f.write("### Paired Wilcoxon vs. Baseline Windowed EVM\n\n")
        f.write(_df_to_md(wilcox_win.drop(columns=["col"]), ".3f") + "\n\n")

    print("\n=== 1. Pure Directional EVM (4x4 Cross-Spectral) ROI Ablation ===")
    print(summary_evm.drop(columns=["col"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\n=== 2. Full Windowed Pipeline, Multimodal & Standalone Depth ===")
    print(summary_win.drop(columns=["col"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\n=== Paired Wilcoxon vs. Baseline Windowed EVM ===")
    print(wilcox_win.drop(columns=["col"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved:\n  CSV:    {csv_path}\n  Report: {report_path}\n  Figure: {fig_path}", flush=True)


if __name__ == "__main__":
    main()
