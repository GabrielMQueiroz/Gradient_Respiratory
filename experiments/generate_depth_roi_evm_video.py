"""
Generate a clean 6-panel clinical showcase video illustrating the spatial subsets
and directional EVM signals combining:
  - Depth Anything V2 (vits) foreground ROI (z_map > 0)
  - YOLO-seg person segmentation contour
  - Dual-IIR respiratory-bandpass soft spatial mask W_IIR(x, y)
  - Combined multiplicative gate (W_Depth ∩ W_IIR)
  - Directional EVM signed velocity field (vx, vy) with motion vectors
  - Live synchronized respiratory waveform & RPM comparison

Output:
  - videos/depth_roi_dual_iir_evm_ID-2124.mp4
  - experiments/figures/fig14c_video_keyframe_ID-2124.png (mid-clip preview)
"""

import argparse
import glob
import os
import sys
from typing import List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from sttensor.respiratory import (
    SelectiveRespiratoryConfig,
    SelectiveRespiratoryEstimator,
    _fast_gaussian,
    _fast_scharr,
)
from experiments.exp14_depth_roi_segmentation_comparison import (
    DepthAndSegExtractor,
    build_depth_roi_weight,
    compute_depth_z_score_roi_vs_global,
)


def put_banner(img: np.ndarray, title: str, subtitle: str = "", accent=(46, 204, 113)) -> np.ndarray:
    """Draw a clean dark semi-transparent header bar with crisp white text."""
    out = img.copy()
    h, w = out.shape[:2]
    bar_h = 34 if not subtitle else 46
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)
    cv2.rectangle(out, (0, 0), (4, bar_h), accent, -1)
    cv2.putText(out, title, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(out, subtitle, (12, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (205, 214, 224), 1, cv2.LINE_AA)
    return out


def render_trace_panel(
    w: int,
    h: int,
    t_axis: np.ndarray,
    cur_idx: int,
    sig_base: np.ndarray,
    sig_depth_evm: np.ndarray,
    sig_depth_z: np.ndarray,
    rr_base: float,
    rr_depth_evm: float,
    gt_rpm: float,
) -> np.ndarray:
    """Render a clean scrolling waveform panel (BGR uint8) with pure OpenCV (fast & sharp)."""
    panel = np.full((h, w, 3), (24, 28, 36), dtype=np.uint8)

    # Plot box margins
    ml, mr, mt, mb = 14, 12, 54, 26
    pw = w - ml - mr
    ph = h - mt - mb

    # 3 stacked mini-tracks inside the plot area
    track_h = ph // 3
    tracks = [
        (sig_base, (235, 165, 85), f"Baseline Dual-IIR EVM  ({rr_base:.1f} RPM)"),
        (sig_depth_evm, (115, 220, 130), f"Depth-ROI n Dual-IIR EVM  ({rr_depth_evm:.1f} RPM)"),
        (sig_depth_z, (90, 145, 245), "Depth ROI z_score  (breathing_estimation)"),
    ]

    n_total = len(t_axis)
    # 10-second sliding window (or full clip if <= 10s)
    fps = 1.0 / max(t_axis[1] - t_axis[0], 1e-3) if n_total > 1 else 25.0
    win = min(n_total, int(round(fps * 10.0)))
    end_i = max(2, cur_idx + 1)
    start_i = max(0, end_i - win)

    for k, (sig, color, lbl) in enumerate(tracks):
        y0 = mt + k * track_h
        y_mid = y0 + track_h // 2 + 4
        amp_h = max(8, track_h // 2 - 12)

        # Track background & zero line
        cv2.rectangle(panel, (ml, y0 + 2), (ml + pw, y0 + track_h - 3), (34, 40, 50), -1)
        cv2.line(panel, (ml, y_mid), (ml + pw, y_mid), (62, 70, 84), 1)
        cv2.putText(panel, lbl, (ml + 6, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.39, color, 1, cv2.LINE_AA)

        seg = sig[start_i:end_i]
        if seg.size >= 2:
            # Robust scale using full clip 95th percentile so amplitude stays steady
            scale = float(np.percentile(np.abs(sig), 95)) + 1e-6
            xs = np.linspace(ml + 4, ml + pw - 4, seg.size)
            ys = np.clip(y_mid - (seg / scale) * amp_h, y0 + 17, y0 + track_h - 5)
            pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(panel, [pts], False, color, 2, cv2.LINE_AA)
            # Current sample dot
            cv2.circle(panel, (int(xs[-1]), int(ys[-1])), 3, (255, 255, 255), -1, cv2.LINE_AA)

    # Time footer
    t_now = float(t_axis[min(cur_idx, n_total - 1)])
    cv2.putText(
        panel,
        f"t = {t_now:4.1f}s  |  GT = {gt_rpm:.1f} RPM  (10s rolling window)",
        (ml, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (185, 195, 210),
        1,
        cv2.LINE_AA,
    )
    return put_banner(panel, "6. Live Respiratory Traces", f"GT: {gt_rpm:.1f} RPM | Depth+IIR: {rr_depth_evm:.1f} RPM", accent=(115, 220, 130))


def normalize_z(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    nans = ~np.isfinite(arr)
    if np.all(nans):
        return np.zeros_like(arr)
    if np.any(nans):
        idx = np.arange(arr.size)
        arr = np.interp(idx, idx[~nans], arr[~nans])
    arr = arr - np.median(arr)
    mad = float(np.median(np.abs(arr))) * 1.4826 + 1e-9
    return np.clip(arr, -3.5 * mad, 3.5 * mad)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 6-panel Depth ROI + Dual-IIR EVM showcase video.")
    parser.add_argument("--child-id", default="ID-2124")
    parser.add_argument("--gt-rpm", type=float, default=30.0)
    parser.add_argument("--age-label", default="1 mo Neonate")
    parser.add_argument("--duration", type=float, default=16.0, help="Clip length in seconds")
    parser.add_argument("--nn-step", type=int, default=3)
    parser.add_argument("--tile-w", type=int, default=420)
    parser.add_argument("--tile-h", type=int, default=260)
    args = parser.parse_args()

    data_root = os.path.join(REPO_ROOT, "data", "mendeley_72dd3rkttf")
    matches = glob.glob(os.path.join(data_root, "**", args.child_id, "*.mp4"), recursive=True)
    if not matches:
        raise FileNotFoundError(f"Could not find {args.child_id} under {data_root}")
    video_path = matches[0]
    print(f"[INFO] Video: {video_path}", flush=True)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_target = int(round(fps * args.duration))

    frames_bgr: List[np.ndarray] = []
    frames_sampled: List[np.ndarray] = []
    idx = 0
    while idx < n_target:
        ret, frame = cap.read()
        if not ret:
            break
        frames_bgr.append(frame)
        if idx % args.nn_step == 0:
            h0, w0 = frame.shape[:2]
            nn_scale = min(1.0, 518.0 / float(max(h0, w0)))
            if nn_scale < 1.0:
                frames_sampled.append(
                    cv2.resize(frame, (int(round(w0 * nn_scale)), int(round(h0 * nn_scale))), interpolation=cv2.INTER_AREA)
                )
            else:
                frames_sampled.append(frame)
        idx += 1
    cap.release()

    n_frames = len(frames_bgr)
    h0, w0 = frames_bgr[0].shape[:2]
    proc_w = 240
    scale = proc_w / float(w0)
    th = max(16, int(round(h0 * scale)))
    tw = proc_w

    # 1) Extract Depth Anything V2 + YOLO-seg on GPU
    extractor = DepthAndSegExtractor(
        depth_model_id="depth-anything/Depth-Anything-V2-Small-hf",
        yolo_model_name="yolo11n-seg.pt",
        batch_size=32,
        depth_input_size=392,
    )
    depth_maps_s, seg_masks_s = extractor.extract_batch(frames_sampled, target_hw=(th, tw))

    # 2) Pass 1: Run Baseline and Depth-ROI ∩ Dual-IIR estimators + collect spatial subset maps
    cfg = SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0, proc_width=proc_w)
    est_base = SelectiveRespiratoryEstimator(cfg)
    est_depth_evm = SelectiveRespiratoryEstimator(cfg)

    per_frame_depth: List[np.ndarray] = []
    per_frame_w_depth: List[np.ndarray] = []
    per_frame_seg: List[Optional[np.ndarray]] = []
    per_frame_w_iir: List[np.ndarray] = []
    per_frame_w_comb: List[np.ndarray] = []
    per_frame_vy_map: List[np.ndarray] = []
    per_frame_vx_map: List[np.ndarray] = []
    depth_z_trace: List[float] = []

    last_seg: Optional[np.ndarray] = None
    cur_depth = depth_maps_s[0]
    cur_w_depth, cur_bg_depth = build_depth_roi_weight(cur_depth)
    cur_seg = seg_masks_s[0]

    prev_gray_vis: Optional[np.ndarray] = None

    for f_i, frame in enumerate(frames_bgr):
        if f_i % args.nn_step == 0:
            s_i = f_i // args.nn_step
            if s_i < len(depth_maps_s):
                cur_depth = depth_maps_s[s_i]
                cur_w_depth, cur_bg_depth = build_depth_roi_weight(cur_depth)
                if seg_masks_s[s_i] is not None:
                    last_seg = seg_masks_s[s_i]
                cur_seg = last_seg

        gray_small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)

        est_base.process_frame(gray_small)
        est_depth_evm.process_frame(gray_small, roi_gate=cur_w_depth, bg_mask_override=cur_bg_depth)

        # Grab current Dual-IIR soft mask from est_base._roi_energy_map
        emap = est_base._roi_energy_map.copy() if est_base._roi_energy_map is not None else np.ones((th, tw), dtype=np.float32)
        my, mx = max(1, int(0.06 * th)), max(1, int(0.06 * tw))
        emap[:my, :] = 0.0
        emap[th - my :, :] = 0.0
        emap[:, :mx] = 0.0
        emap[:, tw - mx :] = 0.0
        p95 = float(np.percentile(emap, 95.0)) + 1e-6
        w_iir = np.clip(emap / p95, 0.0, 1.0) ** 2

        w_comb = w_iir * cur_w_depth
        if float(np.max(w_comb)) > 1e-6:
            w_comb = w_comb / float(np.max(w_comb))

        # Directional EVM velocity maps (vx_map, vy_map) for visualization
        gx, gy = _fast_scharr(gray_small)
        if prev_gray_vis is not None:
            it = gray_small - prev_gray_vis
            grad_sq = gx * gx + gy * gy + 1.0
            vx_map = -(it * gx) / grad_sq
            vy_map = -(it * gy) / grad_sq
        else:
            vx_map = np.zeros_like(gray_small)
            vy_map = np.zeros_like(gray_small)
        prev_gray_vis = gray_small

        per_frame_depth.append(cur_depth)
        per_frame_w_depth.append(cur_w_depth)
        per_frame_seg.append(cur_seg)
        per_frame_w_iir.append(w_iir.astype(np.float32))
        per_frame_w_comb.append(w_comb.astype(np.float32))
        per_frame_vx_map.append(vx_map.astype(np.float32))
        per_frame_vy_map.append(vy_map.astype(np.float32))
        depth_z_trace.append(compute_depth_z_score_roi_vs_global(cur_depth, cur_seg))

    res_base = est_base.estimate_rr()
    res_depth_evm = est_depth_evm.estimate_rr()
    rr_base = res_base["rr_evm_rpm"]
    rr_depth_evm = res_depth_evm["rr_evm_rpm"]
    print(f"[INFO] Clip RR estimates: GT={args.gt_rpm:.1f} | Base EVM={rr_base:.1f} | Depth-ROI n Dual-IIR EVM={rr_depth_evm:.1f}", flush=True)

    # Bandpass-clean 1D traces for crisp live waveform rendering
    f_lo, f_hi = 14.0 / 60.0, 100.0 / 60.0
    sig_base = est_base._bandpass_and_clean(np.array(est_base.evm_vy_trace), f_lo, f_hi)
    sig_depth_evm = est_depth_evm._bandpass_and_clean(np.array(est_depth_evm.evm_vy_trace), f_lo, f_hi)
    sig_depth_z = est_base._bandpass_and_clean(normalize_z(np.array(depth_z_trace)), f_lo, f_hi)
    t_axis = np.arange(n_frames, dtype=np.float64) / fps

    # 3) Render 2x3 video
    TW, TH = args.tile_w, args.tile_h
    out_w, out_h = TW * 3, TH * 2
    out_dir = os.path.join(REPO_ROOT, "videos")
    os.makedirs(out_dir, exist_ok=True)
    out_video = os.path.join(out_dir, f"depth_roi_dual_iir_evm_{args.child_id}.mp4")

    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    turbo_cmap = matplotlib.colormaps["turbo"]
    inferno_cmap = matplotlib.colormaps["inferno"]
    viridis_cmap = matplotlib.colormaps["viridis"]

    keyframe_img = None
    keyframe_idx = n_frames // 2

    for i in range(n_frames):
        rgb_tile = cv2.resize(frames_bgr[i], (TW, TH), interpolation=cv2.INTER_AREA)

        # --- Panel 1: Original RGB + YOLO-Seg contour ---
        p1 = rgb_tile.copy()
        seg_m = per_frame_seg[i]
        if seg_m is not None:
            seg_u8 = cv2.resize(seg_m.astype(np.uint8), (TW, TH), interpolation=cv2.INTER_NEAREST)
            cnts, _ = cv2.findContours(seg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(p1, cnts, -1, (60, 230, 110), 2)
        p1 = put_banner(p1, f"1. Input + YOLO-Seg ({args.child_id})", f"{args.age_label} | Ground Truth: {args.gt_rpm:.1f} RPM", accent=(60, 230, 110))

        # --- Panel 2: Depth Anything V2 (vits) + Foreground ROI (z > 0) ---
        d_map = per_frame_depth[i]
        d_norm = (d_map - d_map.min()) / (d_map.max() - d_map.min() + 1e-8)
        d_rgb = (turbo_cmap(d_norm)[:, :, :3] * 255).astype(np.uint8)
        p2 = cv2.resize(cv2.cvtColor(d_rgb, cv2.COLOR_RGB2BGR), (TW, TH), interpolation=cv2.INTER_LINEAR)
        fg_u8 = cv2.resize((per_frame_w_depth[i] > 0.15).astype(np.uint8), (TW, TH), interpolation=cv2.INTER_NEAREST)
        cnts_fg, _ = cv2.findContours(fg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(p2, cnts_fg, -1, (255, 255, 255), 2)
        p2 = put_banner(p2, "2. Depth Anything V2 (vits)", "Relative disparity + Foreground ROI (z > 0)", accent=(245, 180, 60))

        # --- Panel 3: Dual-IIR Soft Spatial Mask W_IIR(x, y) ---
        w_iir_res = cv2.resize(per_frame_w_iir[i], (TW, TH), interpolation=cv2.INTER_LINEAR)
        iir_rgb = (inferno_cmap(np.clip(w_iir_res, 0.0, 1.0))[:, :, :3] * 255).astype(np.uint8)
        iir_bgr = cv2.cvtColor(iir_rgb, cv2.COLOR_RGB2BGR)
        p3 = cv2.addWeighted(rgb_tile, 0.42, iir_bgr, 0.58, 0)
        p3 = put_banner(p3, "3. Dual-IIR Soft Mask W_IIR", "Respiratory-band (0.23-1.67 Hz) gradient energy", accent=(235, 110, 65))

        # --- Panel 4: Combined Gate W_Depth n W_IIR ---
        w_comb_res = cv2.resize(per_frame_w_comb[i], (TW, TH), interpolation=cv2.INTER_LINEAR)
        comb_rgb = (viridis_cmap(np.clip(w_comb_res, 0.0, 1.0))[:, :, :3] * 255).astype(np.uint8)
        comb_bgr = cv2.cvtColor(comb_rgb, cv2.COLOR_RGB2BGR)
        # Keep background dimmed and highlight active gated chest
        alpha_m = (0.22 + 0.68 * w_comb_res)[:, :, None]
        p4 = np.clip(rgb_tile * (1.0 - alpha_m * 0.65) + comb_bgr * (alpha_m * 0.85), 0, 255).astype(np.uint8)
        p4 = put_banner(p4, "4. Gated Subset: Depth-ROI n Dual-IIR", "Suppresses far background & locks onto chest", accent=(65, 200, 185))

        # --- Panel 5: Directional EVM Signed Velocity (vx, vy) inside Gated ROI ---
        vy_m = _fast_gaussian(per_frame_vy_map[i] * per_frame_w_comb[i], 5, 1.2)
        vx_m = _fast_gaussian(per_frame_vx_map[i] * per_frame_w_comb[i], 5, 1.2)
        vy_res = cv2.resize(vy_m, (TW, TH), interpolation=cv2.INTER_LINEAR)
        vx_res = cv2.resize(vx_m, (TW, TH), interpolation=cv2.INTER_LINEAR)

        # Signed red (expand/up) vs cyan-blue (contract/down) phase-contrast overlay
        v_scale = max(float(np.percentile(np.abs(vy_res), 98)), 0.05)
        vy_norm = np.clip(vy_res / v_scale, -1.0, 1.0)
        p5 = (rgb_tile.astype(np.float32) * 0.68)
        pos_v = np.maximum(vy_norm, 0.0)
        neg_v = np.maximum(-vy_norm, 0.0)
        p5[:, :, 2] = np.clip(p5[:, :, 2] + pos_v * 185.0, 0, 255)  # Red = +vy
        p5[:, :, 1] = np.clip(p5[:, :, 1] + neg_v * 140.0, 0, 255)  # Cyan-Blue = -vy
        p5[:, :, 0] = np.clip(p5[:, :, 0] + neg_v * 200.0, 0, 255)
        p5 = p5.astype(np.uint8)

        # Draw crisp 4x4 cell directional velocity arrows on active gated cells
        ys_grid = np.linspace(int(0.18 * TH), int(0.86 * TH), 5, dtype=int)
        xs_grid = np.linspace(int(0.14 * TW), int(0.86 * TW), 6, dtype=int)
        for yg in ys_grid:
            for xg in xs_grid:
                if w_comb_res[yg, xg] > 0.18:
                    dx_a = int(np.clip(vx_res[yg, xg] / v_scale * 18.0, -18, 18))
                    dy_a = int(np.clip(vy_res[yg, xg] / v_scale * 18.0, -18, 18))
                    if abs(dx_a) + abs(dy_a) >= 2:
                        cv2.arrowedLine(
                            p5, (xg, yg), (xg + dx_a, yg + dy_a),
                            (255, 255, 255), 1, cv2.LINE_AA, tipLength=0.35
                        )
        p5 = put_banner(p5, "5. Directional EVM Velocity Field", "Signed (vx, vy) projection: Red/Cyan = In/Out", accent=(140, 120, 250))

        # --- Panel 6: Live Synchronized Waveforms ---
        p6 = render_trace_panel(
            TW, TH, t_axis, i, sig_base, sig_depth_evm, sig_depth_z, rr_base, rr_depth_evm, args.gt_rpm
        )

        # Assemble 2x3 grid with crisp 2px dividers
        top_row = np.hstack([p1, p2, p3])
        bot_row = np.hstack([p4, p5, p6])
        canvas = np.vstack([top_row, bot_row])
        cv2.line(canvas, (TW, 0), (TW, out_h), (45, 52, 64), 2)
        cv2.line(canvas, (TW * 2, 0), (TW * 2, out_h), (45, 52, 64), 2)
        cv2.line(canvas, (0, TH), (out_w, TH), (45, 52, 64), 2)

        writer.write(canvas)
        if i == keyframe_idx:
            keyframe_img = canvas.copy()

    writer.release()
    print(f"[INFO] Saved video: {out_video} ({n_frames} frames @ {fps:.1f} FPS)", flush=True)

    if keyframe_img is not None:
        kf_path = os.path.join(REPO_ROOT, "experiments", "figures", f"fig14c_video_keyframe_{args.child_id}.png")
        cv2.imwrite(kf_path, keyframe_img)
        print(f"[INFO] Saved keyframe preview: {kf_path}", flush=True)


if __name__ == "__main__":
    main()
