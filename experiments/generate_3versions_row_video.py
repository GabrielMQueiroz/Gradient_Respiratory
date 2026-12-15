"""
Generate a single-row 3-version side-by-side comparison video with a live
activity comparison panel on the right:

  [1. Baseline Dual-IIR EVM] | [2. YOLO-Seg ∩ Dual-IIR] | [3. Depth-ROI ∩ Dual-IIR] || [Live Activity & PSD Comparison]

Outputs:
  - videos/comparison_3versions_row_ID-2124.mp4
  - experiments/figures/fig14d_3versions_row_keyframe_ID-2124.png
"""

import argparse
import glob
import os
import sys
from typing import List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import numpy as np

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
)


def build_plateau_depth_roi(depth: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Sigmoid-plateau foreground depth weight so the entire foreground torso/stomach
    receives near-uniform high weight while far background (z < 0) is suppressed."""
    d = depth.astype(np.float32)
    z = (d - float(np.mean(d))) / (float(np.std(d)) + 1e-6)
    w_depth = 1.0 / (1.0 + np.exp(-3.5 * z))
    w_depth = np.where(z > -0.15, w_depth, 0.0).astype(np.float32)
    bg_mask = z < -0.10
    return w_depth, bg_mask


def extract_foreground_ranked_seg(
    yolo_model,
    frames_bgr: List[np.ndarray],
    depth_maps: List[np.ndarray],
    target_hw: Tuple[int, int],
    device: str,
    batch_size: int = 32,
) -> List[Optional[np.ndarray]]:
    """Rank YOLO-seg person candidates by foreground depth x center prior
    instead of raw confidence (avoids selecting a background caregiver)."""
    th, tw = target_hw
    yy, xx = np.mgrid[0:th, 0:tw].astype(np.float32)
    center_prior = np.exp(-(((xx - tw * 0.5) / (tw * 0.45)) ** 2 + ((yy - th * 0.5) / (th * 0.45)) ** 2))

    seg_masks: List[Optional[np.ndarray]] = []
    idx_global = 0
    for i in range(0, len(frames_bgr), batch_size):
        batch = frames_bgr[i : i + batch_size]
        results = yolo_model.predict(
            batch, conf=0.20, classes=[0], verbose=False, device=device, imgsz=320
        )
        for r in results:
            d_map = depth_maps[idx_global]
            idx_global += 1
            if r.boxes is None or len(r.boxes) == 0 or r.masks is None or len(r.masks.data) == 0:
                seg_masks.append(None)
                continue
            d_z = (d_map - float(np.mean(d_map))) / (float(np.std(d_map)) + 1e-6)
            best_score = -1e9
            best_m = None
            for k in range(len(r.masks.data)):
                m_raw = r.masks.data[k].cpu().numpy()
                m_bin = cv2.resize(m_raw, (tw, th), interpolation=cv2.INTER_NEAREST) > 0.5
                if np.count_nonzero(m_bin) < 24:
                    continue
                fg_score = float(np.mean(d_z[m_bin]))
                ctr_score = float(np.mean(center_prior[m_bin]))
                score = fg_score + 1.5 * ctr_score
                if score > best_score:
                    best_score = score
                    best_m = m_bin
            seg_masks.append(best_m)
    return seg_masks

# BGR accent colors (matching our publication Okabe-Ito palette)
COL_BASE = (146, 91, 59)     # Slate blue  (#3B5B92) -> brightened for dark UI below
COL_BASE_UI = (240, 175, 95) # Bright sky-blue (BGR)
COL_SEG_UI = (40, 180, 245)  # Warm amber/gold (BGR)
COL_DEP_UI = (130, 220, 90)  # Emerald green (BGR)


def make_version_tile(
    rgb_frame: np.ndarray,
    weight_mask: np.ndarray,
    vx_map: np.ndarray,
    vy_map: np.ndarray,
    title: str,
    subtitle: str,
    accent_bgr: Tuple[int, int, int],
    rr_est: float,
    gt_rpm: float,
    inst_activity: float,
    max_activity: float,
    contour_mask: Optional[np.ndarray] = None,
    tile_w: int = 340,
    vid_h: int = 240,
    hdr_h: int = 44,
    ftr_h: int = 76,
) -> np.ndarray:
    """Build one vertical column tile: Header + Activity-overlaid Video + Footer HUD."""
    total_h = hdr_h + vid_h + ftr_h
    tile = np.full((total_h, tile_w, 3), (20, 24, 30), dtype=np.uint8)

    # 1) Header bar
    cv2.rectangle(tile, (0, 0), (tile_w, hdr_h), (26, 31, 40), -1)
    cv2.rectangle(tile, (0, 0), (tile_w, 4), accent_bgr, -1)
    cv2.putText(tile, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(tile, subtitle, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 200, 214), 1, cv2.LINE_AA)

    # 2) Video region with signed Directional EVM activity overlay + ROI mask highlight
    rgb_r = cv2.resize(rgb_frame, (tile_w, vid_h), interpolation=cv2.INTER_AREA).astype(np.float32)
    w_r = cv2.resize(weight_mask, (tile_w, vid_h), interpolation=cv2.INTER_LINEAR)
    w_r = np.clip(w_r, 0.0, 1.0)

    vy_g = _fast_gaussian(vy_map * weight_mask, 5, 1.2)
    vx_g = _fast_gaussian(vx_map * weight_mask, 5, 1.2)
    vy_r = cv2.resize(vy_g, (tile_w, vid_h), interpolation=cv2.INTER_LINEAR)
    vx_r = cv2.resize(vx_g, (tile_w, vid_h), interpolation=cv2.INTER_LINEAR)

    # Dim non-ROI pixels slightly so active ROI subset pops visually
    dim_factor = 0.45 + 0.55 * np.sqrt(w_r)
    vis = rgb_r * dim_factor[:, :, None]

    # Signed phase-contrast velocity overlay: Red (+vy) / Cyan (-vy)
    v_scale = max(float(np.percentile(np.abs(vy_r), 98)), 0.05)
    vy_n = np.clip(vy_r / v_scale, -1.0, 1.0)
    pos_v = np.maximum(vy_n, 0.0)
    neg_v = np.maximum(-vy_n, 0.0)
    vis[:, :, 2] = np.clip(vis[:, :, 2] + pos_v * 180.0, 0, 255)
    vis[:, :, 1] = np.clip(vis[:, :, 1] + neg_v * 135.0, 0, 255)
    vis[:, :, 0] = np.clip(vis[:, :, 0] + neg_v * 195.0, 0, 255)
    vis_u8 = vis.astype(np.uint8)

    # Draw ROI boundary contour if provided
    if contour_mask is not None:
        cm_u8 = cv2.resize(contour_mask.astype(np.uint8), (tile_w, vid_h), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(cm_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis_u8, cnts, -1, accent_bgr, 2)

    # Draw subtle directional velocity vectors in active region
    ys_g = np.linspace(int(0.14 * vid_h), int(0.88 * vid_h), 5, dtype=int)
    xs_g = np.linspace(int(0.12 * tile_w), int(0.88 * tile_w), 6, dtype=int)
    for yg in ys_g:
        for xg in xs_g:
            if w_r[yg, xg] > 0.18:
                dx_a = int(np.clip(vx_r[yg, xg] / v_scale * 16.0, -16, 16))
                dy_a = int(np.clip(vy_r[yg, xg] / v_scale * 16.0, -16, 16))
                if abs(dx_a) + abs(dy_a) >= 2:
                    cv2.arrowedLine(
                        vis_u8, (xg, yg), (xg + dx_a, yg + dy_a),
                        (255, 255, 255), 1, cv2.LINE_AA, tipLength=0.35
                    )

    tile[hdr_h : hdr_h + vid_h, :] = vis_u8

    # 3) Footer HUD: Estimated RR vs GT + Active ROI % + Live Activity Meter Bar
    fy = hdr_h + vid_h
    cv2.rectangle(tile, (0, fy), (tile_w, total_h), (24, 29, 37), -1)
    err = abs(rr_est - gt_rpm)
    err_col = (110, 225, 130) if err <= 3.0 else (80, 200, 250) if err <= 5.0 else (100, 115, 240)
    active_pct = float(100.0 * np.mean(w_r > 0.15))

    cv2.putText(
        tile, f"Est: {rr_est:4.1f} RPM  (err {err:+.1f})",
        (10, fy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.47, err_col, 1, cv2.LINE_AA
    )
    cv2.putText(
        tile, f"Active ROI: {active_pct:4.1f}%",
        (tile_w - 130, fy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (185, 195, 210), 1, cv2.LINE_AA
    )

    # Live instantaneous activity bar
    cv2.putText(tile, "Activity:", (10, fy + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (175, 185, 200), 1, cv2.LINE_AA)
    bx1, bx2 = 72, tile_w - 12
    by1, by2 = fy + 38, fy + 50
    cv2.rectangle(tile, (bx1, by1), (bx2, by2), (45, 52, 64), -1)
    frac = float(np.clip(abs(inst_activity) / max(max_activity, 1e-6), 0.0, 1.0))
    bw = int(round((bx2 - bx1) * frac))
    if bw > 0:
        cv2.rectangle(tile, (bx1, by1), (bx1 + bw, by2), accent_bgr, -1)

    cv2.putText(
        tile, "Red = +vy (In)  |  Cyan = -vy (Out)",
        (10, fy + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 150, 165), 1, cv2.LINE_AA
    )
    return tile


def make_side_comparison_panel(
    panel_w: int,
    total_h: int,
    t_axis: np.ndarray,
    cur_idx: int,
    sig_base: np.ndarray,
    sig_seg: np.ndarray,
    sig_dep: np.ndarray,
    f_band_rpm: np.ndarray,
    psd_base: np.ndarray,
    psd_seg: np.ndarray,
    psd_dep: np.ndarray,
    rr_base: float,
    rr_seg: float,
    rr_dep: float,
    gt_rpm: float,
) -> np.ndarray:
    """Right-side live activity comparison panel:
    Top: 3 synchronized rolling activity waveforms
    Bottom: Normalized spectral activity (PSD) vs. Ground Truth RPM
    """
    panel = np.full((total_h, panel_w, 3), (20, 24, 30), dtype=np.uint8)
    hdr_h = 44

    # Header
    cv2.rectangle(panel, (0, 0), (panel_w, hdr_h), (26, 31, 40), -1)
    cv2.rectangle(panel, (0, 0), (panel_w, 4), (210, 215, 225), -1)
    cv2.putText(panel, "Activity Behavior Comparison", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    t_now = float(t_axis[min(cur_idx, len(t_axis) - 1)])
    cv2.putText(
        panel, f"GT = {gt_rpm:.1f} RPM  |  t = {t_now:4.1f}s  (10s rolling window)",
        (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 200, 214), 1, cv2.LINE_AA
    )

    ml, mr = 14, 14
    pw = panel_w - ml - mr

    # --- Top section (62% of body): 3 stacked live respiratory activity traces ---
    body_h = total_h - hdr_h
    wave_top = hdr_h + 8
    wave_h = int(body_h * 0.58)
    track_h = wave_h // 3

    fps = 1.0 / max(t_axis[1] - t_axis[0], 1e-3) if len(t_axis) > 1 else 25.0
    win = min(len(t_axis), int(round(fps * 10.0)))
    end_i = max(2, cur_idx + 1)
    start_i = max(0, end_i - win)

    tracks = [
        (sig_base, COL_BASE_UI, f"1. Baseline Dual-IIR  ({rr_base:.1f} RPM)"),
        (sig_seg, COL_SEG_UI, f"2. YOLO-Seg n Dual-IIR  ({rr_seg:.1f} RPM)"),
        (sig_dep, COL_DEP_UI, f"3. Depth-ROI n Dual-IIR  ({rr_dep:.1f} RPM)"),
    ]
    for k, (sig, color, lbl) in enumerate(tracks):
        y0 = wave_top + k * track_h
        y_mid = y0 + track_h // 2 + 5
        amp = max(8, track_h // 2 - 11)
        cv2.rectangle(panel, (ml, y0 + 2), (ml + pw, y0 + track_h - 3), (30, 36, 46), -1)
        cv2.line(panel, (ml, y_mid), (ml + pw, y_mid), (58, 66, 80), 1)
        cv2.putText(panel, lbl, (ml + 6, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)

        seg = sig[start_i:end_i]
        if seg.size >= 2:
            scale = float(np.percentile(np.abs(sig), 95)) + 1e-6
            xs = np.linspace(ml + 4, ml + pw - 4, seg.size)
            ys = np.clip(y_mid - (seg / scale) * amp, y0 + 16, y0 + track_h - 5)
            pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(panel, [pts], False, color, 2, cv2.LINE_AA)
            cv2.circle(panel, (int(xs[-1]), int(ys[-1])), 3, (255, 255, 255), -1, cv2.LINE_AA)

    # --- Bottom section (38% of body): Spectral Activity (PSD) Comparison vs GT ---
    psd_top = wave_top + wave_h + 10
    psd_bot = total_h - 24
    cv2.rectangle(panel, (ml, psd_top), (ml + pw, psd_bot), (30, 36, 46), -1)
    cv2.putText(
        panel, "Spectral Energy (PSD, 14-70 RPM) vs. GT",
        (ml + 6, psd_top + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (215, 222, 232), 1, cv2.LINE_AA
    )

    f_min, f_max = 14.0, 70.0
    mask_f = (f_band_rpm >= f_min) & (f_band_rpm <= f_max)
    if np.any(mask_f):
        ff = f_band_rpm[mask_f]
        plot_y0 = psd_top + 18
        plot_y1 = psd_bot - 4
        plot_h = max(10, plot_y1 - plot_y0)

        # Ground-truth dashed vertical line
        gx = int(round(ml + 4 + (gt_rpm - f_min) / (f_max - f_min) * (pw - 8)))
        for yy in range(plot_y0, plot_y1, 6):
            cv2.line(panel, (gx, yy), (gx, min(yy + 3, plot_y1)), (230, 230, 230), 1)
        cv2.putText(panel, f"GT {gt_rpm:.0f}", (gx + 4, plot_y0 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 235, 235), 1, cv2.LINE_AA)

        for psd_arr, color in [(psd_base, COL_BASE_UI), (psd_seg, COL_SEG_UI), (psd_dep, COL_DEP_UI)]:
            pp = psd_arr[mask_f]
            pp_n = pp / (float(np.max(pp)) + 1e-12)
            xs = ml + 4 + (ff - f_min) / (f_max - f_min) * (pw - 8)
            ys = plot_y1 - pp_n * (plot_h - 4)
            pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(panel, [pts], False, color, 2, cv2.LINE_AA)

        # X-axis ticks (20, 30, 40, 50, 60 RPM)
        for tick in (20, 30, 40, 50, 60):
            tx = int(round(ml + 4 + (tick - f_min) / (f_max - f_min) * (pw - 8)))
            cv2.line(panel, (tx, psd_bot), (tx, psd_bot + 3), (140, 150, 165), 1)
            cv2.putText(panel, f"{tick}", (tx - 8, total_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (165, 175, 190), 1, cv2.LINE_AA)
        cv2.putText(panel, "RPM", (ml + pw - 26, total_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (165, 175, 190), 1, cv2.LINE_AA)

    return panel


def compute_evm_psd(est: SelectiveRespiratoryEstimator) -> Tuple[np.ndarray, np.ndarray]:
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
        cell_vx_bp = np.column_stack([est._bandpass_and_clean(raw_cx[:, c], f_lo, f_hi) for c in range(raw_cx.shape[1])])
        cell_vy_bp = np.column_stack([est._bandpass_and_clean(raw_cy[:, c], f_lo, f_hi) for c in range(raw_cy.shape[1])])
    f_band, p_evm_n, _, _, _ = est._compute_window_spectra(vx_bp, vy_bp, lam1_desp, f_lo, f_hi, cell_vx_bp, cell_vy_bp)
    return f_band * 60.0, p_evm_n


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 3-version single-row + side activity comparison video.")
    parser.add_argument("--child-id", default="ID-2124")
    parser.add_argument("--gt-rpm", type=float, default=30.0)
    parser.add_argument("--age-label", default="1 mo Neonate")
    parser.add_argument("--duration", type=float, default=16.0)
    parser.add_argument("--nn-step", type=int, default=3)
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
    th = max(16, int(round(h0 * (proc_w / float(w0)))))
    tw = proc_w

    extractor = DepthAndSegExtractor(
        depth_model_id="depth-anything/Depth-Anything-V2-Small-hf",
        yolo_model_name="yolo11n-seg.pt",
        batch_size=32,
        depth_input_size=392,
    )
    depth_maps_s, _ = extractor.extract_batch(frames_sampled, target_hw=(th, tw))
    seg_masks_s = extract_foreground_ranked_seg(
        extractor.yolo_model, frames_sampled, depth_maps_s, (th, tw), extractor.device, batch_size=32
    )

    cfg = SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0, proc_width=proc_w)
    est_base = SelectiveRespiratoryEstimator(cfg)
    est_seg = SelectiveRespiratoryEstimator(cfg)
    est_dep = SelectiveRespiratoryEstimator(cfg)

    w_base_list, w_seg_list, w_dep_list = [], [], []
    seg_cnt_list, dep_cnt_list = [], []
    vx_list, vy_list = [], []

    last_seg: Optional[np.ndarray] = None
    cur_depth = depth_maps_s[0]
    cur_w_dep, cur_bg_dep = build_plateau_depth_roi(cur_depth)
    cur_seg = seg_masks_s[0]
    prev_gray: Optional[np.ndarray] = None

    for f_i, frame in enumerate(frames_bgr):
        if f_i % args.nn_step == 0:
            s_i = f_i // args.nn_step
            if s_i < len(depth_maps_s):
                cur_depth = depth_maps_s[s_i]
                cur_w_dep, cur_bg_dep = build_plateau_depth_roi(cur_depth)
                if seg_masks_s[s_i] is not None:
                    last_seg = seg_masks_s[s_i]
                cur_seg = last_seg

        gray_s = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)

        seg_f = cur_seg.astype(np.float32) if cur_seg is not None else None
        seg_bg = (~cur_seg) if cur_seg is not None else None

        est_base.process_frame(gray_s)
        est_seg.process_frame(gray_s, roi_gate=seg_f, bg_mask_override=seg_bg)
        est_dep.process_frame(gray_s, roi_gate=cur_w_dep, bg_mask_override=cur_bg_dep)

        # Dual-IIR soft mask
        emap = est_base._roi_energy_map.copy() if est_base._roi_energy_map is not None else np.ones((th, tw), dtype=np.float32)
        my, mx = max(1, int(0.06 * th)), max(1, int(0.06 * tw))
        emap[:my, :] = 0.0
        emap[th - my :, :] = 0.0
        emap[:, :mx] = 0.0
        emap[:, tw - mx :] = 0.0
        w_iir = (np.clip(emap / (float(np.percentile(emap, 95.0)) + 1e-6), 0.0, 1.0) ** 2).astype(np.float32)

        w_s = w_iir * seg_f if seg_f is not None else w_iir.copy()
        if float(np.max(w_s)) > 1e-6:
            w_s /= float(np.max(w_s))

        w_d = w_iir * cur_w_dep
        if float(np.max(w_d)) > 1e-6:
            w_d /= float(np.max(w_d))

        gx, gy = _fast_scharr(gray_s)
        if prev_gray is not None:
            it = gray_s - prev_gray
            gsq = gx * gx + gy * gy + 1.0
            vx_m = -(it * gx) / gsq
            vy_m = -(it * gy) / gsq
        else:
            vx_m = np.zeros_like(gray_s)
            vy_m = np.zeros_like(gray_s)
        prev_gray = gray_s

        w_base_list.append(w_iir)
        w_seg_list.append(w_s)
        w_dep_list.append(w_d)
        seg_cnt_list.append(cur_seg)
        dep_cnt_list.append(cur_w_dep > 0.15)
        vx_list.append(vx_m.astype(np.float32))
        vy_list.append(vy_m.astype(np.float32))

    rr_base = est_base.estimate_rr()["rr_evm_rpm"]
    rr_seg = est_seg.estimate_rr()["rr_evm_rpm"]
    rr_dep = est_dep.estimate_rr()["rr_evm_rpm"]
    print(f"[INFO] 3-Version RR: GT={args.gt_rpm:.1f} | Base={rr_base:.1f} | Seg∩IIR={rr_seg:.1f} | Depth∩IIR={rr_dep:.1f}", flush=True)

    f_lo, f_hi = 14.0 / 60.0, 100.0 / 60.0
    sig_base = est_base._bandpass_and_clean(np.array(est_base.evm_vy_trace), f_lo, f_hi)
    sig_seg = est_seg._bandpass_and_clean(np.array(est_seg.evm_vy_trace), f_lo, f_hi)
    sig_dep = est_dep._bandpass_and_clean(np.array(est_dep.evm_vy_trace), f_lo, f_hi)
    t_axis = np.arange(n_frames, dtype=np.float64) / fps

    f_rpm, psd_base = compute_evm_psd(est_base)
    _, psd_seg = compute_evm_psd(est_seg)
    _, psd_dep = compute_evm_psd(est_dep)

    max_act_b = float(np.percentile(np.abs(sig_base), 95)) + 1e-6
    max_act_s = float(np.percentile(np.abs(sig_seg), 95)) + 1e-6
    max_act_d = float(np.percentile(np.abs(sig_dep), 95)) + 1e-6

    # Render single-row 3 versions + right-hand comparison panel
    tile_w, vid_h, hdr_h, ftr_h = 340, 240, 44, 76
    total_h = hdr_h + vid_h + ftr_h  # 360
    side_w = 480
    out_w = tile_w * 3 + side_w      # 1500
    out_h = total_h                  # 360

    out_dir = os.path.join(REPO_ROOT, "videos")
    os.makedirs(out_dir, exist_ok=True)
    out_video = os.path.join(out_dir, f"comparison_3versions_row_{args.child_id}.mp4")
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))

    keyframe = None
    kf_idx = n_frames // 2

    for i in range(n_frames):
        t1 = make_version_tile(
            frames_bgr[i], w_base_list[i], vx_list[i], vy_list[i],
            title="1. Baseline Dual-IIR",
            subtitle="Respiratory-band gradient mask",
            accent_bgr=COL_BASE_UI,
            rr_est=rr_base, gt_rpm=args.gt_rpm,
            inst_activity=float(sig_base[i]), max_activity=max_act_b,
            contour_mask=None,
            tile_w=tile_w, vid_h=vid_h, hdr_h=hdr_h, ftr_h=ftr_h,
        )
        t2 = make_version_tile(
            frames_bgr[i], w_seg_list[i], vx_list[i], vy_list[i],
            title="2. YOLO-Seg n Dual-IIR",
            subtitle="Person mask + Dual-IIR gate",
            accent_bgr=COL_SEG_UI,
            rr_est=rr_seg, gt_rpm=args.gt_rpm,
            inst_activity=float(sig_seg[i]), max_activity=max_act_s,
            contour_mask=seg_cnt_list[i],
            tile_w=tile_w, vid_h=vid_h, hdr_h=hdr_h, ftr_h=ftr_h,
        )
        t3 = make_version_tile(
            frames_bgr[i], w_dep_list[i], vx_list[i], vy_list[i],
            title="3. Depth-ROI n Dual-IIR",
            subtitle="Depth Anything V2 (z>0) + Dual-IIR",
            accent_bgr=COL_DEP_UI,
            rr_est=rr_dep, gt_rpm=args.gt_rpm,
            inst_activity=float(sig_dep[i]), max_activity=max_act_d,
            contour_mask=dep_cnt_list[i],
            tile_w=tile_w, vid_h=vid_h, hdr_h=hdr_h, ftr_h=ftr_h,
        )
        side = make_side_comparison_panel(
            side_w, total_h, t_axis, i,
            sig_base, sig_seg, sig_dep,
            f_rpm, psd_base, psd_seg, psd_dep,
            rr_base, rr_seg, rr_dep, args.gt_rpm,
        )

        canvas = np.hstack([t1, t2, t3, side])
        # Crisp vertical separators
        cv2.line(canvas, (tile_w, 0), (tile_w, out_h), (48, 55, 68), 2)
        cv2.line(canvas, (tile_w * 2, 0), (tile_w * 2, out_h), (48, 55, 68), 2)
        cv2.line(canvas, (tile_w * 3, 0), (tile_w * 3, out_h), (90, 100, 118), 3)

        writer.write(canvas)
        if i == kf_idx:
            keyframe = canvas.copy()

    writer.release()
    print(f"[INFO] Saved video: {out_video} ({n_frames} frames @ {fps:.1f} FPS, {out_w}x{out_h})", flush=True)

    if keyframe is not None:
        kf_path = os.path.join(REPO_ROOT, "experiments", "figures", f"fig14d_3versions_row_keyframe_{args.child_id}.png")
        cv2.imwrite(kf_path, keyframe)
        print(f"[INFO] Saved keyframe: {kf_path}", flush=True)


if __name__ == "__main__":
    main()
