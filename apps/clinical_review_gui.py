"""
Human-in-the-Loop Clinical Respiratory Inspection & Evaluation GUI (Streamlit + Plotly).

Allows clinicians and researchers to:
  1. Browse all 332 Mendeley pediatric videos (filter by neonate/infant/child,
     cough, difficulty breathing, SQI, or error) or inspect any local MP4.
  2. Visually diagnose internal "double cycles" inside each breath:
     - Compare Wideband Signed EVM vs. Narrowband Fundamental-Tracked Waveform
       ([0.65*f0, 1.45*f0]) to isolate 2f harmonic bumps without cutting off
       high-rate neonates (up to 110+ RPM).
     - Inspect individual cells of the 4x4 torso grid (e.g., upper chest vs.
       abdomen) to distinguish diaphragmatic/thoraco-abdominal asynchrony from
       isolated coughs or handheld camera shake (bg_motion).
  3. Scrub video frames synced with the waveform cursor and ST gating heatmap.
  4. Record structured human clinical evaluations to:
     experiments/results/human_clinical_reviews.csv

Launch:
    streamlit run apps/clinical_review_gui.py
"""

import glob
import os
import tempfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import butter, medfilt, sosfiltfilt
import streamlit as st

from sttensor.eulerian import EulerianConfig, EulerianEngine
from sttensor.respiratory import (
    SelectiveRespiratoryConfig,
    SelectiveRespiratoryEstimator,
    _fast_gaussian,
    _fast_scharr,
)

REVIEW_CSV = os.path.join("experiments", "results", "human_clinical_reviews.csv")


@st.cache_data(show_spinner=False)
def load_dataset_catalog(data_root: str) -> pd.DataFrame:
    dtas = glob.glob(os.path.join(data_root, "**", "*.dta"), recursive=True)
    mp4s = glob.glob(os.path.join(data_root, "**", "*.mp4"), recursive=True)
    if not dtas or not mp4s:
        return pd.DataFrame()
    vmap = {os.path.splitext(os.path.basename(p))[0]: p for p in mp4s}
    meta = pd.read_stata(dtas[0])
    meta["video_path"] = meta["filename"].astype(str).map(vmap)
    meta = meta.dropna(subset=["video_path", "respiratory_rate"]).reset_index(drop=True)

    bench_path = os.path.join("experiments", "results", "mendeley_benchmark.csv")
    if os.path.exists(bench_path):
        bdf = pd.read_csv(bench_path)
        keep = [c for c in ["child_id", "rr_windowed_rpm", "rr_evm_signed", "sqi"] if c in bdf.columns]
        meta = meta.merge(bdf[keep], on="child_id", how="left")
        if "rr_windowed_rpm" in meta.columns:
            meta["abs_err"] = np.abs(meta["rr_windowed_rpm"] - meta["respiratory_rate"])
    return meta


@st.cache_data(show_spinner="Rendering real-time 4-panel diagnostic video...")
def render_diagnostic_video_bytes(
    video_path: str,
    max_seconds: float,
    gt_rpm: float,
    min_rpm: float,
    max_rpm: float,
    photometric_norm: str,
    bg_motion_comp: bool,
    pre_emphasis: float,
    cell_r: int,
    cell_c: int,
) -> Tuple[bytes, Dict[str, object]]:
    """Run SelectiveRespiratoryEstimator and render a browser-playable 4-panel WebM video."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    max_frames = int(round(fps * max_seconds))

    cfg = SelectiveRespiratoryConfig(
        fps=fps,
        min_rpm=min_rpm,
        max_rpm=max_rpm,
        photometric_norm=photometric_norm,
        bg_motion_comp=bg_motion_comp,
        pre_emphasis=pre_emphasis,
    )
    est = SelectiveRespiratoryEstimator(cfg)
    evm_engine = EulerianEngine(width=320, height=180)
    evm_cfg = EulerianConfig(
        alpha=28.0,
        tau=8.0,
        use_butterworth=True,
        fps=fps,
        f_low=min_rpm / 60.0,
        f_high=min(max_rpm / 60.0, 0.45 * fps),
        use_scharr=True,
        use_st_gating=True,
        signed_projection=True,
    )

    pw, ph = 480, 270
    frames_small: List[np.ndarray] = []
    mag_small: List[np.ndarray] = []
    gate_maps: List[np.ndarray] = []
    roi_boxes: List[Tuple[float, float, float, float]] = []
    prev_grad = None
    n = 0

    while n < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        est.process_frame(frame)
        small = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        frames_small.append(small)
        roi_boxes.append(est._roi_norm)

        # Selective-zone Eulerian magnification inside localized ROI
        x1 = int(est._roi_norm[0] * pw)
        y1 = int(est._roi_norm[1] * ph)
        x2 = min(pw, max(x1 + 32, int(est._roi_norm[2] * pw)))
        y2 = min(ph, max(y1 + 32, int(est._roi_norm[3] * ph)))
        roi_bgr = cv2.resize(small[y1:y2, x1:x2], (320, 180), interpolation=cv2.INTER_AREA)
        mag_roi, _, _, _, _, _ = evm_engine.process(roi_bgr, evm_cfg)
        mag_full = small.copy()
        mag_full[y1:y2, x1:x2] = cv2.resize(mag_roi, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
        mag_small.append(mag_full)

        g = cv2.cvtColor(cv2.resize(small, (240, 135)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx, gy = _fast_scharr(g)
        if prev_grad is not None:
            dx, dy = gx - prev_grad[0], gy - prev_grad[1]
            txx = _fast_gaussian(dx * dx, 5, 1.0)
            tyy = _fast_gaussian(dy * dy, 5, 1.0)
            txy = _fast_gaussian(dx * dy, 5, 1.0)
            tr = txx + tyy
            dl = np.hypot(txx - tyy, 2.0 * txy)
            lam1 = 0.5 * (tr + dl)
            coh = np.clip(dl / (tr + 1e-6), 0.0, 1.0)
            gate_maps.append((coh * np.sqrt(np.maximum(lam1, 0.0))).astype(np.float32))
        else:
            gate_maps.append(np.zeros_like(g, dtype=np.float32))
        prev_grad = (gx, gy)
        n += 1
    cap.release()

    res = est.estimate_rr()
    f_lo, f_hi = min_rpm / 60.0, max_rpm / 60.0
    vx_bp = est._bandpass_and_clean(np.array(est.evm_vx_trace[1:]), f_lo, f_hi)
    vy_bp = est._bandpass_and_clean(np.array(est.evm_vy_trace[1:]), f_lo, f_hi)
    _, evecs = np.linalg.eigh(np.cov(np.vstack([vx_bp, vy_bp])))
    v_pc1 = evecs[0, -1] * vx_bp + evecs[1, -1] * vy_bp
    lam1_desp = medfilt(np.array(est.lambda1_trace[1:], dtype=np.float64), kernel_size=3)
    lam1_bp = est._bandpass_and_clean(lam1_desp, f_lo, f_hi)

    raw_cx = np.stack(est.cell_vx_traces[1:], axis=0)
    raw_cy = np.stack(est.cell_vy_traces[1:], axis=0)
    cell_vx_bp = np.column_stack([est._bandpass_and_clean(raw_cx[:, c], f_lo, f_hi) for c in range(raw_cx.shape[1])])
    cell_vy_bp = np.column_stack([est._bandpass_and_clean(raw_cy[:, c], f_lo, f_hi) for c in range(raw_cy.shape[1])])

    f_band, p_evm_n, p_lam_f_n, p_lam_2f_n, p_fused_n = est._compute_window_spectra(
        vx_bp, vy_bp, lam1_desp, f_lo, f_hi, cell_vx_bp, cell_vy_bp
    )

    # Two-stage narrowband fundamental-tracked waveform ([0.65*f0, 1.45*f0])
    f0_hz = max(res["rr_windowed_rpm"] / 60.0, f_lo)
    nb_lo = max(f_lo, 0.65 * f0_hz)
    nb_hi = min(0.48 * fps, 1.45 * f0_hz)
    if nb_hi > nb_lo + 0.05 and len(v_pc1) > 24:
        nyq = 0.5 * fps
        sos_nb = butter(3, [nb_lo / nyq, nb_hi / nyq], btype="bandpass", output="sos")
        v_narrow = sosfiltfilt(sos_nb, v_pc1)
    else:
        v_narrow = v_pc1.copy()

    # Normalize waveforms for live scrolling oscilloscope panel
    v_wide_n = v_pc1 / (np.percentile(np.abs(v_pc1), 98) + 1e-9)
    v_nar_n = v_narrow / (np.percentile(np.abs(v_narrow), 98) + 1e-9)
    cell_idx = cell_r * 4 + cell_c
    c_sig = cell_vy_bp[:, cell_idx]
    c_norm = c_sig / (np.percentile(np.abs(c_sig), 98) + 1e-9)

    t_axis = np.arange(len(v_wide_n)) / fps
    f_gt = gt_rpm / 60.0
    phi = np.arctan2(np.sum(v_nar_n * np.sin(2 * np.pi * f_gt * t_axis)), np.sum(v_nar_n * np.cos(2 * np.pi * f_gt * t_axis)))
    gt_wave = 0.85 * np.cos(2 * np.pi * f_gt * t_axis - phi)

    # Encode 2x2 real-time diagnostic video as browser-native VP8 WebM
    tmp_path = os.path.join(tempfile.gettempdir(), f"sttensor_review_{os.getpid()}_{cell_idx}.webm")
    writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"VP80"), fps, (pw * 2, ph * 2))
    g_scale = float(np.percentile(np.stack(gate_maps[min(10, len(gate_maps) - 1):]), 99.0)) + 1e-6

    y_edges = np.linspace(int(0.06 * ph), int(0.94 * ph), 5, dtype=int)
    x_edges = np.linspace(int(0.06 * pw), int(0.94 * pw), 5, dtype=int)
    win_len = int(round(fps * 8.0))

    for i in range(1, len(frames_small)):
        rn = roi_boxes[i]
        rx1, ry1, rx2, ry2 = int(rn[0] * pw), int(rn[1] * ph), int(rn[2] * pw), int(rn[3] * ph)

        # Panel 1: Input + Auto ST-ROI + 4x4 grid + selected cell
        p1 = frames_small[i].copy()
        cv2.rectangle(p1, (rx1, ry1), (rx2, ry2), (0, 230, 80), 2)
        for ye in y_edges:
            cv2.line(p1, (x_edges[0], ye), (x_edges[-1], ye), (170, 170, 170), 1)
        for xe in x_edges:
            cv2.line(p1, (xe, y_edges[0]), (xe, y_edges[-1]), (170, 170, 170), 1)
        cv2.rectangle(p1, (x_edges[cell_c], y_edges[cell_r]), (x_edges[cell_c + 1], y_edges[cell_r + 1]), (0, 220, 255), 2)
        cv2.rectangle(p1, (0, 0), (pw, 26), (15, 15, 15), -1)
        cv2.putText(p1, f"1. Input + ROI + Cell({cell_r},{cell_c}) | t={i/fps:4.1f}s | GT={gt_rpm:.1f}", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 140), 1, cv2.LINE_AA)

        # Panel 2: Live ST Gating Map
        gm = (np.clip(gate_maps[i] / g_scale, 0.0, 1.0) * 255.0).astype(np.uint8)
        p2 = cv2.resize(cv2.applyColorMap(gm, cv2.COLORMAP_INFERNO), (pw, ph))
        cv2.rectangle(p2, (0, 0), (pw, 26), (15, 15, 15), -1)
        cv2.putText(p2, "2. Spatio-Temporal Gating (coh * sqrt(lam1))", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 160), 1, cv2.LINE_AA)

        # Panel 3: Live Selective-Zone Eulerian Magnification
        p3 = mag_small[i].copy()
        cv2.rectangle(p3, (rx1, ry1), (rx2, ry2), (0, 200, 255), 2)
        cv2.rectangle(p3, (0, 0), (pw, 26), (15, 15, 15), -1)
        cv2.putText(p3, f"3. Selective Eulerian Mag (ROI only) | Est={res['rr_windowed_rpm']:.1f} RPM", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 230, 255), 1, cv2.LINE_AA)

        # Panel 4: Live Scrolling Oscilloscope
        p4 = np.full((ph, pw, 3), 18, dtype=np.uint8)
        cv2.putText(p4, "4. Live Waveforms (8s): GT(red) Wide(grn) Narrow(blu) Cell(org)", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 235, 235), 1, cv2.LINE_AA)
        s0 = max(0, i - win_len)
        m = i - s0
        if m >= 2:
            xs = np.linspace(14, pw - 14, m).astype(np.int32)
            y_gt = (ph * 0.42 - np.clip(gt_wave[s0:i], -1.5, 1.5) * 48).astype(np.int32)
            y_wd = (ph * 0.42 - np.clip(v_wide_n[s0:i], -1.5, 1.5) * 48).astype(np.int32)
            y_nr = (ph * 0.42 - np.clip(v_nar_n[s0:i], -1.5, 1.5) * 48).astype(np.int32)
            y_cl = (ph * 0.80 - np.clip(c_norm[s0:i], -1.5, 1.5) * 34).astype(np.int32)
            cv2.polylines(p4, [np.stack([xs, y_gt], axis=1).reshape(-1, 1, 2)], False, (70, 70, 230), 1, cv2.LINE_AA)
            cv2.polylines(p4, [np.stack([xs, y_wd], axis=1).reshape(-1, 1, 2)], False, (70, 210, 90), 1, cv2.LINE_AA)
            cv2.polylines(p4, [np.stack([xs, y_nr], axis=1).reshape(-1, 1, 2)], False, (255, 190, 40), 2, cv2.LINE_AA)
            cv2.polylines(p4, [np.stack([xs, y_cl], axis=1).reshape(-1, 1, 2)], False, (40, 160, 255), 2, cv2.LINE_AA)

        writer.write(np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])]))

    writer.release()
    with open(tmp_path, "rb") as f:
        video_bytes = f.read()
    try:
        os.remove(tmp_path)
    except OSError:
        pass

    return video_bytes, {
        "fps": fps,
        "n_frames": n,
        "res": res,
        "v_pc1": v_pc1,
        "v_narrow": v_narrow,
        "lam1_bp": lam1_bp,
        "bg_motion": np.array(est.bg_motion_trace[1:], dtype=np.float64),
        "cell_vx_bp": cell_vx_bp,
        "cell_vy_bp": cell_vy_bp,
        "f_band_rpm": f_band * 60.0,
        "p_evm_n": p_evm_n,
        "p_lam_f_n": p_lam_f_n,
        "p_lam_2f_n": p_lam_2f_n,
        "p_fused_n": p_fused_n,
        "roi_norm": est._roi_norm,
    }


def draw_grid_overlay(rgb: np.ndarray, roi_norm: Tuple[float, float, float, float], cell_r: int, cell_c: int) -> np.ndarray:
    out = rgb.copy()
    h, w = out.shape[:2]
    # Draw auto-localized ROI box
    x1, y1, x2, y2 = int(roi_norm[0] * w), int(roi_norm[1] * h), int(roi_norm[2] * w), int(roi_norm[3] * h)
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 230, 100), 2)

    # Draw 4x4 cell bank grid & highlight selected cell
    y_edges = np.linspace(int(0.06 * h), int(0.94 * h), 5, dtype=int)
    x_edges = np.linspace(int(0.06 * w), int(0.94 * w), 5, dtype=int)
    for ye in y_edges:
        cv2.line(out, (x_edges[0], ye), (x_edges[-1], ye), (200, 200, 200), 1)
    for xe in x_edges:
        cv2.line(out, (xe, y_edges[0]), (xe, y_edges[-1]), (200, 200, 200), 1)

    cy0, cy1 = y_edges[cell_r], y_edges[cell_r + 1]
    cx0, cx1 = x_edges[cell_c], x_edges[cell_c + 1]
    cv2.rectangle(out, (cx0, cy0), (cx1, cy1), (255, 210, 0), 3)
    return out


def save_human_review(record: Dict[str, object]) -> None:
    os.makedirs(os.path.dirname(REVIEW_CSV), exist_ok=True)
    row_df = pd.DataFrame([record])
    if os.path.exists(REVIEW_CSV):
        prev = pd.read_csv(REVIEW_CSV)
        pd.concat([prev, row_df], ignore_index=True).to_csv(REVIEW_CSV, index=False)
    else:
        row_df.to_csv(REVIEW_CSV, index=False)


def main() -> None:
    st.set_page_config(page_title="sttensor Clinical Respiratory Review GUI", layout="wide")
    st.title("sttensor — Human-in-the-Loop Clinical Respiratory Inspection GUI")
    st.caption(
        "Inspect pediatric & neonatal respiratory videos, compare wideband vs. narrowband fundamental-tracked "
        "waveforms (double-cycle / 2f harmonic removal), inspect 4×4 upper-chest vs. abdomen cells, and log clinical reviews."
    )

    data_root = st.sidebar.text_input("Mendeley Dataset Folder", value=os.path.join("data", "mendeley_72dd3rkttf"))
    catalog = load_dataset_catalog(data_root)

    if catalog.empty:
        st.warning(f"No Mendeley dataset found under `{data_root}`. Check the folder path in the sidebar.")
        return

    # ------------------------------------------------------------------
    # Sidebar: Clinical Cohort Filters & Video Picker
    # ------------------------------------------------------------------
    st.sidebar.header("1. Subject Selection")
    age_filter = st.sidebar.selectbox(
        "Age Cohort",
        ["All (N=332)", "Neonates (<2 mo, high RR)", "Infants (2–11 mo)", "Children (12–59 mo)"],
    )
    subset = catalog.copy()
    if age_filter.startswith("Neonates"):
        subset = subset[subset["age"] < 2]
    elif age_filter.startswith("Infants"):
        subset = subset[(subset["age"] >= 2) & (subset["age"] < 12)]
    elif age_filter.startswith("Children"):
        subset = subset[subset["age"] >= 12]

    only_cough = st.sidebar.checkbox("Only Observed Cough", value=False)
    if only_cough and "cough_observed" in subset.columns:
        subset = subset[subset["cough_observed"] == "Yes"]

    only_outliers = st.sidebar.checkbox("Only High-Error Outliers (>10 RPM)", value=False)
    if only_outliers and "abs_err" in subset.columns:
        subset = subset[subset["abs_err"] > 10.0]

    if subset.empty:
        st.info("No videos match the selected filters.")
        return

    options = [
        f"ID-{int(r['child_id'])} | Age={int(r['age'])}m | GT={r['respiratory_rate']:.1f} RPM"
        + (f" | Est={r['rr_windowed_rpm']:.1f} | SQI={r['sqi']:.2f}" if "rr_windowed_rpm" in r and pd.notna(r["rr_windowed_rpm"]) else "")
        for _, r in subset.iterrows()
    ]
    sel_idx = st.sidebar.selectbox(f"Select Video ({len(subset)} matched)", range(len(options)), format_func=lambda i: options[i])
    row = subset.iloc[sel_idx]
    gt_rpm = float(row["respiratory_rate"])
    age_m = float(row["age"])

    # ------------------------------------------------------------------
    # Sidebar: Signal Processing & Neonate-Aware Band Controls
    # ------------------------------------------------------------------
    st.sidebar.header("2. Filter & Inspection Controls")
    band_preset = st.sidebar.selectbox(
        "Frequency Band Preset",
        ["Pediatric Standard (14–100 RPM)", "Neonate High-RR (25–115 RPM)", "Adult / Slow (6–40 RPM)", "Custom"],
        index=1 if age_m < 2 else 0,
    )
    if band_preset.startswith("Neonate"):
        min_rpm, max_rpm = 25.0, 115.0
    elif band_preset.startswith("Pediatric"):
        min_rpm, max_rpm = 14.0, 100.0
    elif band_preset.startswith("Adult"):
        min_rpm, max_rpm = 6.0, 40.0
    else:
        min_rpm = st.sidebar.slider("Min RPM", 6.0, 40.0, 14.0, 1.0)
        max_rpm = st.sidebar.slider("Max RPM", 50.0, 130.0, 105.0, 1.0)

    max_seconds = st.sidebar.slider("Seconds to Analyze", 15.0, 60.0, 30.0, 5.0)
    photometric_norm = st.sidebar.selectbox("Photometric Normalization", ["mean_ratio", "none"], index=0)
    bg_motion_comp = st.sidebar.checkbox("Background Camera-Motion Subtraction", value=True)
    pre_emphasis = st.sidebar.slider("High-RR Pre-Emphasis (f^γ)", 0.0, 0.5, 0.25, 0.05)

    st.sidebar.header("3. 4×4 Cell Inspector (Chest vs. Abdomen)")
    cell_r = st.sidebar.slider("Cell Row (0=Top, 3=Bottom)", 0, 3, 1)
    cell_c = st.sidebar.slider("Cell Col (0=Left, 3=Right)", 0, 3, 1)
    cell_idx = cell_r * 4 + cell_c

    # Run analysis & render real playable 4-panel WebM diagnostic video
    video_bytes, data = render_diagnostic_video_bytes(
        str(row["video_path"]), max_seconds, gt_rpm, min_rpm, max_rpm,
        photometric_norm, bg_motion_comp, pre_emphasis, cell_r, cell_c,
    )
    res = data["res"]
    fps = float(data["fps"])

    # ------------------------------------------------------------------
    # Top KPI Strip
    # ------------------------------------------------------------------
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Dataset GT (Expert Panel)", f"{gt_rpm:.1f} RPM")
    c2.metric("Windowed SNR-Med (f+2f)", f"{res['rr_windowed_rpm']:.1f} RPM", delta=f"{res['rr_windowed_rpm'] - gt_rpm:+.1f}")
    c3.metric("Cross-Spectral EVM", f"{res['rr_evm_rpm']:.1f} RPM", delta=f"{res['rr_evm_rpm'] - gt_rpm:+.1f}")
    c4.metric("Causal Goertzel", f"{res['rr_online_goertzel_rpm']:.1f} RPM", delta=f"{res['rr_online_goertzel_rpm'] - gt_rpm:+.1f}")
    c5.metric("Signal Quality (SQI)", f"{res['sqi']:.2f}", help=">= 0.42 corresponds to 80% coverage (2.86 RPM MAE)")
    c6.metric("Clinical Metadata", f"{int(age_m)} mo | Cough: {row.get('cough_observed', 'N/A')}")

    # ------------------------------------------------------------------
    # Row 1: Real Playable 4-Panel Diagnostic Video + Original Raw Video Tab
    # ------------------------------------------------------------------
    tab_diag, tab_raw = st.tabs(["Real-Time 4-Panel Diagnostic Video (Play / Pause / Slow-Mo)", "Original Full-HD Clinical MP4"])
    with tab_diag:
        st.video(video_bytes, format="video/webm")
        st.caption(
            "Use the native video player controls to Play, Pause, or slow down playback (0.5×) "
            "to watch the chest & abdomen motion in real time alongside the ST gating map, selective Eulerian magnification, and live scrolling waveforms."
        )
    with tab_raw:
        st.video(str(row["video_path"]))

    # ------------------------------------------------------------------
    # Row 2: Interactive Plotly Waveforms (Double-Cycle Diagnostic!)
    # ------------------------------------------------------------------
    t_axis = np.arange(len(data["v_pc1"])) / fps
    v_wide = data["v_pc1"] / (np.percentile(np.abs(data["v_pc1"]), 98) + 1e-9)
    v_nar = data["v_narrow"] / (np.percentile(np.abs(data["v_narrow"]), 98) + 1e-9)
    cell_sig = data["cell_vy_bp"][:, cell_idx]
    cell_norm = cell_sig / (np.percentile(np.abs(cell_sig), 98) + 1e-9)

    # Phase-aligned dataset GT reference cadence
    f_gt = gt_rpm / 60.0
    phi = np.arctan2(np.sum(v_nar * np.sin(2 * np.pi * f_gt * t_axis)), np.sum(v_nar * np.cos(2 * np.pi * f_gt * t_axis)))
    gt_wave = 0.85 * np.cos(2 * np.pi * f_gt * t_axis - phi)

    fig_w = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.46, 0.30, 0.24],
        subplot_titles=(
            "1. Wideband EVM (shows 2f / diaphragmatic double-cycles) vs. Narrowband Fundamental-Tracked vs. GT Cadence",
            f"2. Single 4×4 Cell ({cell_r}, {cell_c}) Velocity — compare upper chest vs. abdomen phase",
            "3. Background Camera Shake (bg_motion) — spikes here indicate handheld motion, NOT breathing",
        ),
    )
    fig_w.add_trace(go.Scatter(x=t_axis, y=gt_wave, name=f"GT Reference Cadence ({gt_rpm:.1f} RPM)", line=dict(color="#c62828", dash="dash", width=1.4)), row=1, col=1)
    fig_w.add_trace(go.Scatter(x=t_axis, y=v_wide, name="Wideband Signed EVM (14–100 RPM)", line=dict(color="#2e7d32", width=1.5), opacity=0.65), row=1, col=1)
    fig_w.add_trace(go.Scatter(x=t_axis, y=v_nar, name="Narrowband Fundamental-Tracked [0.65f₀, 1.45f₀]", line=dict(color="#0d47a1", width=2.3)), row=1, col=1)

    fig_w.add_trace(go.Scatter(x=t_axis, y=cell_norm, name=f"Cell ({cell_r},{cell_c}) v_y", line=dict(color="#ef6c00", width=1.7)), row=2, col=1)
    fig_w.add_trace(go.Scatter(x=t_axis, y=data["bg_motion"], name="Background Camera Shake", line=dict(color="#6a1b9a", width=1.4), fill="tozeroy"), row=3, col=1)

    fig_w.update_layout(height=580, margin=dict(l=30, r=20, t=40, b=30), legend=dict(orientation="h", y=1.06))
    fig_w.update_xaxes(title_text="Time (s)", row=3, col=1)
    st.plotly_chart(fig_w, use_container_width=True)

    # ------------------------------------------------------------------
    # Row 3: Interactive Spectrum (f, 2f, and GT)
    # ------------------------------------------------------------------
    fig_s = go.Figure()
    rpm_x = data["f_band_rpm"]
    fig_s.add_trace(go.Scatter(x=rpm_x, y=data["p_evm_n"], name=f"Cross-Spectral EVM ({res['rr_evm_rpm']:.1f} RPM)", line=dict(color="#1b5e20", width=2)))
    fig_s.add_trace(go.Scatter(x=rpm_x, y=data["p_lam_f_n"], name="Despiked λ₁(f)", line=dict(color="#fb8c00", dash="dash", width=1.5)))
    fig_s.add_trace(go.Scatter(x=rpm_x, y=data["p_lam_2f_n"], name="Despiked λ₁(2f→f)", line=dict(color="#8e24aa", dash="dot", width=1.4)))
    fig_s.add_trace(go.Scatter(x=rpm_x, y=data["p_fused_n"], name=f"Gated Fused f+2f ({res['rr_fused_rpm']:.1f} RPM)", line=dict(color="#0d47a1", width=2.5)))
    fig_s.add_vline(x=gt_rpm, line_color="#c62828", line_dash="dashdot", line_width=2, annotation_text=f"GT={gt_rpm:.1f}")
    if 2.0 * gt_rpm <= max_rpm:
        fig_s.add_vline(x=2.0 * gt_rpm, line_color="#c62828", line_dash="dot", line_width=1.2, annotation_text=f"2×GT={2*gt_rpm:.1f}")
    fig_s.update_layout(
        title="Spectral Decomposition (Zoom to Inspect Fundamental f vs. 2f Harmonic)",
        xaxis_title="Respiratory Rate (RPM)",
        yaxis_title="Normalized PSD",
        height=340,
        margin=dict(l=30, r=20, t=45, b=30),
    )
    st.plotly_chart(fig_s, use_container_width=True)

    # ------------------------------------------------------------------
    # Row 4: Human Clinical Evaluation & Annotation Logger
    # ------------------------------------------------------------------
    st.subheader("Human Clinical Evaluation Log")
    with st.form("clinical_review_form"):
        fc1, fc2, fc3 = st.columns(3)
        finding = fc1.selectbox(
            "Observed Waveform Phenomenon",
            [
                "Clean single-peak breathing",
                "Diaphragmatic / thoraco-abdominal double cycle",
                "2f harmonic bump (removed by narrowband)",
                "Cough / crying / agitation burst",
                "Handheld camera shake / exposure artifact",
                "Unclear / occluded chest",
            ],
        )
        human_rr = fc2.number_input("Human Visual Count (optional, RPM)", min_value=0.0, max_value=140.0, value=float(gt_rpm), step=0.5)
        quality_ok = fc3.selectbox("Clinically Usable Signal?", ["Yes", "Borderline", "No (Abstain)"])
        notes = st.text_input("Clinical / Signal Notes", placeholder="e.g., upper chest lags abdomen by ~0.3s; cough burst at t=14s")
        submitted = st.form_submit_button("Save Human Evaluation")
        if submitted:
            save_human_review({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "child_id": int(row["child_id"]),
                "age_months": age_m,
                "gt_rpm": gt_rpm,
                "est_windowed_rpm": round(res["rr_windowed_rpm"], 2),
                "sqi": round(res["sqi"], 3),
                "finding": finding,
                "human_rr": human_rr,
                "clinically_usable": quality_ok,
                "notes": notes,
            })
            st.success(f"Saved review for ID-{int(row['child_id'])} to `{REVIEW_CSV}`.")

    if os.path.exists(REVIEW_CSV):
        with st.expander("View Logged Human Evaluations"):
            st.dataframe(pd.read_csv(REVIEW_CSV), use_container_width=True)


if __name__ == "__main__":
    main()
