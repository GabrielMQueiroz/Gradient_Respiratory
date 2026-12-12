"""
Generate a 4-panel clinical video example and matching publication walkthrough figure
demonstrating Selective Spatio-Temporal Gradient Gating + Eulerian Magnification +
Asymmetric (f + 2f) Eigenvalue Harmonic Fusion on a real Mendeley pediatric video.

Outputs:
  - videos/clinical_selective_respiratory_ID1309.mp4
  - experiments/figures/fig09_clinical_video_walkthrough.png
  - experiments/figures/fig09_clinical_video_walkthrough.pdf
"""

import glob
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import medfilt

from sttensor.eulerian import EulerianConfig, EulerianEngine
from sttensor.respiratory import (
    SelectiveRespiratoryConfig,
    SelectiveRespiratoryEstimator,
    _fast_gaussian,
    _fast_scharr,
    _resize_gray,
)
from sttensor.benchmarks import setup_publication_style


def main() -> None:
    setup_publication_style()
    data_root = os.path.join("data", "mendeley_72dd3rkttf")
    child_id = "ID-1309"
    gt_rpm = 39.0

    matches = glob.glob(os.path.join(data_root, "**", child_id, "*.mp4"), recursive=True)
    if not matches:
        raise FileNotFoundError(f"Could not find {child_id} video under {data_root}")
    video_path = matches[0]

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duration_sec = 20.0
    n_frames = int(round(fps * duration_sec))

    est = SelectiveRespiratoryEstimator(
        SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0)
    )
    evm_engine = EulerianEngine(width=320, height=240)
    evm_cfg = EulerianConfig(
        alpha=30.0,
        tau=8.0,
        use_butterworth=True,
        fps=fps,
        f_low=0.25,
        f_high=1.60,
        use_scharr=True,
        use_st_gating=True,
        signed_projection=True,
    )

    frames_raw = []
    roi_boxes = []
    gate_maps = []
    mag_frames = []

    prev_roi = None
    prev_grad = None

    for _ in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break
        est.process_frame(frame)
        H, W = frame.shape[:2]
        x1n, y1n, x2n, y2n = est._roi_norm
        x1, y1 = int(x1n * W), int(y1n * H)
        x2, y2 = max(x1 + 32, int(x2n * W)), max(y1 + 32, int(y2n * H))
        x2, y2 = min(W, x2), min(H, y2)

        roi_bgr = cv2.resize(frame[y1:y2, x1:x2], (320, 240), interpolation=cv2.INTER_AREA)
        mag_roi, _, _, _, _, _ = evm_engine.process(roi_bgr, evm_cfg)

        # Compute clean ST gating visualization map inside ROI
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx, gy = _fast_scharr(roi_gray)
        if prev_grad is not None:
            dx = gx - prev_grad[0]
            dy = gy - prev_grad[1]
            txx = _fast_gaussian(dx * dx, 5, 1.0)
            tyy = _fast_gaussian(dy * dy, 5, 1.0)
            txy = _fast_gaussian(dx * dy, 5, 1.0)
            tr = txx + tyy
            dl = np.hypot(txx - tyy, 2.0 * txy)
            lam1 = 0.5 * (tr + dl)
            coh = np.clip(dl / (tr + 1e-6), 0.0, 1.0)
            gmap = coh * np.sqrt(np.maximum(lam1, 0.0))
        else:
            gmap = np.zeros_like(roi_gray)
        prev_grad = (gx, gy)

        # Paste selective magnified ROI back into a copy of the frame
        mag_full = frame.copy()
        mag_resized = cv2.resize(mag_roi, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
        mag_full[y1:y2, x1:x2] = mag_resized

        frames_raw.append(frame)
        roi_boxes.append((x1, y1, x2, y2))
        gate_maps.append(gmap)
        mag_frames.append(mag_full)

    cap.release()

    res = est.estimate_rr()
    f_low, f_high = 14.0 / 60.0, 100.0 / 60.0
    vx_bp = est._bandpass_and_clean(np.array(est.evm_vx_trace[1:]), f_low, f_high)
    vy_bp = est._bandpass_and_clean(np.array(est.evm_vy_trace[1:]), f_low, f_high)
    _, evecs = np.linalg.eigh(np.cov(np.vstack([vx_bp, vy_bp])))
    v_primary = evecs[0, -1] * vx_bp + evecs[1, -1] * vy_bp
    lam1_despiked = medfilt(np.array(est.lambda1_trace[1:], dtype=np.float64), kernel_size=3)
    lam1_bp = est._bandpass_and_clean(lam1_despiked, f_low, f_high)

    raw_cx = np.stack(est.cell_vx_traces[1:], axis=0)
    raw_cy = np.stack(est.cell_vy_traces[1:], axis=0)
    cell_vx_bp = np.column_stack([est._bandpass_and_clean(raw_cx[:, c], f_low, f_high) for c in range(raw_cx.shape[1])])
    cell_vy_bp = np.column_stack([est._bandpass_and_clean(raw_cy[:, c], f_low, f_high) for c in range(raw_cy.shape[1])])

    f_band, p_evm_n, p_lam_f_n, p_lam_2f_n, p_fused_n = est._compute_window_spectra(
        vx_bp, vy_bp, lam1_despiked, f_low, f_high, cell_vx_bp, cell_vy_bp
    )

    # Normalize traces for clean plotting
    v_norm = v_primary / (np.percentile(np.abs(v_primary), 98) + 1e-9)
    l_norm = lam1_bp / (np.percentile(np.abs(lam1_bp), 98) + 1e-9)

    # ------------------------------------------------------------------
    # 1. Write 4-panel MP4 video (1280x720)
    # ------------------------------------------------------------------
    os.makedirs("videos", exist_ok=True)
    out_video = os.path.join("videos", f"clinical_selective_respiratory_{child_id}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video, fourcc, fps, (1280, 720))

    pw, ph = 640, 360
    g_scale = float(np.percentile(np.stack(gate_maps[10:]), 99.0)) + 1e-6

    for i in range(1, len(frames_raw)):
        x1, y1, x2, y2 = roi_boxes[i]

        # Panel 1: Original + localized ROI
        p1 = frames_raw[i].copy()
        cv2.rectangle(p1, (x1, y1), (x2, y2), (0, 230, 80), 4)
        p1 = cv2.resize(p1, (pw, ph))
        cv2.putText(p1, f"1. Input + Auto ST-ROI ({child_id}, GT={gt_rpm:.1f} RPM)", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 100), 2)

        # Panel 2: ST Gradient Gating Map (inferno)
        gm = np.clip(gate_maps[i] / g_scale, 0.0, 1.0)
        gm_u8 = (gm * 255.0).astype(np.uint8)
        gm_color = cv2.applyColorMap(gm_u8, cv2.COLORMAP_INFERNO)
        p2 = cv2.resize(gm_color, (pw, ph))
        cv2.putText(p2, "2. Spatio-Temporal Gating: coh * sqrt(lambda1)", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

        # Panel 3: Selective-Zone Eulerian Magnification
        p3 = mag_frames[i].copy()
        cv2.rectangle(p3, (x1, y1), (x2, y2), (255, 190, 0), 3)
        p3 = cv2.resize(p3, (pw, ph))
        cv2.putText(p3, f"3. Selective Eulerian Mag (ROI only, Est={res['rr_fused_rpm']:.1f} RPM)", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 220, 80), 2)

        # Panel 4: Live scrolling waveform canvas
        p4 = np.full((ph, pw, 3), 20, dtype=np.uint8)
        cv2.putText(p4, "4. Selective Signals: Signed EVM (cyan) & lambda1 (orange)", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
        cv2.putText(
            p4,
            f"GT: {gt_rpm:.1f} | SignedEVM: {res['rr_evm_rpm']:.1f} | Fused(f+2f): {res['rr_fused_rpm']:.1f} RPM",
            (12, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (140, 255, 160),
            1,
        )
        # Draw last 10 seconds of waveforms
        win = min(i, int(10 * fps))
        idx_start = max(0, i - win)
        xs = np.linspace(20, pw - 20, max(win, 2)).astype(np.int32)
        if win >= 2:
            yv = (ph * 0.48 - np.clip(v_norm[idx_start:i], -1.5, 1.5) * 65).astype(np.int32)
            yl = (ph * 0.78 - np.clip(l_norm[idx_start:i], -1.5, 1.5) * 45).astype(np.int32)
            pts_v = np.stack([xs[:len(yv)], yv], axis=1).reshape(-1, 1, 2)
            pts_l = np.stack([xs[:len(yl)], yl], axis=1).reshape(-1, 1, 2)
            cv2.polylines(p4, [pts_v], False, (255, 220, 40), 2, cv2.LINE_AA)
            cv2.polylines(p4, [pts_l], False, (60, 160, 255), 2, cv2.LINE_AA)

        top = np.hstack([p1, p2])
        bot = np.hstack([p3, p4])
        writer.write(np.vstack([top, bot]))

    writer.release()
    print(f"Saved clinical video example to {out_video}")

    # ------------------------------------------------------------------
    # 2. Save Publication-Quality 4-Panel Walkthrough Figure for Paper
    # ------------------------------------------------------------------
    mid = min(len(frames_raw) - 1, int(fps * 10))
    x1, y1, x2, y2 = roi_boxes[mid]

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: Frame + Auto ST-ROI
    ax = axes[0, 0]
    rgb_mid = cv2.cvtColor(frames_raw[mid], cv2.COLOR_BGR2RGB)
    ax.imshow(rgb_mid)
    rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.5, edgecolor="#00e676", facecolor="none", linestyle="--")
    ax.add_patch(rect)
    ax.set_title(f"A. Clinical Video Frame & Auto ST-ROI ({child_id}, GT = {gt_rpm:.1f} RPM)", fontweight="bold")
    ax.axis("off")

    # Panel B: Spatio-Temporal Gating Map inside ROI
    ax = axes[0, 1]
    mean_gmap = np.mean(np.stack(gate_maps[15:]), axis=0)
    im = ax.imshow(mean_gmap / (np.percentile(mean_gmap, 99.5) + 1e-6), cmap="inferno", vmin=0, vmax=1)
    ax.set_title("B. Selective Spatio-Temporal Gating Map (coh $\\cdot \\sqrt{\\lambda_1}$)", fontweight="bold")
    ax.axis("off")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Normalized Motion Weight")

    # Panel C: Extracted Waveforms (Signed EVM & Despiked lambda1) + Dataset GT Cadence Reference
    ax = axes[1, 0]
    t = np.arange(len(v_norm)) / fps
    f_gt_hz = gt_rpm / 60.0
    # Phase-align a unit reference sinusoid at exact dataset GT frequency (39.0 RPM) to v_norm
    c_cos = float(np.sum(v_norm * np.cos(2.0 * np.pi * f_gt_hz * t)))
    c_sin = float(np.sum(v_norm * np.sin(2.0 * np.pi * f_gt_hz * t)))
    phi_gt = np.arctan2(c_sin, c_cos)
    gt_ref_wave = 0.72 * np.cos(2.0 * np.pi * f_gt_hz * t - phi_gt)

    # Mark exact GT breath-peak cadence ticks (T = 60 / GT_RPM)
    t_period = 60.0 / gt_rpm
    t0_peak = (phi_gt / (2.0 * np.pi * f_gt_hz)) % t_period
    for tk in np.arange(t0_peak, duration_sec, t_period):
        ax.axvline(tk, color="#c62828", linestyle=":", linewidth=0.75, alpha=0.35)

    ax.plot(t, gt_ref_wave, color="#c62828", linestyle="--", linewidth=1.35, alpha=0.85,
            label=f"Dataset GT Reference Cadence ({gt_rpm:.1f} RPM, $T$={t_period:.2f} s)")
    ax.plot(t, v_norm, color="#1b5e20", linewidth=1.6, label="Signed Gradient-Projected EVM ($v_{\\mathrm{PC1}}$)")
    ax.plot(t, l_norm * 0.75 - 2.3, color="#e65100", linewidth=1.4, label="Despiked Eigenvalue Shift ($\\lambda_1$, offset)")
    ax.set_xlim(0, duration_sec)
    ax.set_ylim(-3.4, 1.85)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized Amplitude")
    ax.set_title("C. Waveforms vs. Dataset GT Cadence (20 s)", fontweight="bold")
    ax.legend(frameon=True, fontsize=7.8, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.3)

    # Panel D: Asymmetric (f + 2f) Harmonic Spectral Fusion
    ax = axes[1, 1]
    rpm_axis = f_band * 60.0
    ax.plot(rpm_axis, p_evm_n, color="#1b5e20", linewidth=1.8, alpha=0.85, label=f"Signed EVM ($f$, peak={res['rr_evm_rpm']:.1f} RPM)")
    ax.plot(rpm_axis, p_lam_f_n, color="#fb8c00", linestyle="--", linewidth=1.4, label=f"Despiked $\\lambda_1(f)$ (peak={res['rr_lambda1_f_rpm']:.1f} RPM)")
    ax.plot(rpm_axis, p_lam_2f_n, color="#8e24aa", linestyle=":", linewidth=1.4, label=f"Despiked $\\lambda_1(2f \\to f)$")
    ax.plot(rpm_axis, p_fused_n, color="#0d47a1", linewidth=2.2, label=f"Fused ($f+2f$, peak={res['rr_fused_rpm']:.1f} RPM)")
    ax.axvline(gt_rpm, color="#c62828", linestyle="-.", linewidth=1.5, label=f"Expert Panel GT = {gt_rpm:.1f} RPM")
    ax.set_xlim(14, 95)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Respiratory Rate (RPM)")
    ax.set_ylabel("Normalized Power Spectral Density")
    ax.set_title("D. Spectral Fusion: Signed EVM + $\\lambda_1(f + 2f)$", fontweight="bold")
    ax.legend(frameon=True, fontsize=8, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(
        f"End-to-End Clinical Walkthrough on Mendeley Pediatric Subject {child_id} (Age: 6 mo, GT = {gt_rpm:.1f} RPM)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_dir = os.path.join("experiments", "figures")
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, "fig09_clinical_video_walkthrough.png")
    pdf_path = os.path.join(out_dir, "fig09_clinical_video_walkthrough.pdf")
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved walkthrough figure to {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
