"""
Generate two slow, crisp, publication-styled, privacy-preserving animated GIFs
for README.md comparing:
  - Legacy Default EulerianEngine (Dual-IIR baseline, v0.1.1)
  - Proposed Selective ST-EVM + Asymmetric (f + 2f) Eigenvalue Fusion (v0.2.0)
  - Expert Panel Ground-Truth Cadence (Mendeley DOI: 10.17632/72dd3rkttf.2)

Uses ONLY anonymized traces, spectra, and abstract 4x4 cell energy grids
(zero raw infant imagery / zero identifiable pixels).

Outputs:
  - docs/assets/clinical_traces_demo.gif
  - docs/assets/multiregime_traces_demo.gif
"""

import glob
import os
from typing import Dict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.signal import butter, medfilt, sosfiltfilt, welch

from sttensor.eulerian import EulerianConfig, EulerianEngine
from sttensor.respiratory import (
    SelectiveRespiratoryConfig,
    SelectiveRespiratoryEstimator,
)


def _norm_clip(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.median(x)
    scale = float(np.percentile(np.abs(x), 97)) + 1e-9
    return np.clip(x / scale, -1.6, 1.6)


def _legacy_peak_rpm(sig: np.ndarray, fps: float, min_rpm: float = 14.0, max_rpm: float = 100.0):
    x = np.asarray(sig, dtype=np.float64)
    x = x - np.median(x)
    mad = float(np.median(np.abs(x))) * 1.4826 + 1e-9
    x = np.clip(x, -3.5 * mad, 3.5 * mad)
    nyq = 0.5 * fps
    sos = butter(3, [(min_rpm / 60.0) / nyq, (max_rpm / 60.0) / nyq], btype="bandpass", output="sos")
    x_bp = sosfiltfilt(sos, x) if len(x) > 24 else x
    nperseg = min(len(x_bp), max(64, int(fps * 16)))
    freqs, psd = welch(x_bp, fs=fps, window="hann", nperseg=nperseg, noverlap=nperseg // 2, nfft=2048)
    band = (freqs >= min_rpm / 60.0) & (freqs <= max_rpm / 60.0)
    peak_rpm = float(freqs[band][int(np.argmax(psd[band]))] * 60.0)
    return x_bp, freqs[band] * 60.0, psd[band] / (np.max(psd[band]) + 1e-12), peak_rpm


def extract_comparison_traces(video_path: str, max_seconds: float = 24.0) -> Dict[str, object]:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    max_frames = int(round(fps * max_seconds))

    legacy_eng = EulerianEngine(width=240, height=135)
    legacy_cfg = EulerianConfig()
    legacy_trace = []

    est = SelectiveRespiratoryEstimator(
        SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0)
    )

    n = 0
    while n < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        small = cv2.resize(frame, (240, 135), interpolation=cv2.INTER_AREA)
        _, _, _, ms, _, _ = legacy_eng.process(small, legacy_cfg)
        legacy_trace.append(ms)
        est.process_frame(frame)
        n += 1
    cap.release()

    res = est.estimate_rr()
    f_lo, f_hi = 14.0 / 60.0, 100.0 / 60.0

    # Legacy Default EVM trace & PSD
    leg_bp, leg_rpm_axis, leg_psd_n, leg_peak = _legacy_peak_rpm(np.array(legacy_trace[1:]), fps)

    # Proposed Selective ST-EVM trace & spectrum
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

    f_band, p_evm_n, p_lam_f_n, _, p_fused_n = est._compute_window_spectra(
        vx_bp, vy_bp, lam1_desp, f_lo, f_hi, cell_vx_bp, cell_vy_bp
    )

    # Fundamental-tracked clean waveform around detected f0 ([0.65 f0, 1.45 f0])
    f0_hz = max(res["rr_windowed_rpm"] / 60.0, f_lo)
    nyq = 0.5 * fps
    sos_nb = butter(3, [max(f_lo, 0.65 * f0_hz) / nyq, min(0.48 * fps, 1.45 * f0_hz) / nyq], btype="bandpass", output="sos")
    v_prop = sosfiltfilt(sos_nb, v_pc1)

    cell_energy = np.sqrt(cell_vx_bp ** 2 + cell_vy_bp ** 2)

    return {
        "fps": fps,
        "res": res,
        "legacy_peak_rpm": leg_peak,
        "legacy_wave": _norm_clip(leg_bp),
        "proposed_wave": _norm_clip(v_prop),
        "lam1_wave": _norm_clip(lam1_bp),
        "cell_energy": cell_energy,
        "f_band_rpm": f_band * 60.0,
        "leg_rpm_axis": leg_rpm_axis,
        "leg_psd_n": leg_psd_n,
        "p_fused_n": p_fused_n,
        "p_lam_f_n": p_lam_f_n,
    }


def fig_to_pil(fig: plt.Figure) -> Image.Image:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf[:, :, :3])


def build_single_subject_gif(data: Dict[str, object], gt_rpm: float, out_path: str) -> None:
    fps = float(data["fps"])
    res = data["res"]
    w_leg = data["legacy_wave"]
    w_prop = data["proposed_wave"]
    w_lam = data["lam1_wave"]
    ce = data["cell_energy"]
    t_all = np.arange(len(w_prop)) / fps

    f_gt = gt_rpm / 60.0
    phi = np.arctan2(np.sum(w_prop * np.sin(2 * np.pi * f_gt * t_all)), np.sum(w_prop * np.cos(2 * np.pi * f_gt * t_all)))
    gt_wave = 0.85 * np.cos(2 * np.pi * f_gt * t_all - phi)

    ce_scale = float(np.percentile(ce, 98)) + 1e-9
    frames_pil = []
    # Calm, readable pace: 40 frames across 14s, 250ms per frame (~10s loop)
    indices = np.linspace(int(6 * fps), len(w_prop) - 1, 40, dtype=int)
    win_sec = 8.0

    # Okabe-Ito publication light palette
    C_BG = "#ffffff"
    C_PANEL = "#f8fafc"
    C_TEXT = "#0f172a"
    C_MUTED = "#64748b"
    C_LEG = "#94a3b8"     # Legacy Default EVM (muted slate)
    C_PROP = "#0072b2"    # Proposed Selective ST-EVM (deep ocean blue)
    C_GT = "#d55e00"      # Dataset GT Cadence (vermilion)
    C_LAM = "#009e73"     # Eigenvalue shift lambda1 (teal green)

    for idx in indices:
        t_now = idx / fps
        t_start = max(0.0, t_now - win_sec)
        i0 = max(0, int(round(t_start * fps)))

        fig = plt.figure(figsize=(9.4, 5.4), dpi=120, facecolor=C_BG)
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25], width_ratios=[1.0, 1.6], hspace=0.40, wspace=0.26)

        # Panel 1: Abstract 4x4 Cell Motion Energy (zero raw imagery)
        ax1 = fig.add_subplot(gs[0, 0], facecolor=C_PANEL)
        grid_now = np.mean(ce[max(0, idx - 12):idx + 1], axis=0).reshape(4, 4) / ce_scale
        ax1.imshow(np.clip(grid_now, 0, 1), cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
        ax1.set_xticks(range(4))
        ax1.set_yticks(range(4))
        ax1.set_xticklabels(["C0", "C1", "C2", "C3"], color=C_TEXT, fontsize=8)
        ax1.set_yticklabels(["R0", "R1", "R2", "R3"], color=C_TEXT, fontsize=8)
        ax1.set_title("1. Anonymized 4×4 Cell Energy", color=C_TEXT, fontsize=9.2, fontweight="bold")

        # Panel 2: Legacy Default EVM vs Proposed Selective ST-EVM Spectrum
        ax2 = fig.add_subplot(gs[0, 1], facecolor=C_PANEL)
        ax2.plot(data["leg_rpm_axis"], data["leg_psd_n"], color=C_LEG, linewidth=1.0, linestyle=":", label=f"Legacy Default EVM ({data['legacy_peak_rpm']:.1f} RPM)")
        ax2.plot(data["f_band_rpm"], data["p_lam_f_n"], color=C_LAM, linewidth=0.9, linestyle="--", alpha=0.85, label="Eigenvalue Shift λ₁(f)")
        ax2.plot(data["f_band_rpm"], data["p_fused_n"], color=C_PROP, linewidth=1.45, label=f"Proposed ST-EVM + f+2f ({res['rr_windowed_rpm']:.1f} RPM)")
        ax2.axvline(gt_rpm, color=C_GT, linestyle="-.", linewidth=1.15, label=f"Expert Panel GT ({gt_rpm:.1f} RPM)")
        ax2.set_xlim(14, 95)
        ax2.set_ylim(0, 1.38)
        ax2.set_xlabel("Respiratory Rate (RPM)", color=C_TEXT, fontsize=8)
        ax2.set_ylabel("Norm. PSD", color=C_TEXT, fontsize=8)
        ax2.tick_params(colors=C_MUTED, labelsize=7.8)
        ax2.set_title("2. Spectrum: Legacy EVM vs. Proposed Method", color=C_TEXT, fontsize=9.2, fontweight="bold")
        ax2.legend(fontsize=6.8, loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=0.95)
        ax2.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")

        # Panel 3: Live Scrolling Traces (thin, crisp lines + legend above data)
        ax3 = fig.add_subplot(gs[1, :], facecolor=C_PANEL)
        ts = t_all[i0:idx + 1]
        ax3.plot(ts, gt_wave[i0:idx + 1], color=C_GT, linestyle="--", linewidth=0.95, alpha=0.85, label=f"GT Cadence ({gt_rpm:.1f} RPM)")
        ax3.plot(ts, w_leg[i0:idx + 1], color=C_LEG, linewidth=0.9, alpha=0.85, label=f"Legacy Default EVM ({data['legacy_peak_rpm']:.1f} RPM)")
        ax3.plot(ts, w_prop[i0:idx + 1], color=C_PROP, linewidth=1.35, label=f"Proposed Selective ST-EVM ({res['rr_windowed_rpm']:.1f} RPM)")
        ax3.plot(ts, w_lam[i0:idx + 1] * 0.55 - 2.1, color=C_LAM, linewidth=1.0, label="Despiked Eigenvalue λ₁(t) (offset)")
        ax3.set_xlim(t_start, t_start + win_sec)
        ax3.set_ylim(-3.1, 2.35)
        ax3.set_xlabel("Time (s)", color=C_TEXT, fontsize=8.2)
        ax3.set_ylabel("Norm. Amplitude", color=C_TEXT, fontsize=8.2)
        ax3.tick_params(colors=C_MUTED, labelsize=7.8)
        ax3.set_title(
            f"3. Live Traces (t = {t_now:4.1f}s) | Legacy: {data['legacy_peak_rpm']:.1f} RPM vs. Proposed: {res['rr_windowed_rpm']:.1f} RPM | GT: {gt_rpm:.1f} RPM (SQI = {res['sqi']:.2f})",
            color=C_TEXT, fontsize=8.8, fontweight="bold", pad=6,
        )
        ax3.legend(fontsize=7.0, loc="upper center", ncol=4, frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=0.95)
        ax3.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")

        fig.suptitle(
            "sttensor — Legacy Default EVM vs. Proposed Selective ST-EVM (De-Identified Clinical Traces Only)",
            color=C_TEXT, fontsize=10.2, fontweight="bold", y=0.98,
        )
        fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.10)
        frames_pil.append(fig_to_pil(fig))
        plt.close(fig)

    frames_pil[0].save(out_path, save_all=True, append_images=frames_pil[1:], duration=165, loop=0, optimize=True)
    print(f"Saved {out_path} ({os.path.getsize(out_path)/1024:.0f} KB)")


def build_multiregime_gif(datasets: list, out_path: str) -> None:
    frames_pil = []
    n_steps = 36
    win_sec = 8.0

    C_BG, C_PANEL, C_TEXT, C_MUTED = "#ffffff", "#f8fafc", "#0f172a", "#64748b"
    C_LEG, C_PROP, C_GT = "#94a3b8", "#0072b2", "#d55e00"

    for step in range(n_steps):
        fig, axes = plt.subplots(3, 1, figsize=(9.2, 5.5), dpi=115, facecolor=C_BG)
        for ax, (label, gt_rpm, d) in zip(axes, datasets):
            ax.set_facecolor(C_PANEL)
            fps = float(d["fps"])
            w_leg, w_prop = d["legacy_wave"], d["proposed_wave"]
            res = d["res"]
            t_all = np.arange(len(w_prop)) / fps
            f_gt = gt_rpm / 60.0
            phi = np.arctan2(np.sum(w_prop * np.sin(2 * np.pi * f_gt * t_all)), np.sum(w_prop * np.cos(2 * np.pi * f_gt * t_all)))
            gt_w = 0.85 * np.cos(2 * np.pi * f_gt * t_all - phi)

            idx = int(np.linspace(int(6 * fps), len(w_prop) - 1, n_steps)[step])
            t_now = idx / fps
            t_s = max(0.0, t_now - win_sec)
            i0 = max(0, int(round(t_s * fps)))
            ts = t_all[i0:idx + 1]

            ax.plot(ts, gt_w[i0:idx + 1], color=C_GT, linestyle="--", linewidth=0.95, alpha=0.85, label="GT Cadence")
            ax.plot(ts, w_leg[i0:idx + 1], color=C_LEG, linewidth=0.85, alpha=0.85, label="Legacy Default EVM")
            ax.plot(ts, w_prop[i0:idx + 1], color=C_PROP, linewidth=1.35, label="Proposed Selective ST-EVM")
            ax.set_xlim(t_s, t_s + win_sec)
            ax.set_ylim(-1.65, 1.85)
            ax.tick_params(colors=C_MUTED, labelsize=7.5)
            ax.set_title(
                f"{label} | GT = {gt_rpm:.1f} RPM | Legacy: {d['legacy_peak_rpm']:.1f} RPM → Proposed: {res['rr_windowed_rpm']:.1f} RPM (SQI = {res['sqi']:.2f})",
                color=C_TEXT, fontsize=8.8, fontweight="bold", pad=4,
            )
            ax.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")
        # Place shared legend cleanly outside above the top subplot (zero data overlap!)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")
        axes[-1].set_xlabel("Time (s)", color=C_TEXT, fontsize=8.5)
        fig.suptitle(
            "Legacy Default EVM vs. Proposed Selective ST-EVM Across Pediatric Breathing Regimes (Anonymized Traces)",
            color=C_TEXT, fontsize=9.8, fontweight="bold", y=0.985,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.90])
        frames_pil.append(fig_to_pil(fig))
        plt.close(fig)

    frames_pil[0].save(out_path, save_all=True, append_images=frames_pil[1:], duration=170, loop=0, optimize=True)
    print(f"Saved {out_path} ({os.path.getsize(out_path)/1024:.0f} KB)")


def main() -> None:
    os.makedirs(os.path.join("docs", "assets"), exist_ok=True)
    root = os.path.join("data", "mendeley_72dd3rkttf")

    def find_vid(cid: str) -> str:
        return glob.glob(os.path.join(root, "**", cid, "*.mp4"), recursive=True)[0]

    print("Extracting Legacy Default EVM vs. Proposed Selective ST-EVM traces...", flush=True)
    d_slow = extract_comparison_traces(find_vid("ID-2003"), max_seconds=24.0)
    d_mod = extract_comparison_traces(find_vid("ID-1309"), max_seconds=24.0)
    d_fast = extract_comparison_traces(find_vid("ID-2080"), max_seconds=24.0)

    build_single_subject_gif(d_mod, 39.0, os.path.join("docs", "assets", "clinical_traces_demo.gif"))
    build_multiregime_gif(
        [
            ("1. Slow / Normal Pediatric Breathing", 21.5, d_slow),
            ("2. Moderate Pediatric Breathing", 39.0, d_mod),
            ("3. Fast Pediatric Tachypnea", 63.5, d_fast),
        ],
        os.path.join("docs", "assets", "multiregime_traces_demo.gif"),
    )


if __name__ == "__main__":
    main()
