"""
Generate two privacy-preserving animated GIFs for README.md demonstrating
the Selective Spatio-Temporal Respiratory Estimator on real Mendeley clinical
recordings using ONLY anonymized traces, spectra, and abstract 4x4 cell SNR grids
(zero raw infant imagery / zero identifiable pixels).

Outputs:
  - docs/assets/clinical_traces_demo.gif
  - docs/assets/multiregime_traces_demo.gif
"""

import glob
import os
from typing import Dict, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.signal import butter, medfilt, sosfiltfilt

from sttensor.respiratory import (
    SelectiveRespiratoryConfig,
    SelectiveRespiratoryEstimator,
)


def extract_anonymized_traces(video_path: str, max_seconds: float = 20.0) -> Dict[str, object]:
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
    f_lo, f_hi = 14.0 / 60.0, 100.0 / 60.0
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

    # Narrowband fundamental-tracked waveform [0.65 f0, 1.45 f0]
    f0_hz = max(res["rr_windowed_rpm"] / 60.0, f_lo)
    nyq = 0.5 * fps
    sos_nb = butter(3, [max(f_lo, 0.65 * f0_hz) / nyq, min(0.48 * fps, 1.45 * f0_hz) / nyq], btype="bandpass", output="sos")
    v_narrow = sosfiltfilt(sos_nb, v_pc1)

    # Abstract 4x4 cell energy per frame (completely non-identifiable 16-number matrix)
    cell_energy = np.sqrt(cell_vx_bp ** 2 + cell_vy_bp ** 2)  # (T, 16)

    return {
        "fps": fps,
        "res": res,
        "v_wide": v_pc1 / (np.percentile(np.abs(v_pc1), 98) + 1e-9),
        "v_narrow": v_narrow / (np.percentile(np.abs(v_narrow), 98) + 1e-9),
        "lam1_bp": lam1_bp / (np.percentile(np.abs(lam1_bp), 98) + 1e-9),
        "bg_motion": np.array(est.bg_motion_trace[1:], dtype=np.float64),
        "cell_energy": cell_energy,
        "f_band_rpm": f_band * 60.0,
        "p_evm_n": p_evm_n,
        "p_lam_f_n": p_lam_f_n,
        "p_fused_n": p_fused_n,
    }


def fig_to_pil(fig: plt.Figure) -> Image.Image:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf[:, :, :3])


def build_single_subject_gif(data: Dict[str, object], gt_rpm: float, out_path: str) -> None:
    fps = float(data["fps"])
    res = data["res"]
    v_w = data["v_wide"]
    v_n = data["v_narrow"]
    lam = data["lam1_bp"]
    bg = data["bg_motion"]
    ce = data["cell_energy"]
    t_all = np.arange(len(v_w)) / fps

    f_gt = gt_rpm / 60.0
    phi = np.arctan2(np.sum(v_n * np.sin(2 * np.pi * f_gt * t_all)), np.sum(v_n * np.cos(2 * np.pi * f_gt * t_all)))
    gt_wave = 0.85 * np.cos(2 * np.pi * f_gt * t_all - phi)

    ce_scale = float(np.percentile(ce, 98)) + 1e-9
    frames_pil = []
    # 45 frames spanning t = 4s to 19s (~10 fps GIF = 4.5s loop, compact & smooth)
    indices = np.linspace(int(4 * fps), len(v_w) - 1, 48, dtype=int)
    win_sec = 8.0

    for idx in indices:
        t_now = idx / fps
        t_start = max(0.0, t_now - win_sec)
        i0 = max(0, int(round(t_start * fps)))

        fig = plt.figure(figsize=(9.2, 5.2), dpi=115, facecolor="#0f172a")
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], width_ratios=[1.0, 1.5], hspace=0.38, wspace=0.28)

        # Panel 1: Abstract 4x4 Torso Cell Energy Grid (zero raw imagery)
        ax1 = fig.add_subplot(gs[0, 0], facecolor="#1e293b")
        grid_now = np.mean(ce[max(0, idx - 12):idx + 1], axis=0).reshape(4, 4) / ce_scale
        ax1.imshow(np.clip(grid_now, 0, 1), cmap="inferno", vmin=0, vmax=1, aspect="auto")
        ax1.set_xticks(range(4))
        ax1.set_yticks(range(4))
        ax1.set_xticklabels(["C0", "C1", "C2", "C3"], color="#cbd5e1", fontsize=8)
        ax1.set_yticklabels(["R0", "R1", "R2", "R3"], color="#cbd5e1", fontsize=8)
        ax1.set_title("1. Anonymized 4×4 Cell Motion Energy", color="white", fontsize=9.5, fontweight="bold")

        # Panel 2: Asymmetric f+2f Spectral Fusion
        ax2 = fig.add_subplot(gs[0, 1], facecolor="#1e293b")
        ax2.plot(data["f_band_rpm"], data["p_evm_n"], color="#4ade80", linewidth=1.4, alpha=0.8, label="Cross-Spectral EVM")
        ax2.plot(data["f_band_rpm"], data["p_lam_f_n"], color="#fb923c", linestyle="--", linewidth=1.2, label="Despiked λ₁(f)")
        ax2.plot(data["f_band_rpm"], data["p_fused_n"], color="#38bdf8", linewidth=2.1, label=f"Fused f+2f ({res['rr_windowed_rpm']:.1f} RPM)")
        ax2.axvline(gt_rpm, color="#f87171", linestyle="-.", linewidth=1.5, label=f"GT = {gt_rpm:.1f} RPM")
        ax2.set_xlim(14, 95)
        ax2.set_ylim(0, 1.12)
        ax2.set_xlabel("Respiratory Rate (RPM)", color="#cbd5e1", fontsize=8)
        ax2.set_ylabel("Norm. PSD", color="#cbd5e1", fontsize=8)
        ax2.tick_params(colors="#cbd5e1", labelsize=8)
        ax2.set_title("2. Cross-Spectral EVM + Asymmetric λ₁(f+2f) Fusion", color="white", fontsize=9.5, fontweight="bold")
        ax2.legend(fontsize=7.2, loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="white")
        ax2.grid(True, linestyle="--", alpha=0.2, color="#94a3b8")

        # Panel 3: Live Scrolling Anonymized Waveforms
        ax3 = fig.add_subplot(gs[1, :], facecolor="#1e293b")
        ts = t_all[i0:idx + 1]
        ax3.plot(ts, gt_wave[i0:idx + 1], color="#f87171", linestyle="--", linewidth=1.3, alpha=0.85, label=f"GT Cadence ({gt_rpm:.1f} RPM)")
        ax3.plot(ts, v_w[i0:idx + 1], color="#4ade80", linewidth=1.2, alpha=0.65, label="Wideband Signed EVM")
        ax3.plot(ts, v_n[i0:idx + 1], color="#38bdf8", linewidth=2.2, label="Narrowband Fundamental [0.65f₀, 1.45f₀]")
        ax3.plot(ts, lam[i0:idx + 1] * 0.6 - 2.0, color="#fb923c", linewidth=1.3, label="Despiked λ₁(t) (offset)")
        ax3.set_xlim(t_start, t_start + win_sec)
        ax3.set_ylim(-3.1, 1.65)
        ax3.set_xlabel("Time (s)", color="#cbd5e1", fontsize=8.5)
        ax3.set_ylabel("Norm. Amplitude", color="#cbd5e1", fontsize=8.5)
        ax3.tick_params(colors="#cbd5e1", labelsize=8)
        ax3.set_title(
            f"3. Live Selective-Zone Traces (t = {t_now:4.1f}s) | Est = {res['rr_windowed_rpm']:.1f} RPM | GT = {gt_rpm:.1f} RPM | SQI = {res['sqi']:.2f}",
            color="white", fontsize=9.5, fontweight="bold",
        )
        ax3.legend(fontsize=7.4, loc="upper left", ncol=4, facecolor="#0f172a", edgecolor="#334155", labelcolor="white")
        ax3.grid(True, linestyle="--", alpha=0.2, color="#94a3b8")

        fig.suptitle("sttensor — Privacy-Preserving Clinical Trace Walkthrough (Mendeley Pediatric Dataset, De-Identified)", color="#f8fafc", fontsize=10.5, fontweight="bold", y=0.98)
        fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.10)
        frames_pil.append(fig_to_pil(fig))
        plt.close(fig)

    frames_pil[0].save(out_path, save_all=True, append_images=frames_pil[1:], duration=110, loop=0, optimize=True)
    print(f"Saved {out_path} ({os.path.getsize(out_path)/1024:.0f} KB)")


def build_multiregime_gif(datasets: list, out_path: str) -> None:
    frames_pil = []
    n_steps = 40
    win_sec = 8.0

    for step in range(n_steps):
        fig, axes = plt.subplots(3, 1, figsize=(9.0, 5.4), dpi=110, facecolor="#0f172a", sharex=False)
        for ax, (label, gt_rpm, d) in zip(axes, datasets):
            ax.set_facecolor("#1e293b")
            fps = float(d["fps"])
            v_w, v_n = d["v_wide"], d["v_narrow"]
            res = d["res"]
            t_all = np.arange(len(v_w)) / fps
            f_gt = gt_rpm / 60.0
            phi = np.arctan2(np.sum(v_n * np.sin(2 * np.pi * f_gt * t_all)), np.sum(v_n * np.cos(2 * np.pi * f_gt * t_all)))
            gt_w = 0.85 * np.cos(2 * np.pi * f_gt * t_all - phi)

            idx = int(np.linspace(int(4 * fps), len(v_w) - 1, n_steps)[step])
            t_now = idx / fps
            t_s = max(0.0, t_now - win_sec)
            i0 = max(0, int(round(t_s * fps)))
            ts = t_all[i0:idx + 1]

            ax.plot(ts, gt_w[i0:idx + 1], color="#f87171", linestyle="--", linewidth=1.3, alpha=0.85, label="GT Cadence")
            ax.plot(ts, v_w[i0:idx + 1], color="#4ade80", linewidth=1.1, alpha=0.55, label="Wideband EVM")
            ax.plot(ts, v_n[i0:idx + 1], color="#38bdf8", linewidth=2.1, label="Narrowband f₀")
            ax.set_xlim(t_s, t_s + win_sec)
            ax.set_ylim(-1.55, 1.55)
            ax.tick_params(colors="#cbd5e1", labelsize=7.5)
            ax.set_title(
                f"{label} | GT = {gt_rpm:.1f} RPM → Est = {res['rr_windowed_rpm']:.1f} RPM (SQI = {res['sqi']:.2f})",
                color="white", fontsize=9.2, fontweight="bold", pad=4,
            )
            ax.grid(True, linestyle="--", alpha=0.2, color="#94a3b8")
        axes[0].legend(fontsize=7.5, loc="upper right", ncol=3, facecolor="#0f172a", edgecolor="#334155", labelcolor="white")
        axes[-1].set_xlabel("Time (s)", color="#cbd5e1", fontsize=8.5)
        fig.suptitle("sttensor Across Pediatric Breathing Regimes (Anonymized Traces Only — Zero Raw Video)", color="#f8fafc", fontsize=10.5, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        frames_pil.append(fig_to_pil(fig))
        plt.close(fig)

    frames_pil[0].save(out_path, save_all=True, append_images=frames_pil[1:], duration=120, loop=0, optimize=True)
    print(f"Saved {out_path} ({os.path.getsize(out_path)/1024:.0f} KB)")


def main() -> None:
    os.makedirs(os.path.join("docs", "assets"), exist_ok=True)
    root = os.path.join("data", "mendeley_72dd3rkttf")

    def find_vid(cid: str) -> str:
        return glob.glob(os.path.join(root, "**", cid, "*.mp4"), recursive=True)[0]

    print("Extracting anonymized traces for ID-2003, ID-1309, ID-2080...", flush=True)
    d_slow = extract_anonymized_traces(find_vid("ID-2003"), max_seconds=20.0)
    d_mod = extract_anonymized_traces(find_vid("ID-1309"), max_seconds=20.0)
    d_fast = extract_anonymized_traces(find_vid("ID-2080"), max_seconds=20.0)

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
