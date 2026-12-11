"""
Generate a 4-panel figure showing:
  A. 2D Parameter Distribution Heatmap: MAE(w_f, beta) with GPU GD trajectory overlay
  B. 2D Parameter Distribution Heatmap: MAE(freq_tilt, beta) showing the positive vs negative tilt ridge
  C. Spatial Example Image: Clinical frame with overlaid spatio-temporal gating & adaptive sigma(x, y)
  D. Spectral Mechanism Example: How learned (w_f, w_2f, beta, freq_tilt) elevates the true peak
     vs. how overfit negative freq_tilt causes a subharmonic peak flip.

Outputs:
  - experiments/figures/fig12_parameter_heatmap_and_example.png
  - experiments/figures/fig12_parameter_heatmap_and_example.pdf
"""

import glob
import json
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sttensor.benchmarks import setup_publication_style
from sttensor.respiratory import _fast_gaussian, _fast_scharr


F_GRID_RPM = np.linspace(14.0, 100.0, 173, dtype=np.float32)
LOG_F_NORM = ((np.log(F_GRID_RPM) - np.log(40.0)) / (np.log(100.0) - np.log(14.0))).astype(np.float32)


def eval_grid_mae(
    spec_evm: np.ndarray,
    spec_lam_f: np.ndarray,
    spec_lam_2f: np.ndarray,
    spec_lam_s: np.ndarray,
    gt: np.ndarray,
    w_f: float,
    beta: float,
    freq_tilt: float = 0.35,
    w_s: float = 0.10,
    snr_pow: float = 0.53,
    full_w: float = 0.97,
) -> tuple:
    """Fast vectorized evaluation of MAE across (B, W, F) spectra."""
    w_2f = 1.0 - w_f
    tilt = np.exp(freq_tilt * LOG_F_NORM)
    base = (1.0 - w_s) * spec_evm + w_s * spec_lam_s
    harm = w_f * spec_lam_f + w_2f * spec_lam_2f
    fused_w = base * (1.0 + beta * harm) * tilt[None, None, :]

    w_max = np.max(fused_w, axis=-1, keepdims=True) + 1e-8
    w_med = np.median(fused_w, axis=-1, keepdims=True) + 1e-8
    snr_w = (w_max / w_med).squeeze(-1)
    view_scale = np.ones_like(snr_w)
    view_scale[:, 0] = full_w
    weights = (np.maximum(snr_w, 1e-3) ** snr_pow) * view_scale
    weights /= np.sum(weights, axis=-1, keepdims=True) + 1e-8

    pooled = np.sum((fused_w / w_max) * weights[..., None], axis=1)
    pred_rpm = F_GRID_RPM[np.argmax(pooled, axis=-1)]
    return float(np.mean(np.abs(pred_rpm - gt))), pooled, pred_rpm


def main() -> None:
    setup_publication_style()

    cache = np.load(os.path.join("experiments", "results", "gd_spectra_cache_60.npz"))
    gt = cache["gt"]
    child_ids = cache["child_ids"]
    spec_evm = cache["spec_evm"]
    spec_lam_f = cache["spec_lam_f"]
    spec_lam_2f = cache["spec_lam_2f"]
    spec_lam_s = cache["spec_lam_s"]

    log_df = pd.read_csv(os.path.join("experiments", "logs", "gd_optimization_metrics.csv"))
    with open(os.path.join("experiments", "logs", "gd_best_params.json")) as f:
        best_info = json.load(f)
    best_p = best_info["learned_params"]

    # ------------------------------------------------------------------
    # Grid 1: w_f vs beta (MAE landscape)
    # ------------------------------------------------------------------
    wf_vals = np.linspace(0.0, 1.0, 41)
    beta_vals = np.linspace(0.0, 1.4, 36)
    mae_wf_beta = np.zeros((len(beta_vals), len(wf_vals)), dtype=np.float32)
    for bi, b in enumerate(beta_vals):
        for wi, wf in enumerate(wf_vals):
            mae_wf_beta[bi, wi], _, _ = eval_grid_mae(
                spec_evm, spec_lam_f, spec_lam_2f, spec_lam_s, gt,
                w_f=float(wf), beta=float(b), freq_tilt=float(best_p["freq_tilt"])
            )

    # ------------------------------------------------------------------
    # Grid 2: freq_tilt vs beta (MAE landscape)
    # ------------------------------------------------------------------
    tilt_vals = np.linspace(-0.6, 0.9, 41)
    mae_tilt_beta = np.zeros((len(beta_vals), len(tilt_vals)), dtype=np.float32)
    for bi, b in enumerate(beta_vals):
        for ti, tl in enumerate(tilt_vals):
            mae_tilt_beta[bi, ti], _, _ = eval_grid_mae(
                spec_evm, spec_lam_f, spec_lam_2f, spec_lam_s, gt,
                w_f=float(best_p["w_f"]), beta=float(b), freq_tilt=float(tl)
            )

    # ------------------------------------------------------------------
    # Spatial Example Image: ID-1309 frame with adaptive ST parameter heatmap overlay
    # ------------------------------------------------------------------
    data_root = os.path.join("data", "mendeley_72dd3rkttf")
    vid_matches = glob.glob(os.path.join(data_root, "**", "ID-1309", "*.mp4"), recursive=True)
    cap = cv2.VideoCapture(vid_matches[0])
    frames_ex = []
    for _ in range(120):
        ret, fr = cap.read()
        if not ret:
            break
        frames_ex.append(fr)
    cap.release()

    # Compute mean spatio-temporal gating map across 100 frames for clean spatial distribution
    acc_gate = None
    prev_g = None
    for fr in frames_ex:
        small = cv2.resize(fr, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx, gy = _fast_scharr(gray)
        if prev_g is not None:
            dx, dy = gx - prev_g[0], gy - prev_g[1]
            txx = _fast_gaussian(dx * dx, 5, 1.2)
            tyy = _fast_gaussian(dy * dy, 5, 1.2)
            txy = _fast_gaussian(dx * dy, 5, 1.2)
            tr = txx + tyy
            dl = np.hypot(txx - tyy, 2.0 * txy)
            lam1 = 0.5 * (tr + dl)
            coh = np.clip(dl / (tr + 1e-6), 0.0, 1.0)
            gmap = coh * np.sqrt(np.maximum(lam1, 0.0))
            acc_gate = gmap if acc_gate is None else (acc_gate + gmap)
        prev_g = (gx, gy)
    acc_gate /= max(len(frames_ex) - 1, 1)
    # Adaptive sigma(x,y) = sigma_max / (1 + k * trace) visualized inversely as edge-focus weight (1 - sigma/sigma_max)
    g_norm = np.clip(acc_gate / (np.percentile(acc_gate, 99.2) + 1e-6), 0.0, 1.0)
    rgb_ex = cv2.cvtColor(cv2.resize(frames_ex[60], (320, 180)), cv2.COLOR_BGR2RGB)

    # ------------------------------------------------------------------
    # Spectral Mechanism Example: pick a video where best_p beats overfit negative tilt
    # ------------------------------------------------------------------
    _, pooled_best, pred_best = eval_grid_mae(
        spec_evm, spec_lam_f, spec_lam_2f, spec_lam_s, gt,
        w_f=float(best_p["w_f"]), beta=float(best_p["beta"]), freq_tilt=float(best_p["freq_tilt"])
    )
    _, pooled_overfit, pred_overfit = eval_grid_mae(
        spec_evm, spec_lam_f, spec_lam_2f, spec_lam_s, gt,
        w_f=0.79, beta=0.12, freq_tilt=-0.25
    )
    # Find a high-RPM video where positive tilt keeps the true peak and negative tilt flips to a subharmonic
    gain = np.abs(pred_overfit - gt) - np.abs(pred_best - gt)
    ex_i = int(np.argmax(gain))
    ex_cid = int(child_ids[ex_i])
    ex_gt = float(gt[ex_i])

    # ------------------------------------------------------------------
    # Build 4-Panel Figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.2), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: w_f vs beta heatmap + GD trajectory
    ax = axes[0, 0]
    im1 = ax.imshow(
        mae_wf_beta,
        origin="lower",
        aspect="auto",
        extent=[wf_vals[0], wf_vals[-1], beta_vals[0], beta_vals[-1]],
        cmap="viridis_r",
    )
    ax.plot(log_df["w_f"], log_df["beta"], color="white", linewidth=1.8, alpha=0.9, label="GPU GD trajectory")
    ax.scatter([log_df["w_f"].iloc[0]], [log_df["beta"].iloc[0]], color="#ffeb3b", s=70, marker="o", edgecolor="black", zorder=5, label="Init (epoch 1)")
    ax.scatter([best_p["w_f"]], [best_p["beta"]], color="#ff1744", s=110, marker="*", edgecolor="white", linewidth=0.6, zorder=6, label=f"Best Val (w_f={best_p['w_f']:.2f}, β={best_p['beta']:.2f})")
    cb1 = fig.colorbar(im1, ax=ax, pad=0.02)
    cb1.set_label("Dataset MAE (RPM) — lower is better")
    ax.set_xlabel("Fundamental Eigenvalue Weight $w_f$ ($w_{2f} = 1 - w_f$)")
    ax.set_ylabel("Harmonic Fusion Gain $\\beta$")
    ax.set_title("A. Parameter Landscape Heatmap: $w_f$ vs. $\\beta$ (N = 60)", fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8, loc="upper left")

    # Panel B: freq_tilt vs beta heatmap + GD trajectory
    ax = axes[0, 1]
    im2 = ax.imshow(
        mae_tilt_beta,
        origin="lower",
        aspect="auto",
        extent=[tilt_vals[0], tilt_vals[-1], beta_vals[0], beta_vals[-1]],
        cmap="viridis_r",
    )
    ax.axvline(0.0, color="white", linestyle="--", linewidth=1.1, alpha=0.8)
    ax.plot(log_df["freq_tilt"], log_df["beta"], color="white", linewidth=1.8, alpha=0.9, label="GPU GD trajectory")
    ax.scatter([best_p["freq_tilt"]], [best_p["beta"]], color="#ff1744", s=110, marker="*", edgecolor="white", linewidth=0.6, zorder=6, label=f"Best Val (tilt={best_p['freq_tilt']:+.2f})")
    ax.scatter([log_df["freq_tilt"].iloc[-1]], [log_df["beta"].iloc[-1]], color="#ff9100", s=65, marker="X", edgecolor="black", zorder=6, label=f"Epoch 300 overfit (tilt={log_df['freq_tilt'].iloc[-1]:+.2f})")
    cb2 = fig.colorbar(im2, ax=ax, pad=0.02)
    cb2.set_label("Dataset MAE (RPM) — lower is better")
    ax.set_xlabel("Frequency Tilt ($1/f$ High-RR Compensation)")
    ax.set_ylabel("Harmonic Fusion Gain $\\beta$")
    ax.set_title("B. Parameter Landscape Heatmap: Frequency Tilt vs. $\\beta$", fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8, loc="upper right")

    # Panel C: Real Clinical Example Image overlaid with spatial ST heatmap
    ax = axes[1, 0]
    ax.imshow(rgb_ex)
    hm = ax.imshow(g_norm, cmap="inferno", alpha=0.52, vmin=0.05, vmax=1.0)
    cb3 = fig.colorbar(hm, ax=ax, fraction=0.046, pad=0.02)
    cb3.set_label("Spatio-Temporal Edge Focus ($\\mathrm{coh}\\cdot\\sqrt{\\lambda_1}$)")
    ax.set_title("C. Spatial ST Focus on Infant Chest (ID-1309)", fontweight="bold", pad=8)
    ax.axis("off")

    # Panel D: Spectral Example showing how parameters prevent peak flip
    ax = axes[1, 1]
    p_b = pooled_best[ex_i] / (np.max(pooled_best[ex_i]) + 1e-9)
    p_o = pooled_overfit[ex_i] / (np.max(pooled_overfit[ex_i]) + 1e-9)
    ax.plot(F_GRID_RPM, p_b, color="#1b5e20", linewidth=2.2, label=f"Best GD (tilt={best_p['freq_tilt']:+.2f}) → {pred_best[ex_i]:.1f} RPM")
    ax.plot(F_GRID_RPM, p_o, color="#e65100", linestyle="--", linewidth=1.8, label=f"Overfit (tilt=-0.25) → {pred_overfit[ex_i]:.1f} RPM")
    ax.axvline(ex_gt, color="#c62828", linestyle="-.", linewidth=1.6, label=f"Expert Panel GT = {ex_gt:.1f} RPM")
    ax.annotate(
        "Subharmonic flip\n(negative tilt)",
        xy=(pred_overfit[ex_i], 1.0),
        xytext=(min(pred_overfit[ex_i] + 10, 72), 0.85),
        arrowprops=dict(arrowstyle="->", color="#e65100", lw=1.4),
        fontsize=8.5,
        color="#bf360c",
        fontweight="bold",
    )
    ax.set_xlim(14, 98)
    ax.set_ylim(0, 1.14)
    ax.set_xlabel("Respiratory Rate (RPM)")
    ax.set_ylabel("Normalized Pooled Spectrum")
    ax.set_title(f"D. How It Occurs Spectrally: Peak Flip Example (ID-{ex_cid}, GT={ex_gt:.1f} RPM)", fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.2, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(
        "Parameter Distribution Heatmaps & Physical Mechanism on Clinical Pediatric Videos",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_png = os.path.join("experiments", "figures", "fig12_parameter_heatmap_and_example.png")
    out_pdf = os.path.join("experiments", "figures", "fig12_parameter_heatmap_and_example.pdf")
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf} (spectral example: ID-{ex_cid}, GT={ex_gt:.1f}, best={pred_best[ex_i]:.1f}, overfit={pred_overfit[ex_i]:.1f})")


if __name__ == "__main__":
    main()
