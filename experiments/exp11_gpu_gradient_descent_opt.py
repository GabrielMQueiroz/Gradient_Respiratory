"""
Experiment 11: GPU-Accelerated PyTorch Gradient Descent Optimization of
Spatio-Temporal Respiratory Spectral Fusion Parameters.

Uses CUDA on NVIDIA GPU (falls back to CPU if unavailable) to optimize:
  - Asymmetric eigenvalue harmonic weights (w_f, w_2f, beta)
  - Signed eigenvalue contribution (w_signed_lam1)
  - Differentiable frequency-tilt compensation (corrects 1/f roll-off at high pediatric RR)
  - SNR-weighted window pooling temperature & exponent across overlapping 16s windows

Saves complete training logs to:
  - experiments/logs/gd_optimization_log.jsonl
  - experiments/logs/gd_optimization_metrics.csv
  - experiments/logs/gd_best_params.json
  - experiments/figures/fig11_gpu_gd_optimization.png / .pdf
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import json
import os
import time
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, medfilt, sosfiltfilt, welch
import torch
import torch.nn as nn
import torch.nn.functional as F

from sttensor.benchmarks import setup_publication_style
from sttensor.respiratory import SelectiveRespiratoryConfig, SelectiveRespiratoryEstimator


F_GRID_RPM = np.linspace(14.0, 100.0, 173, dtype=np.float32)  # 0.5 RPM resolution


def _clean_bp(sig: np.ndarray, fps: float, f_lo: float, f_hi: float) -> np.ndarray:
    x = np.asarray(sig, dtype=np.float64)
    x = x - np.median(x)
    mad = float(np.median(np.abs(x))) * 1.4826 + 1e-9
    x = np.clip(x, -3.5 * mad, 3.5 * mad)
    nyq = 0.5 * fps
    lo = np.clip(f_lo / nyq, 1e-4, 0.95)
    hi = np.clip(f_hi / nyq, lo + 1e-4, 0.98)
    sos = butter(3, [lo, hi], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x) if x.size > 24 else x


def _band_psd_on_grid(sig: np.ndarray, fps: float, f_grid_hz: np.ndarray) -> np.ndarray:
    nperseg = min(len(sig), max(64, int(fps * 16)))
    nfft = max(2048, nperseg * 4)
    freqs, psd = welch(sig, fs=fps, window="hann", nperseg=nperseg, noverlap=nperseg // 2, nfft=nfft)
    p = np.interp(f_grid_hz, freqs, psd, left=0.0, right=0.0)
    return (p / (np.max(p) + 1e-12)).astype(np.float32)


def _extract_video_spectra(task: Tuple[int, int, float, str]) -> Dict[str, object]:
    idx, child_id, gt_rpm, video_path = task
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    max_frames = int(round(fps * 60.0))

    est = SelectiveRespiratoryEstimator(SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0))
    n = 0
    while n < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        est.process_frame(frame)
        n += 1
    cap.release()

    f_lo, f_hi = 14.0 / 60.0, 100.0 / 60.0
    f_grid_hz = F_GRID_RPM / 60.0

    vx = _clean_bp(np.array(est.evm_vx_trace[1:]), fps, f_lo, f_hi)
    vy = _clean_bp(np.array(est.evm_vy_trace[1:]), fps, f_lo, f_hi)
    _, evecs = np.linalg.eigh(np.cov(np.vstack([vx, vy])))
    v_pc1 = evecs[0, -1] * vx + evecs[1, -1] * vy

    lam1_desp = medfilt(np.array(est.lambda1_trace[1:], dtype=np.float64), kernel_size=3)
    lam1_f = _clean_bp(lam1_desp, fps, f_lo, f_hi)
    lam1_2f = _clean_bp(lam1_desp, fps, 2.0 * f_lo, min(2.0 * f_hi, 0.48 * fps))
    lam1_signed = _clean_bp(np.array(est.signed_lambda1_trace[1:]), fps, f_lo, f_hi)

    # Extract 5 overlapping windows (each ~20s) + full clip = 6 views
    L = len(v_pc1)
    win = max(64, int(round(L * 0.35)))
    starts = np.linspace(0, max(0, L - win), 5, dtype=int)
    slices = [(0, L)] + [(int(s), int(min(L, s + win))) for s in starts]

    spec_evm, spec_lam_f, spec_lam_2f, spec_lam_s = [], [], [], []
    for a, b in slices:
        spec_evm.append(_band_psd_on_grid(v_pc1[a:b], fps, f_grid_hz))
        spec_lam_f.append(_band_psd_on_grid(lam1_f[a:b], fps, f_grid_hz))
        spec_lam_2f.append(_band_psd_on_grid(lam1_2f[a:b], fps, 2.0 * f_grid_hz))
        spec_lam_s.append(_band_psd_on_grid(lam1_signed[a:b], fps, f_grid_hz))

    return {
        "_idx": idx,
        "child_id": child_id,
        "gt_rpm": gt_rpm,
        "spec_evm": np.stack(spec_evm, axis=0),      # (6, F)
        "spec_lam_f": np.stack(spec_lam_f, axis=0),  # (6, F)
        "spec_lam_2f": np.stack(spec_lam_2f, axis=0),
        "spec_lam_s": np.stack(spec_lam_s, axis=0),
    }


class DifferentiableRespiratoryFusion(nn.Module):
    """Differentiable GPU-accelerated spatio-temporal spectral fusion module."""

    def __init__(self, f_grid_rpm: np.ndarray):
        super().__init__()
        self.register_buffer("f_grid", torch.tensor(f_grid_rpm, dtype=torch.float32))
        self.register_buffer(
            "log_f_norm",
            torch.tensor(
                (np.log(f_grid_rpm) - np.log(40.0)) / (np.log(100.0) - np.log(14.0)),
                dtype=torch.float32,
            ),
        )
        # Learnable physical & spectral fusion parameters
        self.log_beta = nn.Parameter(torch.tensor(np.log(0.65), dtype=torch.float32))
        self.logit_wf = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))  # sigmoid -> ~0.65
        self.raw_w_signed = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))  # sigmoid -> ~0.18
        self.freq_tilt = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))  # corrects 1/f roll-off
        self.freq_quad = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.raw_win_snr_pow = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))  # softplus -> ~0.69
        self.raw_full_weight = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.log_temp = nn.Parameter(torch.tensor(np.log(25.0), dtype=torch.float32))

    def forward(
        self,
        spec_evm: torch.Tensor,
        spec_lam_f: torch.Tensor,
        spec_lam_2f: torch.Tensor,
        spec_lam_s: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Inputs: (B, W, F) tensors on GPU.
        Returns:
          soft_rpm : (B,) differentiable soft-argmax estimate
          hard_rpm : (B,) hard argmax estimate for evaluation
        """
        beta = F.softplus(self.log_beta)
        w_f = torch.sigmoid(self.logit_wf)
        w_2f = 1.0 - w_f
        w_s = 0.5 * torch.sigmoid(self.raw_w_signed)
        snr_pow = F.softplus(self.raw_win_snr_pow)
        full_w = F.softplus(self.raw_full_weight) + 0.1
        temp = torch.clamp(torch.exp(self.log_temp), 5.0, 80.0)

        # Differentiable frequency-tilt compensation (addresses 1/f high-RR attenuation)
        tilt = torch.exp(self.freq_tilt * self.log_f_norm + self.freq_quad * (self.log_f_norm ** 2))

        base = (1.0 - w_s) * spec_evm + w_s * spec_lam_s
        harm = w_f * spec_lam_f + w_2f * spec_lam_2f
        fused_w = base * (1.0 + beta * harm) * tilt.view(1, 1, -1)  # (B, W, F)

        # Compute per-window spectral SNR weights
        w_max = torch.amax(fused_w, dim=-1, keepdim=True) + 1e-8
        w_med = torch.median(fused_w, dim=-1, keepdim=True).values + 1e-8
        snr_w = (w_max / w_med).squeeze(-1)  # (B, W)
        # Boost full-clip view via learnable weight
        view_scale = torch.ones_like(snr_w)
        view_scale[:, 0] = full_w
        weights = torch.pow(torch.clamp(snr_w, min=1e-3), snr_pow) * view_scale
        weights = weights / (torch.sum(weights, dim=-1, keepdim=True) + 1e-8)

        # Pool normalized window spectra using learned SNR weights
        fused_norm = fused_w / w_max
        pooled = torch.sum(fused_norm * weights.unsqueeze(-1), dim=1)  # (B, F)

        probs = F.softmax(temp * pooled, dim=-1)
        soft_rpm = torch.sum(probs * self.f_grid.view(1, -1), dim=-1)
        hard_rpm = self.f_grid[torch.argmax(pooled, dim=-1)]
        return soft_rpm, hard_rpm

    def export_params(self) -> Dict[str, float]:
        with torch.no_grad():
            return {
                "beta": float(F.softplus(self.log_beta).item()),
                "w_f": float(torch.sigmoid(self.logit_wf).item()),
                "w_2f": float((1.0 - torch.sigmoid(self.logit_wf)).item()),
                "w_signed_lam1": float((0.5 * torch.sigmoid(self.raw_w_signed)).item()),
                "freq_tilt": float(self.freq_tilt.item()),
                "freq_quad": float(self.freq_quad.item()),
                "win_snr_pow": float(F.softplus(self.raw_win_snr_pow).item()),
                "full_clip_weight": float((F.softplus(self.raw_full_weight) + 0.1).item()),
                "soft_argmax_temp": float(torch.clamp(torch.exp(self.log_temp), 5.0, 80.0).item()),
            }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU Gradient Descent optimization for sttensor respiratory fusion.")
    parser.add_argument("--data-root", default=os.path.join("data", "mendeley_72dd3rkttf"))
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.04)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    setup_publication_style()
    os.makedirs(os.path.join("experiments", "logs"), exist_ok=True)
    os.makedirs(os.path.join("experiments", "results"), exist_ok=True)
    os.makedirs(os.path.join("experiments", "figures"), exist_ok=True)

    cache_path = os.path.join("experiments", "results", f"gd_spectra_cache_{args.limit}.npz")
    if os.path.exists(cache_path):
        print(f"Loading cached spectra from {cache_path}...", flush=True)
        d = np.load(cache_path)
        gt = d["gt"]
        spec_evm = d["spec_evm"]
        spec_lam_f = d["spec_lam_f"]
        spec_lam_2f = d["spec_lam_2f"]
        spec_lam_s = d["spec_lam_s"]
        child_ids = d["child_ids"]
    else:
        dtas = glob.glob(os.path.join(args.data_root, "**", "*.dta"), recursive=True)
        mp4s = glob.glob(os.path.join(args.data_root, "**", "*.mp4"), recursive=True)
        video_map = {os.path.splitext(os.path.basename(p))[0]: p for p in mp4s}
        meta = pd.read_stata(dtas[0])
        meta["video_path"] = meta["filename"].astype(str).map(video_map)
        meta = meta.dropna(subset=["video_path", "respiratory_rate"]).reset_index(drop=True)
        meta_sorted = meta.sort_values("respiratory_rate").reset_index(drop=True)
        idx = np.linspace(0, len(meta_sorted) - 1, min(args.limit, len(meta_sorted)), dtype=int)
        subset = meta_sorted.iloc[idx].reset_index(drop=True)

        tasks = [
            (int(i), int(r["child_id"]), float(r["respiratory_rate"]), str(r["video_path"]))
            for i, r in subset.iterrows()
        ]
        print(f"Extracting multi-window spectra for {len(tasks)} stratified clinical videos (workers={args.workers})...", flush=True)
        t0 = time.perf_counter()
        recs = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_extract_video_spectra, t) for t in tasks]
            for done, fut in enumerate(as_completed(futs), 1):
                recs.append(fut.result())
                if done % 12 == 0 or done == len(tasks):
                    print(f"  Extracted {done}/{len(tasks)} ({time.perf_counter()-t0:.0f}s)", flush=True)
        recs.sort(key=lambda r: r["_idx"])
        gt = np.array([r["gt_rpm"] for r in recs], dtype=np.float32)
        child_ids = np.array([r["child_id"] for r in recs], dtype=np.int32)
        spec_evm = np.stack([r["spec_evm"] for r in recs], axis=0)
        spec_lam_f = np.stack([r["spec_lam_f"] for r in recs], axis=0)
        spec_lam_2f = np.stack([r["spec_lam_2f"] for r in recs], axis=0)
        spec_lam_s = np.stack([r["spec_lam_s"] for r in recs], axis=0)
        np.savez_compressed(
            cache_path,
            gt=gt,
            child_ids=child_ids,
            spec_evm=spec_evm,
            spec_lam_f=spec_lam_f,
            spec_lam_2f=spec_lam_2f,
            spec_lam_s=spec_lam_s,
        )
        print(f"Cached spectra to {cache_path}", flush=True)

    # Stratified 60% train / 20% val / 20% test split (every 5th -> val, every 5th+2 -> test)
    N = len(gt)
    all_idx = np.arange(N)
    val_mask = (all_idx % 5) == 1
    test_mask = (all_idx % 5) == 3
    train_mask = ~(val_mask | test_mask)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"\nRunning PyTorch Gradient Descent on {device} ({gpu_name}) | "
          f"Split: train={train_mask.sum()}, val={val_mask.sum()}, test={test_mask.sum()}", flush=True)

    def to_dev(arr: np.ndarray, mask: np.ndarray) -> torch.Tensor:
        return torch.tensor(arr[mask], dtype=torch.float32, device=device)

    tr_x = (to_dev(spec_evm, train_mask), to_dev(spec_lam_f, train_mask), to_dev(spec_lam_2f, train_mask), to_dev(spec_lam_s, train_mask))
    tr_y = to_dev(gt, train_mask)
    va_x = (to_dev(spec_evm, val_mask), to_dev(spec_lam_f, val_mask), to_dev(spec_lam_2f, val_mask), to_dev(spec_lam_s, val_mask))
    va_y = to_dev(gt, val_mask)
    te_x = (to_dev(spec_evm, test_mask), to_dev(spec_lam_f, test_mask), to_dev(spec_lam_2f, test_mask), to_dev(spec_lam_s, test_mask))
    te_y = to_dev(gt, test_mask)

    torch.manual_seed(42)
    model = DifferentiableRespiratoryFusion(F_GRID_RPM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-3)

    # Baseline (epoch 0 before gradient descent)
    with torch.no_grad():
        _, te_hard_init = model(*te_x)
        init_test_mae = float(torch.mean(torch.abs(te_hard_init - te_y)).item())
        init_params = model.export_params()

    jsonl_path = os.path.join("experiments", "logs", "gd_optimization_log.jsonl")
    csv_path = os.path.join("experiments", "logs", "gd_optimization_metrics.csv")
    best_path = os.path.join("experiments", "logs", "gd_best_params.json")

    best_val_mae = float("inf")
    best_state = None
    log_rows = []
    t_opt0 = time.perf_counter()

    with open(jsonl_path, "w") as jf:
        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad()
            tr_soft, tr_hard = model(*tr_x)
            loss = F.smooth_l1_loss(tr_soft, tr_y, beta=3.0) + 0.05 * (model.freq_tilt ** 2 + model.freq_quad ** 2)
            loss.backward()
            optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                va_soft, va_hard = model(*va_x)
                va_loss = F.smooth_l1_loss(va_soft, va_y, beta=3.0)
                te_soft, te_hard = model(*te_x)

                tr_mae = float(torch.mean(torch.abs(tr_hard - tr_y)).item())
                va_mae = float(torch.mean(torch.abs(va_hard - va_y)).item())
                te_mae = float(torch.mean(torch.abs(te_hard - te_y)).item())
                va_w5 = float(100.0 * torch.mean((torch.abs(va_hard - va_y) <= 5.0).float()).item())
                te_w5 = float(100.0 * torch.mean((torch.abs(te_hard - te_y) <= 5.0).float()).item())

                if va_mae < best_val_mae:
                    best_val_mae = va_mae
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                row = {
                    "epoch": epoch,
                    "lr": float(scheduler.get_last_lr()[0]),
                    "train_loss": float(loss.item()),
                    "val_loss": float(va_loss.item()),
                    "train_mae": tr_mae,
                    "val_mae": va_mae,
                    "test_mae": te_mae,
                    "val_within_5rpm": va_w5,
                    "test_within_5rpm": te_w5,
                    **model.export_params(),
                }
                log_rows.append(row)
                jf.write(json.dumps(row) + "\n")

            if epoch in (1, 50, 100, 200, args.epochs):
                print(
                    f"Epoch {epoch:03d}/{args.epochs} | loss={row['train_loss']:.2f} | "
                    f"train_MAE={tr_mae:.2f} | val_MAE={va_mae:.2f} | test_MAE={te_mae:.2f} "
                    f"(w5={te_w5:.1f}%) | wf={row['w_f']:.2f} beta={row['beta']:.2f} tilt={row['freq_tilt']:+.2f}",
                    flush=True,
                )

    opt_time = time.perf_counter() - t_opt0
    pd.DataFrame(log_rows).to_csv(csv_path, index=False)

    # Evaluate best validation checkpoint on held-out test set
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        _, te_hard_best = model(*te_x)
        _, va_hard_best = model(*va_x)
        _, tr_hard_best = model(*tr_x)
        best_test_mae = float(torch.mean(torch.abs(te_hard_best - te_y)).item())
        best_test_med = float(torch.median(torch.abs(te_hard_best - te_y)).item())
        best_test_w5 = float(100.0 * torch.mean((torch.abs(te_hard_best - te_y) <= 5.0).float()).item())
        te_np = te_hard_best.cpu().numpy()
        te_gt = te_y.cpu().numpy()
        best_test_r = float(np.corrcoef(te_gt, te_np)[0, 1])

        # Also compare against unoptimized full-clip Signed EVM on the exact same test split
        evm_only_test = F_GRID_RPM[np.argmax(spec_evm[test_mask, 0, :], axis=-1)]
        evm_test_mae = float(np.mean(np.abs(evm_only_test - te_gt)))
        evm_test_w5 = float(100.0 * np.mean(np.abs(evm_only_test - te_gt) <= 5.0))
        evm_test_r = float(np.corrcoef(te_gt, evm_only_test)[0, 1])

    summary = {
        "device": str(device),
        "gpu_name": gpu_name,
        "optimization_seconds": round(opt_time, 3),
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
        "n_test": int(test_mask.sum()),
        "baseline_evm_only_test": {"mae": evm_test_mae, "within_5rpm": evm_test_w5, "pearson_r": evm_test_r},
        "init_fusion_test_mae": init_test_mae,
        "best_gd_test": {
            "mae": best_test_mae,
            "median_ae": best_test_med,
            "within_5rpm": best_test_w5,
            "pearson_r": best_test_r,
        },
        "init_params": init_params,
        "learned_params": model.export_params(),
    }
    with open(best_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== GPU Gradient Descent Optimization Summary ===")
    print(json.dumps(summary, indent=2))

    # Plot optimization curves
    ldf = pd.DataFrame(log_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=200)
    axes[0].plot(ldf["epoch"], ldf["train_mae"], label="Train MAE", color="#1565c0", linewidth=1.8)
    axes[0].plot(ldf["epoch"], ldf["val_mae"], label="Validation MAE", color="#ef6c00", linewidth=1.8)
    axes[0].plot(ldf["epoch"], ldf["test_mae"], label="Held-Out Test MAE", color="#1b5e20", linewidth=2.0)
    axes[0].axhline(evm_test_mae, color="gray", linestyle="--", label=f"Baseline Signed EVM Test MAE ({evm_test_mae:.2f})")
    axes[0].set_xlabel("Gradient Descent Epoch (CUDA)")
    axes[0].set_ylabel("MAE (RPM)")
    axes[0].set_title(f"A. GPU Optimization Convergence ({gpu_name})", fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.3)

    axes[1].plot(ldf["epoch"], ldf["w_f"], label="$w_f$ (fundamental $\\lambda_1$)", linewidth=1.8)
    axes[1].plot(ldf["epoch"], ldf["w_2f"], label="$w_{2f}$ (harmonic $\\lambda_1$)", linewidth=1.8)
    axes[1].plot(ldf["epoch"], ldf["beta"], label="$\\beta$ (fusion gain)", linewidth=1.8)
    axes[1].plot(ldf["epoch"], ldf["freq_tilt"], label="Frequency tilt ($1/f$ comp.)", linewidth=1.8)
    axes[1].set_xlabel("Gradient Descent Epoch")
    axes[1].set_ylabel("Parameter Value")
    axes[1].set_title("B. Learned Spatio-Temporal Spectral Parameters", fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join("experiments", "figures", "fig11_gpu_gd_optimization.png"), dpi=220)
    fig.savefig(os.path.join("experiments", "figures", "fig11_gpu_gd_optimization.pdf"))
    plt.close(fig)
    print("Saved logs and figure experiments/figures/fig11_gpu_gd_optimization.png")


if __name__ == "__main__":
    main()
