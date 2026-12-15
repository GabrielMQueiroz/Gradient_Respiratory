"""
Depth-Analysis Foreground ROI & SQI-Triggered Fallback for Directional EVM.

Provides:
- ``build_plateau_depth_roi``: scale- and shift-invariant sigmoid-plateau
  foreground depth weight from a monocular disparity map (Depth Anything V2).
- ``select_sqi_depth_fallback``: activates Depth-ROI gating only when the
  baseline Dual-IIR estimator reports low signal quality (SQI < threshold),
  preserving zero-overhead CPU operation on clean scenes while acting as a
  safety net on cluttered or difficult recordings.
"""

from typing import Dict, Tuple
import numpy as np


def build_plateau_depth_roi(
    depth: np.ndarray,
    slope: float = 3.5,
    fg_z_cutoff: float = -0.15,
    bg_z_cutoff: float = -0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a relative disparity map (higher = closer) into a soft foreground
    weight ``W_depth`` in [0, 1] and a far-background boolean mask ``bg_mask``.

    Uses a sigmoid plateau over the per-frame z-scored disparity so that the
    entire foreground torso receives near-uniform high weight (instead of being
    compressed by a closer hand or blanket edge), while far background pixels
    (``z < fg_z_cutoff``) are suppressed to zero.
    """
    d = np.asarray(depth, dtype=np.float32)
    mu = float(np.mean(d))
    sd = float(np.std(d))
    if sd <= 1e-6:
        return np.ones_like(d, dtype=np.float32), np.zeros(d.shape, dtype=bool)

    z = (d - mu) / sd
    w_depth = 1.0 / (1.0 + np.exp(-float(slope) * z))
    w_depth = np.where(z > float(fg_z_cutoff), w_depth, 0.0).astype(np.float32)
    bg_mask = z < float(bg_z_cutoff)
    return w_depth, bg_mask


def compute_roi_depth_overlap(iir_soft_mask: np.ndarray, w_depth: np.ndarray) -> float:
    """Fraction of Dual-IIR respiratory-band energy lying inside the depth foreground."""
    w_iir = np.asarray(iir_soft_mask, dtype=np.float64)
    w_dep = np.asarray(w_depth, dtype=np.float64)
    denom = float(np.sum(w_iir))
    if denom <= 1e-9:
        return 1.0
    return float(np.sum(w_iir * w_dep) / denom)


def select_sqi_depth_fallback(
    baseline_res: Dict[str, float],
    depth_res: Dict[str, float],
    sqi_threshold: float = 0.45,
) -> Dict[str, object]:
    """Select between baseline Dual-IIR EVM and Depth-ROI-gated EVM using baseline SQI.

    When ``baseline_res['sqi'] >= sqi_threshold`` (clean scene), returns the
    baseline estimate unchanged. When ``baseline_res['sqi'] < sqi_threshold``
    (low-SQI / cluttered scene), switches to the Depth-ROI-gated estimate.
    """
    use_depth = float(baseline_res.get("sqi", 0.0)) < float(sqi_threshold)
    chosen = depth_res if use_depth else baseline_res
    return {
        **chosen,
        "used_depth_fallback": bool(use_depth),
        "baseline_sqi": float(baseline_res.get("sqi", 0.0)),
    }
