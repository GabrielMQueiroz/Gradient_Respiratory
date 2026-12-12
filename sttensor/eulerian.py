"""
Eulerian Motion Magnification and Structural Deconvolution Module.

Provides pose-agnostic Eulerian processing with:
- Dual-IIR temporal bandpass filtering (isolates physiological micro-motion)
- Structure tensor coherence weighting / gating (suppresses flat noise, tracks contours)
- Non-linear anti-blooming limiter (hyperbolic tangent dynamic compression)
- Color EVM magnification & Phase-Contrast Relief synthesis
"""

from typing import Tuple, Optional
import numpy as np
import cv2
from scipy.signal import butter, sosfilt, sosfilt_zi


class EulerianConfig:
    """Configuration parameters for the Eulerian processing engine."""
    def __init__(
        self,
        alpha: float = 35.0,
        tau: float = 8.0,
        gamma_fast: float = 0.20,
        gamma_slow_ratio: float = 0.15,
        gradient_scale: float = 1.2,
        coherence_th: float = 0.08,
        artifact_gate: float = 0.22,
        gate_mode: int = 0,  # 0: Soft AGC, 1: Hard Freeze, 2: Bypass
        use_butterworth: bool = False,
        fps: float = 30.0,
        f_low: float = 0.20,
        f_high: float = 1.65,
        filter_order: int = 2,
        use_scharr: bool = False,
        use_st_gating: bool = False,
        signed_projection: bool = False,
    ):
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.soft_clamp = float(tau)
        self.gamma_fast = float(gamma_fast)
        self.gamma_slow = float(gamma_fast * gamma_slow_ratio)
        self.gradient_scale = float(gradient_scale)
        self.coherence_th = float(coherence_th)
        self.artifact_gate = float(artifact_gate)
        self.gate_mode = int(gate_mode)
        self.use_butterworth = bool(use_butterworth)
        self.fps = float(fps)
        self.f_low = float(f_low)
        self.f_high = float(f_high)
        self.filter_order = int(filter_order)
        self.use_scharr = bool(use_scharr)
        self.use_st_gating = bool(use_st_gating)
        self.signed_projection = bool(signed_projection)


class EulerianEngine:
    """
    Pose-agnostic rotation-invariant Eulerian Motion Magnification and Deconvolution.
    Operates on any region of interest (ROI) or full frame.
    """
    def __init__(self, width: int = 240, height: int = 180):
        self.w = width
        self.h = height
        self.iir_slow = np.zeros((height, width), dtype=np.float32)
        self.iir_fast = np.zeros((height, width), dtype=np.float32)
        self.prev_ix: Optional[np.ndarray] = None
        self.prev_iy: Optional[np.ndarray] = None
        self._sos: Optional[np.ndarray] = None
        self._sos_zi: Optional[np.ndarray] = None
        self._sos_key: Optional[Tuple[float, float, float, int]] = None
        self.is_initialized = False

    def reset(self):
        """Reset internal temporal filter state buffers."""
        self.is_initialized = False
        self.prev_ix = None
        self.prev_iy = None
        self._sos_zi = None

    def _init_butterworth(self, gray: np.ndarray, cfg: EulerianConfig) -> None:
        nyq = 0.5 * cfg.fps
        low = np.clip(cfg.f_low / nyq, 1e-4, 0.98)
        high = np.clip(cfg.f_high / nyq, low + 1e-4, 0.99)
        self._sos = butter(cfg.filter_order, [low, high], btype="bandpass", output="sos")
        zi_unit = sosfilt_zi(self._sos)  # shape (n_sections, 2)
        # Initialize per-pixel filter state at the first frame's intensity
        self._sos_zi = zi_unit[:, :, np.newaxis, np.newaxis] * gray[np.newaxis, np.newaxis, :, :]
        self._sos_key = (cfg.fps, cfg.f_low, cfg.f_high, cfg.filter_order)

    def process(
        self,
        patch_bgr: np.ndarray,
        cfg: Optional[EulerianConfig] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, bool]:
        """
        Process a single image patch or frame.

        Parameters
        ----------
        patch_bgr : np.ndarray
            BGR image patch (H, W, 3) or grayscale (H, W).
        cfg : Optional[EulerianConfig]
            Runtime configuration parameters.

        Returns
        -------
        magnified_bgr : np.ndarray
            Motion-magnified image patch (uint8 BGR).
        relief_bgr : np.ndarray
            Phase-contrast motion relief embossed visualization (uint8 BGR).
        coherence_map : np.ndarray
            Structure tensor coherence map in [0, 1].
        motion_scalar : float
            Deconvolved 1D motion scalar (mean coherence-weighted displacement).
        motion_energy : float
            Mean absolute temporal bandpass energy.
        is_gated : bool
            Whether motion energy exceeded the artifact gate.
        """
        if cfg is None:
            cfg = EulerianConfig()

        if patch_bgr.ndim == 2:
            gray = patch_bgr.astype(np.float32)
            patch_3ch = cv2.cvtColor(patch_bgr, cv2.COLOR_GRAY2BGR)
        else:
            gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            patch_3ch = patch_bgr

        # Initialize filter states on first run or shape change
        if not self.is_initialized or self.iir_slow.shape != gray.shape:
            self.iir_slow = gray.copy()
            self.iir_fast = gray.copy()
            if cfg.use_butterworth:
                self._init_butterworth(gray, cfg)
            self.prev_ix = None
            self.prev_iy = None
            self.is_initialized = True
            empty_coh = np.zeros_like(gray)
            neutral_relief = np.full_like(patch_3ch, 128)
            return patch_3ch.copy(), neutral_relief, empty_coh, 0.0, 0.0, False

        # 1. Temporal Bandpass Filter (SOS Butterworth or fast Dual-IIR)
        if cfg.use_butterworth:
            key = (cfg.fps, cfg.f_low, cfg.f_high, cfg.filter_order)
            if self._sos is None or self._sos_zi is None or self._sos_key != key:
                self._init_butterworth(gray, cfg)
            bp_out, self._sos_zi = sosfilt(
                self._sos, gray[np.newaxis, :, :], axis=0, zi=self._sos_zi
            )
            bandpass = bp_out[0].astype(np.float32)
        else:
            self.iir_slow += cfg.gamma_slow * (gray - self.iir_slow)
            self.iir_fast += cfg.gamma_fast * (gray - self.iir_fast)
            bandpass = self.iir_fast - self.iir_slow

        # 2. Spatial Gradients Ix, Iy (Scharr or Sobel)
        if cfg.use_scharr:
            g_scale = cfg.gradient_scale / 32.0
            ix = cv2.Scharr(gray, cv2.CV_32F, 1, 0) * g_scale
            iy = cv2.Scharr(gray, cv2.CV_32F, 0, 1) * g_scale
        else:
            g_scale = cfg.gradient_scale * 0.125
            ix = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * g_scale
            iy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * g_scale

        # 3. Structure Tensor integration (spatio-temporal D or static grad)
        if cfg.use_st_gating and self.prev_ix is not None:
            dx = ix - self.prev_ix
            dy = iy - self.prev_iy
            gx_t, gy_t = dx, dy
        else:
            gx_t, gy_t = ix, iy

        self.prev_ix = ix
        self.prev_iy = iy

        if cfg.use_scharr:
            jxx = cv2.GaussianBlur(gx_t * gx_t, (3, 3), 0.8)
            jyy = cv2.GaussianBlur(gy_t * gy_t, (3, 3), 0.8)
            jxy = cv2.GaussianBlur(gx_t * gy_t, (3, 3), 0.8)
        else:
            jxx = cv2.boxFilter(gx_t * gx_t, -1, (3, 3))
            jyy = cv2.boxFilter(gy_t * gy_t, -1, (3, 3))
            jxy = cv2.boxFilter(gx_t * gy_t, -1, (3, 3))

        # 4. Rotation-Invariant Coherence Formula:
        diff = jxx - jyy
        trace = jxx + jyy
        num = (diff * diff) + (4.0 * jxy * jxy)
        den = (trace * trace) + 1e-4

        coherence = np.clip(num / den, 0.0, 1.0)
        coherence_mask = np.where(coherence >= cfg.coherence_th, coherence, 0.0)

        # 5. Motion Energy & Gross Motion Gate Evaluation
        motion_energy = float(np.mean(np.abs(bandpass)))
        is_gated = (cfg.gate_mode != 2) and (motion_energy > cfg.artifact_gate)

        effective_alpha = cfg.alpha
        if is_gated:
            if cfg.gate_mode == 1:  # Hard Freeze
                effective_alpha = 0.0
            else:  # Soft AGC: quadratically scales down excess energy
                excess = motion_energy / max(1e-4, cfg.artifact_gate)
                effective_alpha = cfg.alpha / (1.0 + excess * excess)

        # 6. Anti-Blooming Soft Limiter (Hyperbolic Tangent)
        tau = max(1.0, cfg.soft_clamp)
        clamped_motion = tau * np.tanh(bandpass / tau)
        magnified_delta = effective_alpha * coherence_mask * clamped_motion

        # 7. Synthesize magnified output image (Color EVM)
        out_bgr = patch_3ch.astype(np.float32)
        out_bgr[:, :, 0] += magnified_delta * 1.15  # Blue channel
        out_bgr[:, :, 1] += magnified_delta * 0.95  # Green channel
        out_bgr[:, :, 2] += magnified_delta         # Red channel
        out_bgr = np.clip(out_bgr, 0, 255).astype(np.uint8)

        # 8. Synthesize High-Gain Motion Band Relief (Phase-Contrast / Schlieren Embossed View)
        diff_vis = np.clip(128.0 + clamped_motion * 18.0, 0, 255).astype(np.uint8)
        relief_bgr = cv2.cvtColor(diff_vis, cv2.COLOR_GRAY2BGR)

        # 9. Coherence-weighted motion scalar (rotation-invariant signed gradient projection)
        if cfg.signed_projection:
            grad_norm_sq = ix * ix + iy * iy + 1e-3
            den_proj = np.sum(coherence_mask * grad_norm_sq) + 1e-6
            vx_proj = np.sum(coherence_mask * clamped_motion * ix) / den_proj
            vy_proj = np.sum(coherence_mask * clamped_motion * iy) / den_proj
            # Preserve dominant axis sign while remaining rotation-invariant in magnitude
            dom_sign = 1.0 if abs(vy_proj) >= abs(vx_proj) else (1.0 if vx_proj >= 0 else -1.0)
            if abs(vy_proj) >= abs(vx_proj):
                dom_sign = 1.0 if vy_proj >= 0 else -1.0
            motion_scalar = float(dom_sign * np.hypot(vx_proj, vy_proj))
        else:
            motion_scalar = float(np.mean(coherence_mask * clamped_motion))

        return out_bgr, relief_bgr, coherence, motion_scalar, motion_energy, is_gated
