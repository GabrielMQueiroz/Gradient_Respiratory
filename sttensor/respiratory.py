"""
Low-Cost Selective-Zone Spatio-Temporal Respiratory Rate Estimation.

Implements a unified, training-free, real-time pipeline:
1. Linear Mean-Ratio Photometric Normalization:
   I_t' = I_t * (mu_0 / (mu_t + eps)) cancels global multiplicative auto-exposure
   jumps algebraically from frame 0 while remaining strictly linear (no nonlinear
   2f harmonic distortion).
2. Fixed-Grid Soft Spatial Mask + Respiratory-Band Coarse Gating:
   Processes frames on a fixed downsampled grid (zero crop-shift impulses) and
   drives a continuous soft spatial mask W_ROI(x, y) from a cheap Dual-IIR
   respiratory-bandpass (0.23-1.67 Hz) energy map.
3. Global Background Camera-Motion Compensation:
   Estimates global handheld camera translation (vx_bg, vy_bg) from low-ROI-weight
   border pixels and subtracts it from chest velocity, entering the bed's reference
   frame at near-zero compute.
4. 4x4 Spatial Cell Bank + Cross-Spectral Dominant Eigenvalue PSD:
   Extracts signed gradient-projected velocity (vx_c, vy_c) and 3-tap median-despiked
   dominant eigenvalue lambda1_c across a 4x4 torso grid, fuses orthogonal axes via
   the frequency-domain cross-spectral dominant eigenvalue (100% rotation-invariant),
   and applies harmonic-ratio-gated asymmetric (f + 2f) eigenvalue fusion.
5. Truly Causal Dual-Axis Streaming DampedGoertzelBank + Calibrated SQI:
   Tracks online respiratory rate causally frame-by-frame with zero lookahead and
   computes a Signal Quality Index (SQI in [0, 1]) for clinical reliability gating.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from scipy.signal import butter, csd, medfilt, sosfilt, sosfilt_zi, sosfiltfilt, welch

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


class DampedGoertzelBank:
    """
    Stable, exponentially-windowed sliding Goertzel filter bank with DC blocker.

    Uses pole radius r = exp(-1 / (fps * window_sec)) < 1 for BIBO stability and
    tracks time-varying respiratory rates in O(K) operations per frame.
    """

    def __init__(
        self,
        fps: float,
        min_rpm: float = 12.0,
        max_rpm: float = 100.0,
        num_bins: int = 89,
        window_sec: float = 12.0,
        dc_alpha: float = 0.99,
    ):
        if fps <= 0.0:
            raise ValueError(f"fps must be positive, got {fps}.")
        if min_rpm <= 0.0 or max_rpm <= min_rpm:
            raise ValueError(
                f"Require 0 < min_rpm < max_rpm, got [{min_rpm}, {max_rpm}]."
            )

        self.fps = float(fps)
        self.freqs = np.linspace(min_rpm / 60.0, max_rpm / 60.0, num_bins)
        self.omegas = 2.0 * np.pi * self.freqs / self.fps
        self.r = float(np.exp(-1.0 / max(self.fps * window_sec, 1.0)))
        self.r_sq = self.r * self.r
        self.coeffs = 2.0 * self.r * np.cos(self.omegas)
        self.dc_alpha = float(dc_alpha)

        self.s1 = np.zeros(num_bins, dtype=np.float64)
        self.s2 = np.zeros(num_bins, dtype=np.float64)
        self._prev_x = 0.0
        self._prev_y = 0.0
        self._initialized = False

    def reset(self) -> None:
        self.s1.fill(0.0)
        self.s2.fill(0.0)
        self._prev_x = 0.0
        self._prev_y = 0.0
        self._initialized = False

    def update(self, sample: float) -> Tuple[float, np.ndarray]:
        """Update all frequency bins with a new scalar sample.

        Returns
        -------
        dominant_rpm : float
            Estimated dominant frequency in breaths per minute (RPM).
        energy : np.ndarray
            Instantaneous damped spectral power per bin.
        """
        x = float(sample)
        if not self._initialized:
            self._prev_x = x
            self._prev_y = 0.0
            self._initialized = True
            return float(self.freqs[0] * 60.0), np.zeros_like(self.freqs)

        # 1-pole DC blocker
        y = x - self._prev_x + self.dc_alpha * self._prev_y
        self._prev_x = x
        self._prev_y = y

        s0 = y + self.coeffs * self.s1 - self.r_sq * self.s2
        self.s2 = self.s1
        self.s1 = s0

        energy = np.maximum(
            self.s1 * self.s1 + self.r_sq * self.s2 * self.s2 - self.coeffs * self.s1 * self.s2,
            0.0,
        )
        max_idx = int(np.argmax(energy))
        return float(self.freqs[max_idx] * 60.0), energy


@dataclass
class SelectiveRespiratoryConfig:
    """Configuration for fixed-grid selective-zone respiratory estimation."""
    fps: float = 25.0
    min_rpm: float = 14.0
    max_rpm: float = 100.0
    proc_width: int = 240
    grid_rows: int = 4
    grid_cols: int = 4
    roi_ema_alpha: float = 0.06
    harmonic_weight: float = 0.50
    w_f: float = 0.70
    filter_order: int = 3
    gross_motion_z: float = 3.5
    photometric_norm: Union[str, bool] = "mean_ratio"  # "mean_ratio" (default), "none"/False
    bg_motion_comp: bool = True
    use_cell_bank: bool = True
    pre_emphasis: float = 0.25  # mild f^gamma pre-emphasis to counter 1/f sway


def _resize_gray(frame: np.ndarray, target_w: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= target_w:
        return frame.astype(np.float32, copy=False)
    scale = target_w / float(w)
    target_h = max(16, int(round(h * scale)))
    if _HAS_CV2:
        return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA).astype(np.float32)
    step = max(1, int(round(w / target_w)))
    return frame[::step, ::step].astype(np.float32)


def _fast_scharr(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if _HAS_CV2:
        gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0) * (1.0 / 32.0)
        gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1) * (1.0 / 32.0)
        return gx, gy
    from .gradients import scharr
    gx, gy = scharr(gray)
    return gx.astype(np.float32), gy.astype(np.float32)


def _fast_gaussian(arr: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    if _HAS_CV2:
        return cv2.GaussianBlur(arr, (ksize, ksize), sigma)
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(arr, sigma=sigma).astype(np.float32)


def _trimmed_mean(arr: np.ndarray) -> float:
    """Fast 10%-trimmed mean (resistant to bright hands/specularities)."""
    flat = arr.ravel()
    lo, hi = np.percentile(flat, [10.0, 90.0])
    mask = (flat >= lo) & (flat <= hi)
    if not np.any(mask):
        return float(np.mean(flat))
    return float(np.mean(flat[mask]))


class SelectiveRespiratoryEstimator:
    """
    Low-cost fixed-grid spatio-temporal gradient-gated respiratory rate estimator.

    Key properties:
    - Fixed-grid soft spatial weighting (zero crop-shift impulses).
    - Linear mean-ratio photometric gain normalization (exact auto-exposure
      invariance without nonlinear 2f harmonic distortion).
    - Respiratory-band Dual-IIR coarse gating to isolate cyclic breathing motion.
    - Background camera-motion subtraction for handheld robustness.
    - 4x4 spatial cell bank with cross-spectral dominant-eigenvalue PSD and
      harmonic-ratio-gated asymmetric (f + 2f) eigenvalue fusion.
    - Truly causal dual-axis streaming DampedGoertzelBank + calibrated SQI.
    """

    def __init__(self, config: Optional[SelectiveRespiratoryConfig] = None):
        self.cfg = config or SelectiveRespiratoryConfig()
        self.reset()

    def reset(self) -> None:
        self._ref_luma: Optional[float] = None
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_grad: Optional[Tuple[np.ndarray, np.ndarray]] = None

        # Per-pixel Dual-IIR bandpass state for respiratory-band ROI energy gating
        self._iir_fast: Optional[np.ndarray] = None
        self._iir_slow: Optional[np.ndarray] = None
        self._prev_bp_grad: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._roi_energy_map: Optional[np.ndarray] = None
        self._roi_norm: Tuple[float, float, float, float] = (0.15, 0.15, 0.85, 0.85)
        self._frame_idx: int = 0

        # Precompute FPS-calibrated Dual-IIR poles for respiratory band gating
        f_lo = self.cfg.min_rpm / 60.0
        f_hi = self.cfg.max_rpm / 60.0
        self._gamma_fast = float(np.clip(1.0 - np.exp(-2.0 * np.pi * f_hi / self.cfg.fps), 0.05, 0.65))
        self._gamma_slow = float(np.clip(1.0 - np.exp(-2.0 * np.pi * f_lo / self.cfg.fps), 0.01, self._gamma_fast * 0.45))

        # Causal streaming SOS Butterworth + Dual-Axis DampedGoertzelBank
        nyq = 0.5 * self.cfg.fps
        lo_n = float(np.clip(f_lo / nyq, 1e-4, 0.95))
        hi_n = float(np.clip(f_hi / nyq, lo_n + 1e-4, 0.98))
        self._stream_sos = butter(2, [lo_n, hi_n], btype="bandpass", output="sos")
        self._stream_zi_x = sosfilt_zi(self._stream_sos) * 0.0
        self._stream_zi_y = sosfilt_zi(self._stream_sos) * 0.0
        self._goertzel_x = DampedGoertzelBank(
            fps=self.cfg.fps, min_rpm=self.cfg.min_rpm, max_rpm=self.cfg.max_rpm, num_bins=87, window_sec=14.0
        )
        self._goertzel_y = DampedGoertzelBank(
            fps=self.cfg.fps, min_rpm=self.cfg.min_rpm, max_rpm=self.cfg.max_rpm, num_bins=87, window_sec=14.0
        )
        self._stream_rr_history: List[float] = []
        self._stream_snr_history: List[float] = []

        # Recorded 1D global ROI traces
        self.evm_vx_trace: List[float] = []
        self.evm_vy_trace: List[float] = []
        self.lambda1_trace: List[float] = []
        self.bg_motion_trace: List[float] = []
        self.motion_energy_trace: List[float] = []
        self.roi_history: List[Tuple[float, float, float, float]] = []

        # Recorded 4x4 cell bank traces: lists of (n_cells,) float32 arrays
        self.cell_vx_traces: List[np.ndarray] = []
        self.cell_vy_traces: List[np.ndarray] = []
        self.cell_lam1_traces: List[np.ndarray] = []

    def _apply_photometric_norm(self, gray: np.ndarray) -> np.ndarray:
        mode = self.cfg.photometric_norm
        if mode in (False, None, "none", "linear"):
            return gray
        # Linear mean-ratio gain normalization (strictly linear in I -> zero 2f distortion)
        cur_mu = _trimmed_mean(gray)
        if self._ref_luma is None:
            self._ref_luma = max(cur_mu, 1.0)
            return gray
        gain = self._ref_luma / max(cur_mu, 1.0)
        # Guard against extreme dark/covered-lens frames
        gain = float(np.clip(gain, 0.5, 2.0))
        return (gray * gain).astype(np.float32)

    def _update_soft_roi_mask(self, gray: np.ndarray) -> np.ndarray:
        """Compute continuous soft spatial mask W_ROI(x, y) in [0, 1] driven by
        respiratory-bandpass gradient difference energy."""
        if self._iir_fast is None or self._iir_fast.shape != gray.shape:
            self._iir_fast = gray.copy()
            self._iir_slow = gray.copy()
            self._roi_energy_map = np.ones_like(gray, dtype=np.float32)
            return np.ones_like(gray, dtype=np.float32)

        self._iir_fast += self._gamma_fast * (gray - self._iir_fast)
        self._iir_slow += self._gamma_slow * (gray - self._iir_slow)
        bp = self._iir_fast - self._iir_slow

        # Respiratory-band spatial gradient energy (suppresses static edges & slow drift)
        gx_bp, gy_bp = _fast_scharr(bp)
        inst_energy = gx_bp * gx_bp + gy_bp * gy_bp
        med = float(np.median(inst_energy)) + 1e-6
        clipped = np.minimum(inst_energy, 25.0 * med)
        smoothed = _fast_gaussian(clipped, ksize=11, sigma=3.0)

        if self._frame_idx <= 2 or self._roi_energy_map is None or self._roi_energy_map.shape != smoothed.shape:
            self._roi_energy_map = smoothed
        else:
            a = self.cfg.roi_ema_alpha
            self._roi_energy_map = (1.0 - a) * self._roi_energy_map + a * smoothed

        # Zero outer 6% border to suppress camera-edge artifacts
        h, w = self._roi_energy_map.shape
        my, mx = max(1, int(0.06 * h)), max(1, int(0.06 * w))
        emap = self._roi_energy_map.copy()
        emap[:my, :] = 0.0
        emap[h - my:, :] = 0.0
        emap[:, :mx] = 0.0
        emap[:, w - mx:] = 0.0

        p95 = float(np.percentile(emap, 95.0)) + 1e-6
        soft_mask = np.clip(emap / p95, 0.0, 1.0)
        # Sharpen softly so low-energy background is strongly suppressed
        soft_mask = soft_mask * soft_mask

        # Track approximate bounding box for visualization / compatibility
        if self._frame_idx >= 15 and (self._frame_idx % 15 == 0):
            ys, xs = np.where(soft_mask >= 0.25)
            if ys.size >= 16:
                y1 = int(np.percentile(ys, 10))
                y2 = int(np.percentile(ys, 90))
                x1 = int(np.percentile(xs, 10))
                x2 = int(np.percentile(xs, 90))
                if (y2 - y1) >= 8 and (x2 - x1) >= 8:
                    self._roi_norm = (x1 / w, y1 / h, x2 / w, y2 / h)

        return soft_mask

    def process_frame(
        self,
        frame: np.ndarray,
        roi_override: Optional[np.ndarray] = None,
        roi_gate: Optional[np.ndarray] = None,
        bg_mask_override: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Process a single BGR or grayscale frame on a fixed grid in <2 ms.

        Optional external ROI / background masks (e.g. from YOLO-seg or Depth Anything V2):
        - ``roi_override``: float32 mask in [0, 1] replacing the Dual-IIR soft mask.
        - ``roi_gate``: float32 mask in [0, 1] multiplicatively gating the Dual-IIR soft mask.
        - ``bg_mask_override``: boolean mask defining background pixels for camera-motion compensation.
        """
        if frame.ndim == 3:
            if _HAS_CV2:
                gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray_full = np.mean(frame, axis=2)
        else:
            gray_full = frame

        gray = _resize_gray(gray_full, self.cfg.proc_width)
        gray = self._apply_photometric_norm(gray)

        iir_soft_mask = self._update_soft_roi_mask(gray)
        soft_mask = iir_soft_mask
        H, W = gray.shape

        if roi_override is not None:
            m_ov = np.asarray(roi_override, dtype=np.float32)
            if m_ov.shape[:2] != (H, W):
                m_ov = cv2.resize(m_ov, (W, H), interpolation=cv2.INTER_LINEAR) if _HAS_CV2 else m_ov
            soft_mask = np.clip(m_ov, 0.0, 1.0)
        elif roi_gate is not None:
            m_gt = np.asarray(roi_gate, dtype=np.float32)
            if m_gt.shape[:2] != (H, W):
                m_gt = cv2.resize(m_gt, (W, H), interpolation=cv2.INTER_LINEAR) if _HAS_CV2 else m_gt
            gated = soft_mask * np.clip(m_gt, 0.0, 1.0)
            g_max = float(np.max(gated))
            if g_max > 1e-6:
                soft_mask = gated / g_max

        gx, gy = _fast_scharr(gray)

        n_cells = self.cfg.grid_rows * self.cfg.grid_cols
        vx, vy, lam1_mean, bg_mag, energy = 0.0, 0.0, 0.0, 0.0, 0.0
        c_vx = np.zeros(n_cells, dtype=np.float32)
        c_vy = np.zeros(n_cells, dtype=np.float32)
        c_lam1 = np.zeros(n_cells, dtype=np.float32)

        if self._prev_gray is not None and self._prev_grad is not None and self._prev_gray.shape == gray.shape:
            it = gray - self._prev_gray
            dx = gx - self._prev_grad[0]
            dy = gy - self._prev_grad[1]

            # Spatio-temporal structure tensor T(D) on fixed grid
            txx = _fast_gaussian(dx * dx, ksize=5, sigma=1.0)
            tyy = _fast_gaussian(dy * dy, ksize=5, sigma=1.0)
            txy = _fast_gaussian(dx * dy, ksize=5, sigma=1.0)

            trace = txx + tyy
            delta = np.hypot(txx - tyy, 2.0 * txy)
            lambda1 = 0.5 * (trace + delta)
            coh = np.clip(delta / (trace + 1e-6), 0.0, 1.0)

            # Per-pixel optical velocity projection (avoids opposite-edge cancellation)
            grad_sq = gx * gx + gy * gy + 1.0
            vx_map = -(it * gx) / grad_sq
            vy_map = -(it * gy) / grad_sq

            # Global background camera-motion compensation from low-ROI-weight pixels
            vx_bg, vy_bg = 0.0, 0.0
            if self.cfg.bg_motion_comp and self._frame_idx >= 5:
                if bg_mask_override is not None:
                    m_bg = np.asarray(bg_mask_override, dtype=np.uint8)
                    if m_bg.shape[:2] != (H, W):
                        m_bg = cv2.resize(m_bg, (W, H), interpolation=cv2.INTER_NEAREST) if _HAS_CV2 else m_bg
                    bg_mask = (m_bg > 0) & (iir_soft_mask < 0.10) & (grad_sq > 4.0)
                else:
                    bg_mask = (soft_mask < 0.10) & (grad_sq > 4.0)
                if int(np.count_nonzero(bg_mask)) >= 32:
                    vx_bg = float(np.median(vx_map[bg_mask]))
                    vy_bg = float(np.median(vy_map[bg_mask]))
                    bg_mag = float(np.hypot(vx_bg, vy_bg))
                    vx_map = vx_map - vx_bg
                    vy_map = vy_map - vy_bg

            # Combined spatio-temporal + soft ROI weight
            st_weight = soft_mask * coh * np.sqrt(np.maximum(lambda1, 0.0))
            w_sum = float(np.sum(st_weight)) + 1e-6

            vx = float(np.sum(st_weight * vx_map) / w_sum)
            vy = float(np.sum(st_weight * vy_map) / w_sum)
            lam1_mean = float(np.sum(soft_mask * coh * lambda1) / (float(np.sum(soft_mask)) + 1e-6))
            energy = float(np.mean(np.abs(it)))

            # 4x4 spatial cell bank across inner 88% of frame
            if self.cfg.use_cell_bank:
                y_edges = np.linspace(int(0.06 * H), int(0.94 * H), self.cfg.grid_rows + 1, dtype=int)
                x_edges = np.linspace(int(0.06 * W), int(0.94 * W), self.cfg.grid_cols + 1, dtype=int)
                idx = 0
                for r in range(self.cfg.grid_rows):
                    y0, y1 = y_edges[r], y_edges[r + 1]
                    for c in range(self.cfg.grid_cols):
                        x0, x1 = x_edges[c], x_edges[c + 1]
                        wc = st_weight[y0:y1, x0:x1]
                        ws = float(np.sum(wc))
                        if ws > 1e-6:
                            c_vx[idx] = float(np.sum(wc * vx_map[y0:y1, x0:x1]) / ws)
                            c_vy[idx] = float(np.sum(wc * vy_map[y0:y1, x0:x1]) / ws)
                            c_lam1[idx] = float(np.mean(coh[y0:y1, x0:x1] * lambda1[y0:y1, x0:x1]))
                        idx += 1

        # Truly causal dual-axis streaming DampedGoertzelBank update
        vx_f, self._stream_zi_x = sosfilt(self._stream_sos, [vx], zi=self._stream_zi_x)
        vy_f, self._stream_zi_y = sosfilt(self._stream_sos, [vy], zi=self._stream_zi_y)
        _, ex = self._goertzel_x.update(float(vx_f[0]))
        _, ey = self._goertzel_y.update(float(vy_f[0]))
        e_dual = ex + ey  # exact rotation invariance via Parseval
        if self._frame_idx >= int(self.cfg.fps * 4.0) and float(np.max(e_dual)) > 0.0:
            pk = int(np.argmax(e_dual))
            rr_now = float(self._goertzel_x.freqs[pk] * 60.0)
            snr_now = float(e_dual[pk] / (float(np.median(e_dual)) + 1e-12))
            self._stream_rr_history.append(rr_now)
            self._stream_snr_history.append(snr_now)

        self._prev_gray = gray
        self._prev_grad = (gx, gy)
        self._frame_idx += 1

        self.evm_vx_trace.append(vx)
        self.evm_vy_trace.append(vy)
        self.lambda1_trace.append(lam1_mean)
        self.bg_motion_trace.append(bg_mag)
        self.motion_energy_trace.append(energy)
        self.roi_history.append(self._roi_norm)
        self.cell_vx_traces.append(c_vx)
        self.cell_vy_traces.append(c_vy)
        self.cell_lam1_traces.append(c_lam1)

        return {
            "vx": vx,
            "vy": vy,
            "lambda1": lam1_mean,
            "bg_motion": bg_mag,
            "energy": energy,
        }

    def _bandpass_and_clean(
        self, sig: np.ndarray, f_low: float, f_high: float
    ) -> np.ndarray:
        x = np.asarray(sig, dtype=np.float64)
        if x.size < 16:
            return x
        x = x - np.median(x)
        mad = float(np.median(np.abs(x))) * 1.4826 + 1e-9
        limit = self.cfg.gross_motion_z * mad
        x = np.clip(x, -limit, limit)

        nyq = 0.5 * self.cfg.fps
        lo = np.clip(f_low / nyq, 1e-4, 0.95)
        hi = np.clip(f_high / nyq, lo + 1e-4, 0.98)
        sos = butter(self.cfg.filter_order, [lo, hi], btype="bandpass", output="sos")
        if x.size > 3 * (2 * self.cfg.filter_order + 1):
            return sosfiltfilt(sos, x)
        return sosfilt(sos, x)

    def _cross_spectral_dominant_psd(
        self, vx: np.ndarray, vy: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Rotation-invariant frequency-domain dominant eigenvalue of the 2x2
        cross-spectral density matrix of (vx, vy)."""
        n = len(vx)
        nperseg = min(n, max(64, int(self.cfg.fps * 20)))
        nfft = max(2048, nperseg * 4)
        freqs, sxx = welch(vx, fs=self.cfg.fps, window="hann", nperseg=nperseg, noverlap=nperseg // 2, nfft=nfft)
        _, syy = welch(vy, fs=self.cfg.fps, window="hann", nperseg=nperseg, noverlap=nperseg // 2, nfft=nfft)
        _, sxy = csd(vx, vy, fs=self.cfg.fps, window="hann", nperseg=nperseg, noverlap=nperseg // 2, nfft=nfft)
        p_dom = 0.5 * (sxx + syy) + np.sqrt(0.25 * (sxx - syy) ** 2 + np.abs(sxy) ** 2)
        return freqs, np.maximum(np.real(p_dom), 0.0)

    def _welch_psd(self, sig: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(sig)
        nperseg = min(n, max(64, int(self.cfg.fps * 20)))
        nfft = max(2048, nperseg * 4)
        return welch(sig, fs=self.cfg.fps, window="hann", nperseg=nperseg, noverlap=nperseg // 2, nfft=nfft)

    def _compute_window_spectra(
        self,
        vx_sig: np.ndarray,
        vy_sig: np.ndarray,
        lam1_desp: np.ndarray,
        f_low: float,
        f_high: float,
        cell_vx: Optional[np.ndarray] = None,
        cell_vy: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute normalized band spectra with cross-spectral PSD, optional 4x4 cell
        SNR pooling, mild pre-emphasis, and harmonic-ratio-gated f + 2f fusion."""
        freqs, psd_evm = self._cross_spectral_dominant_psd(vx_sig, vy_sig)
        band = (freqs >= f_low) & (freqs <= f_high)
        f_band = freqs[band]
        if f_band.size == 0:
            empty = np.array([], dtype=np.float64)
            return empty, empty, empty, empty, empty

        # Mild f^gamma pre-emphasis to counter 1/f handheld sway attenuation at high RR
        emph = (f_band / max(f_low, 1e-3)) ** self.cfg.pre_emphasis if self.cfg.pre_emphasis != 0.0 else 1.0

        p_global = psd_evm[band] * emph
        p_global_n = p_global / (np.max(p_global) + 1e-12)

        # Combine with top-SNR cells from 4x4 spatial cell bank
        if self.cfg.use_cell_bank and cell_vx is not None and cell_vy is not None and cell_vx.shape[1] > 0:
            cell_psds = []
            cell_snrs = []
            for c in range(cell_vx.shape[1]):
                cx = cell_vx[:, c]
                cy = cell_vy[:, c]
                if float(np.std(cx)) + float(np.std(cy)) < 1e-8:
                    continue
                _, pc_full = self._cross_spectral_dominant_psd(cx, cy)
                pc = pc_full[band] * emph
                mx = float(np.max(pc))
                if mx <= 1e-12:
                    continue
                snr_c = mx / (float(np.median(pc)) + 1e-12)
                cell_psds.append(pc / mx)
                cell_snrs.append(snr_c)
            if cell_psds:
                # Top-4 highest-SNR cells weighted by SNR^2
                order = np.argsort(cell_snrs)[::-1][:4]
                w_c = np.array([cell_snrs[i] ** 2 for i in order], dtype=np.float64)
                w_c /= np.sum(w_c) + 1e-12
                p_cells = np.sum([w_c[k] * cell_psds[order[k]] for k in range(len(order))], axis=0)
                p_cells /= np.max(p_cells) + 1e-12
                p_evm_n = 0.45 * p_global_n + 0.55 * p_cells
                p_evm_n /= np.max(p_evm_n) + 1e-12
            else:
                p_evm_n = p_global_n
        else:
            p_evm_n = p_global_n

        # Eigenvalue shifts: fundamental f and 2nd harmonic 2f
        lam1_f_bp = self._bandpass_and_clean(lam1_desp, f_low, f_high)
        lam1_2f_bp = self._bandpass_and_clean(
            lam1_desp, 2.0 * f_low, min(2.0 * f_high, 0.48 * self.cfg.fps)
        )
        _, psd_lam_f = self._welch_psd(lam1_f_bp)
        _, psd_lam_2f = self._welch_psd(lam1_2f_bp)

        p_lam_f = psd_lam_f[band] * emph
        p_lam_f_n = p_lam_f / (np.max(p_lam_f) + 1e-12)

        p_lam_2f_at_2f = np.interp(2.0 * f_band, freqs, psd_lam_2f, left=0.0, right=0.0)
        p_lam_2f_n = p_lam_2f_at_2f / (np.max(p_lam_2f_at_2f) + 1e-12)

        # Harmonic-ratio gate: prevent fundamental lambda1(f0) on fast breathers
        # from reinforcing a false f0/2 subharmonic when EVM is already stronger at 2f
        p_evm_at_2f = np.interp(2.0 * f_band, f_band, p_evm_n, left=0.0, right=0.0)
        gate_2f = np.clip(1.0 - p_evm_at_2f / (p_evm_n + 1e-6), 0.0, 1.0)
        p_lam_2f_gated = p_lam_2f_n * gate_2f

        w_f = float(np.clip(self.cfg.w_f, 0.0, 1.0))
        w_2f = 1.0 - w_f
        p_fused = p_evm_n * (1.0 + self.cfg.harmonic_weight * (w_f * p_lam_f_n + w_2f * p_lam_2f_gated))
        p_fused /= np.max(p_fused) + 1e-12

        return f_band, p_evm_n, p_lam_f_n, p_lam_2f_n, p_fused

    def estimate_rr(self) -> Dict[str, float]:
        """Estimate respiratory rate (RPM) and calibrated Signal Quality Index (SQI)."""
        if len(self.evm_vy_trace) < 32:
            return {
                "rr_fused_rpm": 0.0,
                "rr_windowed_rpm": 0.0,
                "rr_evm_rpm": 0.0,
                "rr_lambda1_f_rpm": 0.0,
                "rr_lambda1_half_rpm": 0.0,
                "rr_online_goertzel_rpm": 0.0,
                "snr": 0.0,
                "sqi": 0.0,
            }

        f_low = self.cfg.min_rpm / 60.0
        f_high = self.cfg.max_rpm / 60.0

        vx_bp = self._bandpass_and_clean(np.array(self.evm_vx_trace[1:]), f_low, f_high)
        vy_bp = self._bandpass_and_clean(np.array(self.evm_vy_trace[1:]), f_low, f_high)
        lam1_desp = medfilt(np.array(self.lambda1_trace[1:], dtype=np.float64), kernel_size=3)

        # Clean cell-bank traces
        cell_vx_bp = None
        cell_vy_bp = None
        if self.cfg.use_cell_bank and len(self.cell_vx_traces) > 1:
            raw_cx = np.stack(self.cell_vx_traces[1:], axis=0)  # (T, C)
            raw_cy = np.stack(self.cell_vy_traces[1:], axis=0)
            cell_vx_bp = np.column_stack(
                [self._bandpass_and_clean(raw_cx[:, c], f_low, f_high) for c in range(raw_cx.shape[1])]
            )
            cell_vy_bp = np.column_stack(
                [self._bandpass_and_clean(raw_cy[:, c], f_low, f_high) for c in range(raw_cy.shape[1])]
            )

        f_band, p_evm_n, p_lam_f_n, p_lam_2f_n, p_fused = self._compute_window_spectra(
            vx_bp, vy_bp, lam1_desp, f_low, f_high, cell_vx_bp, cell_vy_bp
        )
        if f_band.size == 0:
            return {
                "rr_fused_rpm": 0.0,
                "rr_windowed_rpm": 0.0,
                "rr_evm_rpm": 0.0,
                "rr_lambda1_f_rpm": 0.0,
                "rr_lambda1_half_rpm": 0.0,
                "rr_online_goertzel_rpm": 0.0,
                "snr": 0.0,
                "sqi": 0.0,
            }

        idx_fused = int(np.argmax(p_fused))
        idx_evm = int(np.argmax(p_evm_n))
        idx_lam_f = int(np.argmax(p_lam_f_n))
        idx_lam_2f = int(np.argmax(p_lam_2f_n))

        rr_fused = float(f_band[idx_fused] * 60.0)
        rr_evm = float(f_band[idx_evm] * 60.0)
        rr_lam_f = float(f_band[idx_lam_f] * 60.0)
        rr_lam_half = float(f_band[idx_lam_2f] * 60.0)
        snr = float(p_fused[idx_fused] / (float(np.median(p_fused)) + 1e-12))

        # Sliding-window SNR-weighted median across overlapping 16s windows
        win_len = int(round(self.cfg.fps * 16.0))
        step = max(1, win_len // 2)
        win_rrs: List[float] = []
        win_snrs: List[float] = []
        if len(vx_bp) >= win_len + step:
            for start in range(0, len(vx_bp) - win_len + 1, step):
                end = start + win_len
                cx_w = cell_vx_bp[start:end] if cell_vx_bp is not None else None
                cy_w = cell_vy_bp[start:end] if cell_vy_bp is not None else None
                fb_w, _, _, _, pf_w = self._compute_window_spectra(
                    vx_bp[start:end], vy_bp[start:end], lam1_desp[start:end], f_low, f_high, cx_w, cy_w
                )
                if fb_w.size == 0:
                    continue
                iw = int(np.argmax(pf_w))
                win_rrs.append(float(fb_w[iw] * 60.0))
                win_snrs.append(float(pf_w[iw] / (float(np.median(pf_w)) + 1e-12)))

        if win_rrs:
            order = np.argsort(win_rrs)
            s_rr = np.array(win_rrs)[order]
            s_w = np.array(win_snrs)[order]
            cum_w = np.cumsum(s_w)
            rr_windowed = float(s_rr[np.searchsorted(cum_w, 0.5 * cum_w[-1])])
            win_iqr = float(np.percentile(win_rrs, 75) - np.percentile(win_rrs, 25))
            consistency = 1.0 / (1.0 + win_iqr / 6.0)
        else:
            rr_windowed = rr_fused
            consistency = 0.5

        # Truly causal online Goertzel summary: SNR-weighted median over causal trajectory
        if self._stream_rr_history:
            s_arr = np.array(self._stream_rr_history, dtype=np.float64)
            w_arr = np.array(self._stream_snr_history, dtype=np.float64)
            ord_g = np.argsort(s_arr)
            cum_g = np.cumsum(w_arr[ord_g])
            rr_goertzel = float(s_arr[ord_g][np.searchsorted(cum_g, 0.5 * cum_g[-1])])
        else:
            rr_goertzel = rr_fused

        # Calibrated Signal Quality Index (SQI in [0, 1])
        snr_score = float(np.clip((snr - 2.0) / 14.0, 0.0, 1.0))
        bg_arr = np.array(self.bg_motion_trace[1:], dtype=np.float64)
        calm_frac = float(np.mean(bg_arr < 0.25)) if bg_arr.size else 1.0
        sqi = float(np.clip(0.50 * snr_score + 0.35 * consistency + 0.15 * calm_frac, 0.0, 1.0))

        return {
            "rr_fused_rpm": rr_fused,
            "rr_windowed_rpm": rr_windowed,
            "rr_evm_rpm": rr_evm,
            "rr_lambda1_f_rpm": rr_lam_f,
            "rr_lambda1_half_rpm": rr_lam_half,
            "rr_online_goertzel_rpm": rr_goertzel,
            "snr": snr,
            "sqi": sqi,
        }
