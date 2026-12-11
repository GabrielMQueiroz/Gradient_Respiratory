"""
Low-Cost Selective-Zone Spatio-Temporal Respiratory Rate Estimation.

Implements a three-stage low-compute pipeline:
1. Coarse spatio-temporal gradient gating: downsamples frames to localize the
   active micro-motion zone (ROI) using D = grad(I_t) - grad(I_{t-1}) without
   requiring a per-frame neural pose detector.
2. Selective-zone Eulerian & Eigenvalue extraction: computes signed
   gradient-projected Eulerian displacement (oscillating at fundamental f) and
   structure-tensor dominant eigenvalue shifts lambda1 (oscillating at 2f)
   strictly inside the localized ROI.
3. Harmonic f / 2f spectral fusion: combines FPS-calibrated bandpass spectra
   of the signed Eulerian displacement at f with the eigenvalue energy shift at
   2f (and supports an online exponentially-damped Goertzel bank for streaming).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from scipy.signal import butter, medfilt, sosfilt, sosfiltfilt, welch

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


class DampedGoertzelBank:
    """
    Stable, exponentially-windowed sliding Goertzel filter bank with DC blocker.

    Unlike an undamped resonator (pole radius r = 1) which integrates forever
    and diverges, using r = exp(-1 / (fps * window_sec)) < 1 keeps the filter
    BIBO-stable and naturally tracks time-varying respiratory rates in O(K)
    operations per frame.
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
    """Configuration for coarse-to-fine selective-zone respiratory estimation."""
    fps: float = 25.0
    min_rpm: float = 14.0
    max_rpm: float = 100.0
    coarse_width: int = 160
    roi_width: int = 160
    roi_quantile: float = 0.70
    roi_ema_alpha: float = 0.08
    roi_update_interval: int = 15
    harmonic_weight: float = 0.65
    filter_order: int = 3
    gross_motion_z: float = 3.5
    photometric_norm: Union[str, bool] = "auto"
    luma_spike_thresh: float = 1.2


def _photometric_log_norm(img: np.ndarray) -> np.ndarray:
    """Mean-centered log-intensity transform for multiplicative auto-exposure invariance.

    Under multiplicative gain I_t = g_t * I_{t-1}, log(I_t + 1) - mean(log(I_t + 1))
    cancels log(g_t) identically in both temporal differences and spatial gradients.
    Scaled by 255 / log(256) to preserve numerical scale.
    """
    log_img = np.log1p(np.maximum(img, 0.0)) * (255.0 / np.log(256.0))
    return (log_img - float(np.mean(log_img))).astype(np.float32)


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


class SelectiveRespiratoryEstimator:
    """
    Low-cost spatio-temporal gradient-gated respiratory rate estimator.

    Uses coarse-scale gradient difference D = grad(I_t) - grad(I_{t-1}) to
    localize the active breathing ROI, then extracts both:
      - Signed gradient-projected Eulerian velocity (fundamental frequency f)
      - Structure-tensor dominant eigenvalue shift lambda1 (2f harmonic & energy)
    strictly within the localized zone, fusing them via harmonic spectral fusion.
    """

    def __init__(self, config: Optional[SelectiveRespiratoryConfig] = None):
        self.cfg = config or SelectiveRespiratoryConfig()
        self.reset()

    def reset(self) -> None:
        self._prev_coarse: Optional[np.ndarray] = None
        self._prev_coarse_grad: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._energy_map: Optional[np.ndarray] = None
        self._roi_norm: Tuple[float, float, float, float] = (0.20, 0.20, 0.80, 0.80)
        self._prev_roi_gray: Optional[np.ndarray] = None
        self._prev_roi_grad: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._frame_idx: int = 0
        self._prev_global_luma: Optional[float] = None
        self._luma_jumps: List[float] = []
        self._active_photometric_norm: bool = self.cfg.photometric_norm is True

        # Recorded 1D traces
        self.evm_vx_trace: List[float] = []
        self.evm_vy_trace: List[float] = []
        self.lambda1_trace: List[float] = []
        self.signed_lambda1_trace: List[float] = []
        self.motion_energy_trace: List[float] = []
        self.roi_history: List[Tuple[float, float, float, float]] = []

    def _update_coarse_roi(self, coarse: np.ndarray) -> None:
        gx, gy = _fast_scharr(coarse)
        if self._prev_coarse_grad is not None:
            dx = gx - self._prev_coarse_grad[0]
            dy = gy - self._prev_coarse_grad[1]
            # Spatio-temporal gradient energy D_x^2 + D_y^2
            inst_energy = dx * dx + dy * dy
            # Suppress single-frame gross camera shake spikes in the ROI accumulator
            med = float(np.median(inst_energy)) + 1e-6
            clipped = np.minimum(inst_energy, 25.0 * med)
            smoothed = _fast_gaussian(clipped, ksize=9, sigma=2.5)
            if self._energy_map is None or self._energy_map.shape != smoothed.shape:
                self._energy_map = smoothed
            else:
                a = self.cfg.roi_ema_alpha
                self._energy_map = (1.0 - a) * self._energy_map + a * smoothed

            if self._frame_idx >= 10 and (self._frame_idx % self.cfg.roi_update_interval == 0):
                self._extract_roi_box()

        self._prev_coarse = coarse
        self._prev_coarse_grad = (gx, gy)

    def _extract_roi_box(self) -> None:
        if self._energy_map is None:
            return
        ch, cw = self._energy_map.shape
        # Ignore outer 8% border (reduces camera-edge / hand-entry artifacts)
        margin_y = max(1, int(0.08 * ch))
        margin_x = max(1, int(0.08 * cw))
        inner = self._energy_map[margin_y:ch - margin_y, margin_x:cw - margin_x]
        if inner.size == 0 or float(np.max(inner)) <= 1e-8:
            return

        thresh = float(np.quantile(inner, self.cfg.roi_quantile))
        ys, xs = np.where(inner >= thresh)
        if ys.size < 16:
            return

        # Robust interquartile-expanded bounding box around peak motion energy
        y1 = max(0, int(np.percentile(ys, 10)) + margin_y)
        y2 = min(ch, int(np.percentile(ys, 90)) + margin_y)
        x1 = max(0, int(np.percentile(xs, 10)) + margin_x)
        x2 = min(cw, int(np.percentile(xs, 90)) + margin_x)

        # Enforce minimum ROI size (at least 25% of frame dimension)
        if (y2 - y1) < 0.25 * ch or (x2 - x1) < 0.25 * cw:
            cy, cx = 0.5 * (y1 + y2), 0.5 * (x1 + x2)
            half_h = max(0.5 * (y2 - y1), 0.18 * ch)
            half_w = max(0.5 * (x2 - x1), 0.18 * cw)
            y1, y2 = int(max(0, cy - half_h)), int(min(ch, cy + half_h))
            x1, x2 = int(max(0, cx - half_w)), int(min(cw, cx + half_w))

        new_box = (x1 / cw, y1 / ch, x2 / cw, y2 / ch)
        # Smooth ROI transitions so ROI jitter does not inject false frequencies
        if self._frame_idx == 10:
            self._roi_norm = new_box
        else:
            b = 0.15
            self._roi_norm = tuple(
                (1.0 - b) * old + b * new for old, new in zip(self._roi_norm, new_box)
            )  # type: ignore[assignment]

    def process_frame(self, frame: np.ndarray) -> Dict[str, float]:
        """Process a single BGR or grayscale frame in O(ROI) time."""
        if frame.ndim == 3:
            if _HAS_CV2:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = np.mean(frame, axis=2)
        else:
            gray = frame

        H, W = gray.shape[:2]
        coarse = _resize_gray(gray, self.cfg.coarse_width)

        # Adaptive photometric normalization gate ('auto' activates log-intensity
        # only when global auto-exposure / illumination jumps are detected)
        if self.cfg.photometric_norm == "auto":
            cur_luma = float(np.mean(coarse))
            if self._prev_global_luma is not None:
                jump = abs(cur_luma - self._prev_global_luma)
                self._luma_jumps.append(jump)
                if not self._active_photometric_norm:
                    p99 = float(np.percentile(self._luma_jumps[-50:], 99)) if len(self._luma_jumps) >= 15 else 0.0
                    if jump > self.cfg.luma_spike_thresh or p99 > 0.55:
                        self._active_photometric_norm = True
                        # Reset previous frame buffers cleanly on domain switch
                        self._prev_coarse = None
                        self._prev_coarse_grad = None
                        self._prev_roi_gray = None
                        self._prev_roi_grad = None
            self._prev_global_luma = cur_luma
        else:
            self._active_photometric_norm = bool(self.cfg.photometric_norm)

        if self._active_photometric_norm:
            coarse = _photometric_log_norm(coarse)
        self._update_coarse_roi(coarse)

        # Crop selective zone from full-res frame and resize to fixed ROI processing width
        x1n, y1n, x2n, y2n = self._roi_norm
        x1, y1 = int(x1n * W), int(y1n * H)
        x2, y2 = max(x1 + 16, int(x2n * W)), max(y1 + 16, int(y2n * H))
        x2, y2 = min(W, x2), min(H, y2)

        roi_crop = gray[y1:y2, x1:x2]
        roi = _resize_gray(roi_crop, self.cfg.roi_width)
        if self._active_photometric_norm:
            roi = _photometric_log_norm(roi)
        # Ensure consistent shape if ROI aspect ratio drifted slightly
        if self._prev_roi_gray is not None and self._prev_roi_gray.shape != roi.shape:
            if _HAS_CV2:
                roi = cv2.resize(
                    roi,
                    (self._prev_roi_gray.shape[1], self._prev_roi_gray.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                self._prev_roi_gray = None
                self._prev_roi_grad = None

        gx, gy = _fast_scharr(roi)

        vx, vy, lam1_mean, signed_lam1, energy = 0.0, 0.0, 0.0, 0.0, 0.0
        if self._prev_roi_gray is not None and self._prev_roi_grad is not None:
            it = roi - self._prev_roi_gray
            dx = gx - self._prev_roi_grad[0]
            dy = gy - self._prev_roi_grad[1]

            # Spatio-temporal structure tensor T(D) inside the selective ROI
            txx = _fast_gaussian(dx * dx, ksize=5, sigma=1.0)
            tyy = _fast_gaussian(dy * dy, ksize=5, sigma=1.0)
            txy = _fast_gaussian(dx * dy, ksize=5, sigma=1.0)

            trace = txx + tyy
            delta = np.hypot(txx - tyy, 2.0 * txy)
            lambda1 = 0.5 * (trace + delta)
            coh = np.clip(delta / (trace + 1e-6), 0.0, 1.0)

            # Weight strictly by spatio-temporal coherence * sqrt(lambda1)
            weight = coh * np.sqrt(np.maximum(lambda1, 0.0))
            w_sum = float(np.sum(weight)) + 1e-6

            # Signed gradient-projected Eulerian displacement velocity (avoids edge cancellation!)
            grad_sq = gx * gx + gy * gy + 1.0
            vx = float(-np.sum(weight * it * gx / grad_sq) / w_sum)
            vy = float(-np.sum(weight * it * gy / grad_sq) / w_sum)

            # Eigenvalue shift features:
            # 1) Unsigned lambda1 (oscillates at 2f: inhalation peak + exhalation peak)
            lam1_mean = float(np.mean(coh * lambda1))
            # 2) Signed eigenvalue shift (weighted by sign of vertical motion)
            sign_field = np.sign(-it * gy)
            signed_lam1 = float(np.mean(coh * lambda1 * sign_field))
            energy = float(np.mean(np.abs(it)))

        self._prev_roi_gray = roi
        self._prev_roi_grad = (gx, gy)
        self._frame_idx += 1

        self.evm_vx_trace.append(vx)
        self.evm_vy_trace.append(vy)
        self.lambda1_trace.append(lam1_mean)
        self.signed_lambda1_trace.append(signed_lam1)
        self.motion_energy_trace.append(energy)
        self.roi_history.append(self._roi_norm)

        return {
            "vx": vx,
            "vy": vy,
            "lambda1": lam1_mean,
            "signed_lambda1": signed_lam1,
            "energy": energy,
        }

    def _bandpass_and_clean(
        self, sig: np.ndarray, f_low: float, f_high: float
    ) -> np.ndarray:
        x = np.asarray(sig, dtype=np.float64)
        if x.size < 16:
            return x
        # Remove startup zero frame
        x = x - np.median(x)
        # Robust winsorization of gross motion spikes (camera shake / coughs)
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

    def _welch_psd(self, sig: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(sig)
        nperseg = min(n, max(64, int(self.cfg.fps * 20)))
        nfft = max(2048, nperseg * 4)
        freqs, psd = welch(
            sig,
            fs=self.cfg.fps,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            nfft=nfft,
        )
        return freqs, psd

    def _fused_spectrum(
        self,
        v_sig: np.ndarray,
        lam1_despiked: np.ndarray,
        f_low: float,
        f_high: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute normalized band spectra for Signed EVM (f), lambda1 (f), lambda1 (2f),
        2f-only fusion, and asymmetric f+2f fusion."""
        lam1_f_bp = self._bandpass_and_clean(lam1_despiked, f_low, f_high)
        lam1_2f_bp = self._bandpass_and_clean(
            lam1_despiked,
            2.0 * f_low,
            min(2.0 * f_high, 0.48 * self.cfg.fps),
        )

        freqs, psd_evm = self._welch_psd(v_sig)
        _, psd_lam_f = self._welch_psd(lam1_f_bp)
        _, psd_lam_2f = self._welch_psd(lam1_2f_bp)

        band = (freqs >= f_low) & (freqs <= f_high)
        f_band = freqs[band]

        p_evm = psd_evm[band]
        p_evm_n = p_evm / (np.max(p_evm) + 1e-12)

        p_lam_f = psd_lam_f[band]
        p_lam_f_n = p_lam_f / (np.max(p_lam_f) + 1e-12)

        p_lam_2f_at_2f = np.interp(2.0 * f_band, freqs, psd_lam_2f, left=0.0, right=0.0)
        p_lam_2f_n = p_lam_2f_at_2f / (np.max(p_lam_2f_at_2f) + 1e-12)

        beta = self.cfg.harmonic_weight
        p_fused_2f = p_evm_n * (1.0 + beta * p_lam_2f_n)
        # Asymmetric breathing hypothesis: real inspiration/expiration asymmetry
        # produces eigenvalue energy at BOTH fundamental f and 2nd harmonic 2f.
        p_lam_asym = 0.65 * p_lam_f_n + 0.35 * p_lam_2f_n
        p_fused_f2f = p_evm_n * (1.0 + beta * p_lam_asym)

        return f_band, p_evm_n, p_lam_f_n, p_lam_2f_n, p_fused_2f, p_fused_f2f

    def estimate_rr(self) -> Dict[str, float]:
        """
        Estimate respiratory rate (RPM) by fusing:
          1) Signed Eulerian motion (principal axis of [vx, vy]) at fundamental f
          2) Despiked structure-tensor eigenvalue shift lambda1 at BOTH f and 2f
             (accounting for asymmetric inspiration/expiration breathing cycles)
          3) Sliding-window SNR-weighted median aggregation for cough/artifact resilience
        """
        if len(self.evm_vy_trace) < 32:
            return {
                "rr_fused_rpm": 0.0,
                "rr_fused_2f_rpm": 0.0,
                "rr_windowed_rpm": 0.0,
                "rr_evm_rpm": 0.0,
                "rr_lambda1_f_rpm": 0.0,
                "rr_lambda1_half_rpm": 0.0,
                "rr_online_goertzel_rpm": 0.0,
                "snr": 0.0,
            }

        f_low = self.cfg.min_rpm / 60.0
        f_high = self.cfg.max_rpm / 60.0

        # 1. Principal-axis signed Eulerian displacement velocity (rotation-invariant)
        vx_bp = self._bandpass_and_clean(np.array(self.evm_vx_trace[1:]), f_low, f_high)
        vy_bp = self._bandpass_and_clean(np.array(self.evm_vy_trace[1:]), f_low, f_high)

        v_mat = np.vstack([vx_bp, vy_bp])
        cov = np.cov(v_mat)
        _, evecs = np.linalg.eigh(cov)
        pc1 = evecs[:, -1]
        v_primary = pc1[0] * vx_bp + pc1[1] * vy_bp

        # 2. Despiked unsigned lambda1 (3-tap median removes 1-frame H.264 I-frame spikes)
        lam1_despiked = medfilt(np.array(self.lambda1_trace[1:], dtype=np.float64), kernel_size=3)

        f_band, p_evm_n, p_lam_f_n, p_lam_2f_n, p_fused_2f, p_fused_f2f = self._fused_spectrum(
            v_primary, lam1_despiked, f_low, f_high
        )
        if f_band.size == 0:
            return {
                "rr_fused_rpm": 0.0,
                "rr_fused_2f_rpm": 0.0,
                "rr_windowed_rpm": 0.0,
                "rr_evm_rpm": 0.0,
                "rr_lambda1_f_rpm": 0.0,
                "rr_lambda1_half_rpm": 0.0,
                "rr_online_goertzel_rpm": 0.0,
                "snr": 0.0,
            }

        idx_f2f = int(np.argmax(p_fused_f2f))
        idx_2f = int(np.argmax(p_fused_2f))
        idx_evm = int(np.argmax(p_evm_n))
        idx_lam_f = int(np.argmax(p_lam_f_n))
        idx_lam_2f = int(np.argmax(p_lam_2f_n))

        rr_fused = float(f_band[idx_f2f] * 60.0)
        rr_fused_2f = float(f_band[idx_2f] * 60.0)
        rr_evm = float(f_band[idx_evm] * 60.0)
        rr_lam_f = float(f_band[idx_lam_f] * 60.0)
        rr_lam_half = float(f_band[idx_lam_2f] * 60.0)

        snr = float(p_fused_f2f[idx_f2f] / (np.median(p_fused_f2f) + 1e-12))

        # 3. Sliding-window SNR-weighted median across overlapping 16s windows
        win_len = int(round(self.cfg.fps * 16.0))
        step = max(1, win_len // 2)
        if len(v_primary) >= win_len + step:
            win_rrs = []
            win_snrs = []
            for start in range(0, len(v_primary) - win_len + 1, step):
                end = start + win_len
                fb_w, _, _, _, _, pf_w = self._fused_spectrum(
                    v_primary[start:end], lam1_despiked[start:end], f_low, f_high
                )
                if fb_w.size == 0:
                    continue
                iw = int(np.argmax(pf_w))
                win_rrs.append(float(fb_w[iw] * 60.0))
                win_snrs.append(float(pf_w[iw] / (np.median(pf_w) + 1e-12)))
            if win_rrs:
                # Weighted median by spectral SNR so high-confidence clean breathing windows dominate
                order = np.argsort(win_rrs)
                s_rr = np.array(win_rrs)[order]
                s_w = np.array(win_snrs)[order]
                cum_w = np.cumsum(s_w)
                rr_windowed = float(s_rr[np.searchsorted(cum_w, 0.5 * cum_w[-1])])
            else:
                rr_windowed = rr_fused
        else:
            rr_windowed = rr_fused

        # 4. Online streaming DampedGoertzelBank
        bank = DampedGoertzelBank(
            fps=self.cfg.fps,
            min_rpm=self.cfg.min_rpm,
            max_rpm=self.cfg.max_rpm,
            num_bins=87,
            window_sec=15.0,
        )
        rr_goertzel = 0.0
        for sample in v_primary:
            rr_goertzel, _ = bank.update(float(sample))

        return {
            "rr_fused_rpm": rr_fused,
            "rr_fused_2f_rpm": rr_fused_2f,
            "rr_windowed_rpm": rr_windowed,
            "rr_evm_rpm": rr_evm,
            "rr_lambda1_f_rpm": rr_lam_f,
            "rr_lambda1_half_rpm": rr_lam_half,
            "rr_online_goertzel_rpm": rr_goertzel,
            "snr": snr,
        }
