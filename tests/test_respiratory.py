"""Unit tests for spatio-temporal respiratory filter improvements."""

import numpy as np
import pytest

from sttensor import (
    scharr,
    adaptive_gaussian_filter,
    structure_tensor_from_difference,
    EulerianConfig,
    EulerianEngine,
    DampedGoertzelBank,
    SelectiveRespiratoryConfig,
    SelectiveRespiratoryEstimator,
)


def test_scharr_constant_and_linear_ramp():
    const = np.full((32, 32), 42.0)
    gx, gy = scharr(const)
    assert np.allclose(gx, 0.0)
    assert np.allclose(gy, 0.0)

    y, x = np.mgrid[0:32, 0:32].astype(np.float64)
    gx, gy = scharr(2.0 * x + 3.0 * y)
    # Normalized Scharr (/32) recovers exact analytical partial derivatives df/dx=2, df/dy=3
    assert np.allclose(gx[2:-2, 2:-2], 2.0, atol=1e-6)
    assert np.allclose(gy[2:-2, 2:-2], 3.0, atol=1e-6)


def test_adaptive_gaussian_log_scale_and_trace_sigma():
    rng = np.random.default_rng(0)
    dx = rng.normal(0.0, 0.1, (48, 48))
    dy = rng.normal(0.0, 0.1, (48, 48))
    # Inject a single-pixel noise spike and a real vertical edge
    dx[10, 10] = 50.0
    dx[:, 24] = 20.0
    T = structure_tensor_from_difference(dx, dy, sigma=None)

    T_log = adaptive_gaussian_filter(
        T, sigma_max=3.0, k=1.0, num_scales=8, scale_spacing="log", trace_sigma=0.8
    )
    assert T_log.shape == T.shape
    assert np.all(np.isfinite(T_log))
    # Single-pixel spike should be more strongly attenuated with pilot trace smoothing
    T_no_pilot = adaptive_gaussian_filter(
        T, sigma_max=3.0, k=1.0, num_scales=8, scale_spacing="log", trace_sigma=0.0
    )
    assert T_log[10, 10, 0, 0] < T_no_pilot[10, 10, 0, 0]


def test_damped_goertzel_stability_and_frequency_tracking():
    fps = 25.0
    bank = DampedGoertzelBank(fps=fps, min_rpm=12.0, max_rpm=90.0, num_bins=79, window_sec=8.0)

    # First 15 seconds at 30 RPM (0.5 Hz)
    t1 = np.arange(int(15 * fps)) / fps
    sig1 = 10.0 + np.sin(2.0 * np.pi * 0.5 * t1)  # includes DC offset
    rpm1 = 0.0
    for s in sig1:
        rpm1, energy1 = bank.update(float(s))
    assert abs(rpm1 - 30.0) <= 1.5
    assert np.all(np.isfinite(energy1))

    # Next 20 seconds shift to 54 RPM (0.9 Hz) — damped bank must adapt!
    t2 = np.arange(int(20 * fps)) / fps
    sig2 = 10.0 + np.sin(2.0 * np.pi * 0.9 * t2)
    rpm2 = 0.0
    for s in sig2:
        rpm2, energy2 = bank.update(float(s))
    assert abs(rpm2 - 54.0) <= 2.0
    assert np.max(energy2) < 1e8  # BIBO stability


def test_eulerian_butterworth_and_signed_projection():
    engine = EulerianEngine(width=64, height=64)
    cfg = EulerianConfig(
        use_butterworth=True,
        fps=25.0,
        f_low=0.25,
        f_high=1.5,
        use_scharr=True,
        use_st_gating=True,
        signed_projection=True,
    )
    y, x = np.mgrid[0:64, 0:64].astype(np.float32)
    scalars = []
    for i in range(40):
        dy = 1.5 * np.sin(2.0 * np.pi * 0.6 * i / 25.0)
        img = (128.0 + 50.0 * np.sin(2.0 * np.pi * (y - dy) / 16.0)).astype(np.uint8)
        mag, relief, coh, scalar, energy, gated = engine.process(img, cfg)
        assert mag.shape == (64, 64, 3)
        assert relief.shape == (64, 64, 3)
        assert coh.shape == (64, 64)
        scalars.append(scalar)
    assert np.std(scalars[5:]) > 0.0


def test_selective_respiratory_estimator_synthetic_pediatric():
    fps = 25.0
    n_frames = 400  # 16 seconds
    gt_rpm = 42.0  # 0.70 Hz (typical pediatric breathing)
    gt_hz = gt_rpm / 60.0

    est = SelectiveRespiratoryEstimator(
        SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0)
    )
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:120, 0:160].astype(np.float32)

    for i in range(n_frames):
        dy = 1.8 * np.sin(2.0 * np.pi * gt_hz * i / fps)
        frame = np.full((120, 160), 100.0, dtype=np.float32)
        # Localized oscillating chest patch in the center
        patch = 128.0 + 55.0 * np.sin(2.0 * np.pi * x[30:90, 40:120] / 20.0) * np.sin(
            2.0 * np.pi * (y[30:90, 40:120] - dy) / 20.0
        )
        frame[30:90, 40:120] = patch
        frame += rng.normal(0.0, 2.0, frame.shape).astype(np.float32)
        est.process_frame(np.clip(frame, 0, 255).astype(np.uint8))

    res = est.estimate_rr()
    assert abs(res["rr_fused_rpm"] - gt_rpm) <= 2.5
    assert abs(res["rr_evm_rpm"] - gt_rpm) <= 2.5
    assert abs(res["rr_windowed_rpm"] - gt_rpm) <= 2.5
    assert abs(res["rr_online_goertzel_rpm"] - gt_rpm) <= 3.5
    assert 0.0 <= res["sqi"] <= 1.0


def test_mean_ratio_photometric_norm_invariance_to_exposure_spikes():
    fps = 25.0
    n_frames = 350
    gt_rpm = 36.0
    gt_hz = gt_rpm / 60.0

    est = SelectiveRespiratoryEstimator(
        SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0, photometric_norm="mean_ratio")
    )
    y, x = np.mgrid[0:120, 0:160].astype(np.float32)

    for i in range(n_frames):
        dy = 1.6 * np.sin(2.0 * np.pi * gt_hz * i / fps)
        frame = np.full((120, 160), 110.0, dtype=np.float32)
        patch = 120.0 + 45.0 * np.sin(2.0 * np.pi * x[30:90, 40:120] / 20.0) * np.sin(
            2.0 * np.pi * (y[30:90, 40:120] - dy) / 20.0
        )
        frame[30:90, 40:120] = patch
        # Inject periodic multiplicative auto-exposure gain jumps (+20%)
        gain = 1.20 if (i % 40) < 5 else 1.0
        frame = np.clip(frame * gain, 0, 255).astype(np.uint8)
        est.process_frame(frame)

    res = est.estimate_rr()
    assert abs(res["rr_fused_rpm"] - gt_rpm) <= 2.5
    assert abs(res["rr_windowed_rpm"] - gt_rpm) <= 2.5


def test_external_roi_gate_rejects_background_distractor():
    fps = 25.0
    n_frames = 350
    gt_rpm = 38.0
    distractor_rpm = 72.0
    gt_hz = gt_rpm / 60.0
    dist_hz = distractor_rpm / 60.0

    est = SelectiveRespiratoryEstimator(
        SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0)
    )
    y, x = np.mgrid[0:120, 0:160].astype(np.float32)
    roi_mask = np.zeros((120, 160), dtype=np.float32)
    roi_mask[30:90, 20:80] = 1.0
    bg_mask = roi_mask < 0.5

    for i in range(n_frames):
        dy_gt = 1.5 * np.sin(2.0 * np.pi * gt_hz * i / fps)
        dy_dist = 3.5 * np.sin(2.0 * np.pi * dist_hz * i / fps)
        frame = np.full((120, 160), 100.0, dtype=np.float32)
        # True chest in left ROI
        frame[30:90, 20:80] = 128.0 + 50.0 * np.sin(2.0 * np.pi * x[30:90, 20:80] / 20.0) * np.sin(
            2.0 * np.pi * (y[30:90, 20:80] - dy_gt) / 20.0
        )
        # Stronger distractor in right half (outside ROI)
        frame[20:100, 95:150] = 128.0 + 70.0 * np.sin(2.0 * np.pi * x[20:100, 95:150] / 18.0) * np.sin(
            2.0 * np.pi * (y[20:100, 95:150] - dy_dist) / 18.0
        )
        est.process_frame(
            np.clip(frame, 0, 255).astype(np.uint8),
            roi_gate=roi_mask,
            bg_mask_override=bg_mask,
        )

    res = est.estimate_rr()
    assert abs(res["rr_evm_rpm"] - gt_rpm) <= 2.5
    assert abs(res["rr_windowed_rpm"] - gt_rpm) <= 2.5


def test_plateau_depth_roi_and_sqi_fallback():
    from sttensor.depth_roi import build_plateau_depth_roi, select_sqi_depth_fallback

    # Synthetic disparity: far background = 1.0, torso = 3.0, close hand = 6.0
    depth = np.full((60, 80), 1.0, dtype=np.float32)
    depth[15:45, 20:60] = 3.0
    depth[10:20, 5:15] = 6.0

    w_depth, bg_mask = build_plateau_depth_roi(depth)
    assert w_depth.shape == depth.shape
    # Torso should keep high weight (>= 0.85) despite closer hand
    assert float(np.mean(w_depth[20:40, 25:55])) >= 0.85
    # Far background must be suppressed to 0 and marked as background
    assert float(np.mean(w_depth[0:5, 0:5])) == 0.0
    assert bool(bg_mask[2, 2]) is True

    # SQI fallback logic
    base_clean = {"rr_evm_rpm": 30.0, "rr_windowed_rpm": 30.0, "sqi": 0.80}
    base_noisy = {"rr_evm_rpm": 20.0, "rr_windowed_rpm": 20.0, "sqi": 0.25}
    depth_alt = {"rr_evm_rpm": 45.0, "rr_windowed_rpm": 45.0, "sqi": 0.60}

    out_clean = select_sqi_depth_fallback(base_clean, depth_alt, sqi_threshold=0.45)
    assert out_clean["used_depth_fallback"] is False
    assert out_clean["rr_windowed_rpm"] == 30.0

    out_noisy = select_sqi_depth_fallback(base_noisy, depth_alt, sqi_threshold=0.45)
    assert out_noisy["used_depth_fallback"] is True
    assert out_noisy["rr_windowed_rpm"] == 45.0
