"""
Generate a compact multi-mode showcase video demonstrating how sttensor works
across three distinct pediatric respiratory regimes from the Mendeley dataset:
  1. Slow/Normal breathing : ID-2003 (GT = 21.5 RPM)
  2. Moderate breathing    : ID-1309 (GT = 39.0 RPM)
  3. Fast tachypnea        : ID-2080 (GT = 63.5 RPM)

Output:
  videos/showcase_multimode_respiratory.mp4 (~18 seconds, 1280x720 @ 25 fps)
"""

import glob
import os
import cv2
import numpy as np
from scipy.signal import medfilt

from sttensor.eulerian import EulerianConfig, EulerianEngine
from sttensor.respiratory import (
    DampedGoertzelBank,
    SelectiveRespiratoryConfig,
    SelectiveRespiratoryEstimator,
    _fast_gaussian,
    _fast_scharr,
)


def render_clip(
    writer: cv2.VideoWriter,
    video_path: str,
    child_id: str,
    gt_rpm: float,
    regime_label: str,
    warmup_sec: float = 12.0,
    show_sec: float = 6.0,
) -> None:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(round(fps * (warmup_sec + show_sec)))
    warmup_frames = int(round(fps * warmup_sec))

    est = SelectiveRespiratoryEstimator(SelectiveRespiratoryConfig(fps=fps, min_rpm=14.0, max_rpm=100.0))
    evm_engine = EulerianEngine(width=320, height=240)
    evm_cfg = EulerianConfig(
        alpha=30.0,
        tau=8.0,
        use_butterworth=True,
        fps=fps,
        f_low=0.25,
        f_high=1.65,
        use_scharr=True,
        use_st_gating=True,
        signed_projection=True,
    )

    raw_buf, box_buf, gate_buf, mag_buf = [], [], [], []
    prev_grad = None

    for _ in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        est.process_frame(frame)
        H, W = frame.shape[:2]
        x1n, y1n, x2n, y2n = est._roi_norm
        x1, y1 = int(x1n * W), int(y1n * H)
        x2, y2 = min(W, max(x1 + 32, int(x2n * W))), min(H, max(y1 + 32, int(y2n * H)))

        roi_bgr = cv2.resize(frame[y1:y2, x1:x2], (320, 240), interpolation=cv2.INTER_AREA)
        mag_roi, _, _, _, _, _ = evm_engine.process(roi_bgr, evm_cfg)

        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx, gy = _fast_scharr(roi_gray)
        if prev_grad is not None:
            dx, dy = gx - prev_grad[0], gy - prev_grad[1]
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

        mag_full = frame.copy()
        mag_full[y1:y2, x1:x2] = cv2.resize(mag_roi, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)

        raw_buf.append(frame)
        box_buf.append((x1, y1, x2, y2))
        gate_buf.append(gmap)
        mag_buf.append(mag_full)
    cap.release()

    res = est.estimate_rr()
    f_lo, f_hi = 14.0 / 60.0, 100.0 / 60.0
    vx_bp = est._bandpass_and_clean(np.array(est.evm_vx_trace[1:]), f_lo, f_hi)
    vy_bp = est._bandpass_and_clean(np.array(est.evm_vy_trace[1:]), f_lo, f_hi)
    _, evecs = np.linalg.eigh(np.cov(np.vstack([vx_bp, vy_bp])))
    v_pc1 = evecs[0, -1] * vx_bp + evecs[1, -1] * vy_bp
    lam1_bp = est._bandpass_and_clean(medfilt(np.array(est.lambda1_trace[1:], dtype=np.float64), 3), f_lo, f_hi)

    v_norm = v_pc1 / (np.percentile(np.abs(v_pc1), 98) + 1e-9)
    l_norm = lam1_bp / (np.percentile(np.abs(lam1_bp), 98) + 1e-9)

    bank = DampedGoertzelBank(fps=fps, min_rpm=14.0, max_rpm=100.0, num_bins=87, window_sec=10.0)
    goertzel_trace = []
    for s in v_pc1:
        r_est, _ = bank.update(float(s))
        goertzel_trace.append(r_est)

    pw, ph = 640, 360
    g_scale = float(np.percentile(np.stack(gate_buf[10:]), 99.0)) + 1e-6

    for i in range(warmup_frames, len(raw_buf)):
        x1, y1, x2, y2 = box_buf[i]
        p1 = raw_buf[i].copy()
        cv2.rectangle(p1, (x1, y1), (x2, y2), (0, 230, 80), 4)
        p1 = cv2.resize(p1, (pw, ph))
        cv2.rectangle(p1, (0, 0), (pw, 38), (15, 15, 15), -1)
        cv2.putText(p1, f"{regime_label} | {child_id} (GT: {gt_rpm:.1f} RPM)", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 255, 130), 2)

        gm = (np.clip(gate_buf[i] / g_scale, 0.0, 1.0) * 255.0).astype(np.uint8)
        p2 = cv2.resize(cv2.applyColorMap(gm, cv2.COLORMAP_INFERNO), (pw, ph))
        cv2.rectangle(p2, (0, 0), (pw, 38), (15, 15, 15), -1)
        cv2.putText(p2, "Mode 1: Spatio-Temporal Gating (coh * sqrt(lam1))", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 220, 140), 2)

        p3 = mag_buf[i].copy()
        cv2.rectangle(p3, (x1, y1), (x2, y2), (255, 190, 0), 3)
        p3 = cv2.resize(p3, (pw, ph))
        cv2.rectangle(p3, (0, 0), (pw, 38), (15, 15, 15), -1)
        cv2.putText(p3, "Mode 2: Selective-Zone Eulerian Mag (ROI only)", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 220, 80), 2)

        p4 = np.full((ph, pw, 3), 18, dtype=np.uint8)
        cv2.putText(p4, "Mode 3: Signed EVM (cyan) + lam1 f+2f (orange) + Goertzel", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1)
        g_now = goertzel_trace[min(i - 1, len(goertzel_trace) - 1)]
        cv2.putText(
            p4,
            f"GT={gt_rpm:.1f} | Fused(f+2f)={res['rr_fused_rpm']:.1f} | Online Goertzel={g_now:.1f} RPM",
            (10, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (120, 255, 160),
            1,
        )
        win = min(i - 1, int(8 * fps))
        s0 = max(0, i - 1 - win)
        xs = np.linspace(20, pw - 20, max(win, 2)).astype(np.int32)
        if win >= 2:
            yv = (ph * 0.48 - np.clip(v_norm[s0:i - 1], -1.5, 1.5) * 65).astype(np.int32)
            yl = (ph * 0.78 - np.clip(l_norm[s0:i - 1], -1.5, 1.5) * 45).astype(np.int32)
            cv2.polylines(p4, [np.stack([xs[:len(yv)], yv], axis=1).reshape(-1, 1, 2)], False, (255, 220, 40), 2, cv2.LINE_AA)
            cv2.polylines(p4, [np.stack([xs[:len(yl)], yl], axis=1).reshape(-1, 1, 2)], False, (60, 160, 255), 2, cv2.LINE_AA)

        writer.write(np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])]))


def main() -> None:
    data_root = os.path.join("data", "mendeley_72dd3rkttf")
    os.makedirs("videos", exist_ok=True)
    out_path = os.path.join("videos", "showcase_multimode_respiratory.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (1280, 720))

    clips = [
        ("ID-2003", 21.5, "1/3 Slow/Normal"),
        ("ID-1309", 39.0, "2/3 Moderate"),
        ("ID-2080", 63.5, "3/3 Fast Tachypnea"),
    ]
    for cid, gt, label in clips:
        matches = glob.glob(os.path.join(data_root, "**", cid, "*.mp4"), recursive=True)
        if not matches:
            print(f"Skipping {cid}: not found")
            continue
        print(f"Rendering {label}: {cid} (GT={gt} RPM)...", flush=True)
        render_clip(writer, matches[0], cid, gt, label, warmup_sec=12.0, show_sec=6.0)

    writer.release()
    print(f"Saved multi-mode showcase video to {out_path}")


if __name__ == "__main__":
    main()
