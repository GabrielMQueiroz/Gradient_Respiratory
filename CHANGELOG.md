# Changelog

All notable changes to **`sttensor` (`Gradient_Respiratory`)** are documented in this file, explaining **what** changed, **how** it was implemented, and **why** each change was motivated by mathematical analysis or clinical empirical validation.

---

## [0.2.0] — 2026-12-12 (`feat/selective-respiratory-filter`)

### Executive Summary of Clinical Impact ($N = 332$ Mendeley Pediatric Dataset)
Across all 332 handheld pediatric hospital videos (`DOI: 10.17632/72dd3rkttf.2`, 16.0–96.5 RPM, 720p @ 25 fps, 3 clinical sites in Bangladesh):
- **MAE reduced $3.5\times$**: `14.41` RPM (Legacy Dual-IIR Eulerian) $\to$ **`4.13` RPM** (100% coverage) and **`2.86` RPM** at 80% SQI coverage.
- **RMSE reduced nearly $3\times$**: `21.21` $\to$ **`7.61` RPM** (100% coverage) and **`5.05` RPM** (80% SQI coverage).
- **Pearson $r$ increased $5.5\times$**: `0.16` $\to$ **`0.88`** (100% coverage) and **`0.94`** (80% SQI coverage).
- **Lin's Concordance Correlation Coefficient (CCC) increased $8.7\times$**: `0.100` $\to$ **`0.869`**.
- **WHO IMCI Fast-Breathing Screening**: Sensitivity jumped from `25.0%` $\to$ **`91.7%`**, Specificity **`89.5%`**, F1 **`0.824`**, Cohen's $\kappa$ **`0.755`**.
- **Speed**: **~5.0 ms/frame (~200 FPS single-process CPU on 720p)** with zero GPU and zero neural pose detector.

---

### 1. New Core Module: `sttensor/respiratory.py`

#### 1.1 Linear Mean-Ratio Photometric Normalization
- **What changed**: Added `_trimmed_mean()` and linear gain normalization $I_t'(x,y) = I_t(x,y) \cdot \frac{\mu_0}{\mu_t + \epsilon}$ inside `SelectiveRespiratoryEstimator` (replacing an earlier `log1p` prototype).
- **How**: Computes a 10%-trimmed spatial mean $\mu_t$ per frame (resistant to bright hands/specularities) and scales frame intensity linearly back to the initial reference luminance $\mu_0$ (clamped to `[0.5, 2.0]`).
- **Why**: Luminosity spike analysis (`exp12`) proved that high-error outliers had **$14.2\times$ more auto-exposure jumps** ($p = 0.0003$, $\rho = +0.49$) than clean videos. While `log1p` cancelled multiplicative gain, empirical testing revealed that its nonlinear curvature ($\frac{d}{dI}\log I = 1/I$) distorted spatial gradient ratios and triggered exact **$2\times$ harmonic doubling** on clean clinical clips (`ID-1309`: `38.8 -> 77.6` RPM; `ID-2083`: `25.6 -> 49.8` RPM). Linear mean-ratio normalization cancels multiplicative auto-exposure gain algebraically while remaining strictly linear in $I$ (zero $2f$ distortion).

#### 1.2 Fixed-Grid Soft Spatial Mask & Respiratory-Band Coarse Gating
- **What changed**: Replaced shifting integer ROI bounding-box crops (updated every 15 frames on broadband $\|D\|^2$) with a **single fixed downsampled processing grid** (`240×135`) weighted by a continuous soft spatial mask $W_{\mathrm{ROI}}(x,y) \in [0, 1]$ driven by an FPS-calibrated Dual-IIR respiratory bandpass (`0.23–1.67 Hz`).
- **How**: Maintains per-pixel fast/slow leaky integrators tuned to `[min_rpm, max_rpm]` at the video's true FPS, computes Scharr gradient energy of the bandpassed frame, applies spike-clipped EMA smoothing, zeroes the outer 6% border, and squares the normalized energy map into $W_{\mathrm{ROI}}(x,y)$.
- **Why**: Diagnostic audits showed that discrete ROI re-cropping shifted integer coordinates on **99/99** update intervals (injecting artificial step-translation combs into $\partial_t I$), while broadband $\|D\|^2$ expanded the ROI to **43%–53% of the entire frame** under handheld camera shake. Fixed-grid soft gating eliminates 100% of crop-shift impulses and locks strictly onto cyclic breathing motion without any neural pose detector.

#### 1.3 Global Background Camera-Motion Compensation
- **What changed**: Added zero-cost background translation subtraction (`bg_motion_comp=True`) inside `SelectiveRespiratoryEstimator.process_frame()`.
- **How**: Estimates global camera velocity $(\hat{v}_{x,\mathrm{bg}}, \hat{v}_{y,\mathrm{bg}})$ as the robust spatial median of optical velocity $-I_t'\nabla I' / (\|\nabla I'\|^2 + \epsilon)$ over stationary background pixels ($W_{\mathrm{ROI}} < 0.10$, $\|\nabla I'\|^2 > 4$), subtracts it from the foreground velocity map, and logs `bg_motion = hypot(vx_bg, vy_bg)`.
- **Why**: Handheld clinical cameras sway at 0.3–0.6 Hz (18–36 RPM), injecting global translation directly inside the respiratory frequency band. Subtracting background translation puts the estimator into the bed's reference frame and provides a free camera-shake indicator for SQI.

#### 1.4 Signed Gradient-Projected Velocity + $4 \times 4$ Torso Cell Bank
- **What changed**: Replaced unsigned intensity averaging (`mean(coh * bandpass)`) with coherence-weighted signed optical velocity projection $\mathbf{v}(t) = -\frac{\sum w I_t \nabla I / (\|\nabla I\|^2 + \epsilon)}{\sum w}$ extracted both globally and across a **$4 \times 4$ spatial cell grid** (16 scalar traces).
- **How**: Per 16 s window, computes the respiratory-band spectral SNR of each of the 16 cells, selects the top-4 highest-SNR cells weighted by $\mathrm{SNR}^2$, and blends with the global ROI spectrum.
- **Why**: Averaging raw temporal intensity across light-to-dark and dark-to-light edges causes **opposite-edge cancellation**. Signed gradient projection makes opposite edges add constructively, while top-4 SNR cell pooling automatically mutes cells containing caregiver hands, blankets, or kicking limbs.

#### 1.5 Cross-Spectral Dominant-Eigenvalue PSD (Replacing Time-Domain PCA)
- **What changed**: Replaced time-domain PCA of $(v_x, v_y)$ with the frequency-domain $2 \times 2$ Hermitian cross-spectral dominant eigenvalue:
  $$P_{\mathrm{EVM}}(f) = \frac{S_{xx}(f) + S_{yy}(f)}{2} + \sqrt{\left(\frac{S_{xx}(f) - S_{yy}(f)}{2}\right)^2 + |S_{xy}(f)|^2}$$
- **How**: Computed via `scipy.signal.welch` and `scipy.signal.csd` with Hann windowing and mild $f^{0.25}$ pre-emphasis.
- **Why**: Time-domain PCA picks a single global axis across all frequencies; strong horizontal camera sway at 20 RPM could lock PCA horizontally and discard weaker vertical breathing at 55 RPM. The cross-spectral dominant eigenvalue is 100% rotation-invariant and selects the optimal motion axis *independently at every frequency $f$*.

#### 1.6 Harmonic-Ratio-Gated Asymmetric ($f + 2f$) Eigenvalue Fusion & 16 s Windowed SNR-Median
- **What changed**:
  1. Added 3-tap temporal median despiking (`medfilt(..., 3)`) on $\lambda_1(t)$.
  2. Replaced pure $2f \to f$ eigenvalue mapping with asymmetric $f + 2f$ fusion ($w_f = 0.70, w_{2f} = 0.30, \beta = 0.50$) gated by $G_{2f}(f) = \max(0, 1 - \hat{P}_{\mathrm{EVM}}(2f)/(\hat{P}_{\mathrm{EVM}}(f) + \epsilon))$.
  3. Added overlapping 16 s sliding-window SNR-weighted median aggregation (`rr_windowed_rpm`).
- **Why**:
  - **H.264 GOP discovery**: Compressed 25 fps MP4 videos inject 1-frame quantization jumps every 15 frames ($1.67\text{ Hz} \to 49.8\text{ RPM}$ false peak in raw $\lambda_1$); a 3-tap median completely removes single-frame GOP impulses.
  - **Asymmetric breathing**: Unlike symmetric sinusoids ($\dot{y}^2 \to 2f$), real pediatric breathing has faster active inspiration than passive expiration, concentrating $\lambda_1$ energy at **both $f$ and $2f$** (confirmed by both our $N=48$ ablation and GPU GD parameter landscape, $w_f \approx 0.71, w_{2f} \approx 0.29$).
  - **Harmonic-ratio gate**: Stops fundamental $\lambda_1(f_0)$ on fast breathers from boosting a false $f_0/2$ subharmonic when `EVM` is already stronger at $2f$.
  - **16 s SNR-weighted median**: Neutralized observed coughing in MANOVA ($p = 0.032 \to p = 0.212$, no longer statistically significant) and cut MAE from `4.94 -> 4.13` RPM.

#### 1.7 Truly Causal Dual-Axis `DampedGoertzelBank` & Calibrated Signal Quality Index (SQI)
- **What changed**: Added `DampedGoertzelBank` (DC blocker + BIBO-stable pole radius $r = \exp(-1/(\mathrm{fps}\cdot\tau)) < 1$) running causally on frame-wise SOS-bandpassed $(v_x, v_y)$ with Parseval rotation-invariant energy sum $E_x + E_y$, plus a calibrated `sqi` $\in [0, 1]$ combining spectral SNR, multi-window IQR consistency, and background stillness.
- **Why**: The legacy `GoertzelFilterBank` in `apps/pipeline.py` had poles on the unit circle ($r = 1$, unbounded integration, hardcoded 30 fps and 5–30 RPM). The new causal dual-axis bank tracks arbitrary pediatric/neonatal rates in $O(K)$ time per frame (`2.00` RPM median AE, `72.0%` $\le 5$ RPM), while SQI cleanly separates accurate vs. corrupted clips ($p = 1.8 \times 10^{-15}$).

---

### 2. Core Library Upgrades (`sttensor/`)
- **`sttensor/gradients.py`**: Added rotationally isotropic $3\times 3$ `scharr()` normalized by $1/32$ (exact analytical partial derivatives on linear ramps, lower angular error than Sobel).
- **`sttensor/filters.py`**: Added `scale_spacing="log"` (geometric scale-space bank concentrating resolution near sharp edges) and `trace_sigma` (pilot trace smoothing preventing single-pixel noise spikes from driving $\sigma \to 0$) to `adaptive_gaussian_filter()`; replaced redundant `decompose_tensor()` in `directional_smooth()` with `fast_coherence()`.
- **`sttensor/tensor.py`**: Forwarded `num_scales`, `scale_spacing`, and `trace_sigma` through `structure_tensor()` and `structure_tensor_from_difference()`.
- **`sttensor/eulerian.py`**: Added optional FPS-calibrated SOS Butterworth bandpass (`use_butterworth`, `fps`, `f_low`, `f_high`), Scharr + Gaussian tensor integration (`use_scharr`), spatio-temporal gating (`use_st_gating`), and rotation-invariant signed gradient projection (`signed_projection`) to `EulerianConfig` / `EulerianEngine` (100% backward-compatible).
- **`sttensor/__init__.py`**: Exported `scharr`, `respiratory`, `DampedGoertzelBank`, `SelectiveRespiratoryConfig`, and `SelectiveRespiratoryEstimator`.

---

### 3. Human-in-the-Loop Clinical GUI (`apps/clinical_review_gui.py`)
- **What changed**: Added an interactive Streamlit + Plotly clinical review application with native real-time 4-panel VP8 WebM playback (`st.video`) + original Full-HD MP4 playback, neonate/infant/child cohort filters, neonate high-RR band preset (`25–115` RPM), two-stage narrowband fundamental tracking (`[0.65 f₀, 1.45 f₀]` to visually separate $2f$/diaphragmatic double-cycles), $4\times 4$ cell selector, and a structured clinical review logger (`experiments/results/human_clinical_reviews.csv`).

---

### 4. Reproducible Clinical Experiments, Statistics & Paper (`experiments/`, `paper/`)
- **`experiments/exp08_mendeley_benchmark.py`**: Parallelized 8-worker full $N=332$ Mendeley clinical benchmark + SQI coverage-vs-accuracy evaluation.
- **`experiments/exp09_f_plus_2f_ablation.py`**: Stratified $N=48$ ablation confirming asymmetric $f+2f$ fusion + windowed SNR-median.
- **`experiments/exp10_statistical_analysis.py`**: Repeated-measures ANOVA ($F(6,1986)=103.44, p=1.50\times 10^{-113}, \eta_p^2=0.238$), Friedman ($\chi^2=417.72, p=4.34\times 10^{-87}$), Holm–Bonferroni Wilcoxon, One-Way MANOVA across clinical covariates, Lin's CCC, and WHO IMCI classification.
- **`experiments/exp11_gpu_gradient_descent_opt.py`**: CUDA-accelerated PyTorch optimization on NVIDIA RTX 5060 Ti with full JSONL/CSV logs.
- **`experiments/exp12_luminosity_analysis.py`** & **`exp13_photometric_invariance_test.py`**: Illumination spike diagnostics and photometric normalization A/B experiments.
- **`paper/main.tex`** & **`paper/figures/`**: Reframed manuscript with self-contained sequential figures (`fig01`–`fig07`), removed all unbacked placeholder tables/claims, and synced every statistic to reproducible CSVs.
- **`tests/test_respiratory.py`**: Added unit tests covering `scharr`, log-scale + pilot-smoothed `adaptive_gaussian_filter`, `DampedGoertzelBank` BIBO stability, Butterworth + signed Eulerian, and `SelectiveRespiratoryEstimator` (all **56/56** tests passing).

---

## [0.1.1] — Initial Release
- Initial release of `sttensor` core library (`gradients`, `tensor`, `eigen`, `filters`, `multiscale`, `eulerian`, `optical_flow`, `nn`, `benchmarks`, `utils`), synthetic validation experiments (`exp01`–`exp07`), dashboards (`apps/`), and initial LaTeX draft (`paper/main.tex`).
