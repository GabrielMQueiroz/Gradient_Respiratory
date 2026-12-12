# Statistical Analysis Report (Mendeley Pediatric Dataset, N = 332)

## 1. Omnibus Method Comparison (Repeated-Measures ANOVA & Friedman)
- **Repeated-Measures ANOVA** on absolute error across 6 methods: $F(6, 1986) = 103.44$, $p = 1.500e-113$, Greenhouse-Geisser $\varepsilon = 0.634$ ($p_{GG} = 4.560e-73$), $\eta_p^2 = 0.238$.
- **Friedman non-parametric test**: $\chi^2(5) = 417.72$, $p = 4.336e-87$.

## 2. Post-Hoc Pairwise Wilcoxon Signed-Rank (Holm-Bonferroni Corrected)
| Comparison | Mean Diff (RPM) | Cohen's $d_z$ | $p_{\mathrm{Holm}}$ |
| :--- | :---: | :---: | :---: |
| Raw Diff vs Selective Windowed SNR-Median | +9.08 | +0.62 | 5.566e-24 |
| Legacy EVM vs Selective Windowed SNR-Median | +10.28 | +0.71 | 1.404e-26 |
| Lambda1(2f) vs Selective Windowed SNR-Median | +10.91 | +0.91 | 1.039e-40 |
| Causal Dual-Axis Goertzel vs Selective Windowed SNR-Median | +2.24 | +0.26 | 1.771e-01 |
| Selective Cross-Spectral EVM vs Selective Windowed SNR-Median | +0.57 | +0.11 | 9.837e-02 |
| Selective Fused (f+2f) vs Selective Windowed SNR-Median | +0.81 | +0.13 | 2.496e-01 |

## 3. One-Way MANOVA on Clinical Covariates (DV = [Err_EVM, Err_Fused, Err_Goertzel, SNR])
| Clinical Factor | Pillai's Trace | $F_{\mathrm{Pillai}}$ | $p_{\mathrm{Pillai}}$ | Wilks' $\Lambda$ | $p_{\mathrm{Wilks}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `facility_code` | 0.1111 | 4.81 | 0.0000 | 0.8910 | 0.0000 |
| `age_group` | 0.0966 | 4.15 | 0.0001 | 0.9043 | 0.0001 |
| `cough_observed` | 0.0176 | 1.47 | 0.2123 | 0.9824 | 0.2123 |
| `diff_breath_observed` | 0.0318 | 2.68 | 0.0315 | 0.9682 | 0.0315 |
| `sex` | 0.0022 | 0.18 | 0.9475 | 0.9978 | 0.9475 |

## 4. Lin's Concordance (CCC) & WHO Fast-Breathing Classification
| Method | Lin's CCC | WHO Sensitivity | WHO Specificity | WHO F1 | Cohen's $\kappa$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Raw Diff | 0.167 | 31.0% | 87.5% | 0.369 | 0.206 |
| Legacy EVM | 0.100 | 25.0% | 98.0% | 0.382 | 0.298 |
| Lambda1(2f) | 0.207 | 14.3% | 94.4% | 0.218 | 0.112 |
| Causal Dual-Axis Goertzel | 0.656 | 76.2% | 90.7% | 0.749 | 0.661 |
| Selective Cross-Spectral EVM | 0.808 | 90.5% | 87.9% | 0.800 | 0.721 |
| Selective Fused (f+2f) | 0.766 | 84.5% | 89.5% | 0.785 | 0.704 |
| Selective Windowed SNR-Median | 0.869 | 91.7% | 89.5% | 0.824 | 0.755 |
