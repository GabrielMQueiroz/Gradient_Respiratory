# Statistical Analysis Report (Mendeley Pediatric Dataset, N = 332)

## 1. Omnibus Method Comparison (Repeated-Measures ANOVA & Friedman)
- **Repeated-Measures ANOVA** on absolute error across 6 methods: $F(5, 1655) = 52.09$, $p = 2.712e-50$, Greenhouse-Geisser $\varepsilon = 0.778$ ($p_{GG} = 1.014e-39$), $\eta_p^2 = 0.136$.
- **Friedman non-parametric test**: $\chi^2(5) = 206.53$, $p = 1.139e-42$.

## 2. Post-Hoc Pairwise Wilcoxon Signed-Rank (Holm-Bonferroni Corrected)
| Comparison | Mean Diff (RPM) | Cohen's $d_z$ | $p_{\mathrm{Holm}}$ |
| :--- | :---: | :---: | :---: |
| Raw Diff vs Selective Signed EVM | +6.34 | +0.42 | 4.170e-11 |
| Legacy EVM vs Selective Signed EVM | +7.54 | +0.52 | 4.488e-17 |
| Lambda1(2f) vs Selective Signed EVM | +8.19 | +0.67 | 1.142e-27 |
| Online Goertzel vs Selective Signed EVM | +0.79 | +0.07 | 5.104e-02 |
| Selective Fused vs Selective Signed EVM | +0.31 | +0.05 | 1.235e-01 |

## 3. One-Way MANOVA on Clinical Covariates (DV = [Err_EVM, Err_Fused, Err_Goertzel, SNR])
| Clinical Factor | Pillai's Trace | $F_{\mathrm{Pillai}}$ | $p_{\mathrm{Pillai}}$ | Wilks' $\Lambda$ | $p_{\mathrm{Wilks}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `facility_code` | 0.1127 | 4.88 | 0.0000 | 0.8891 | 0.0000 |
| `age_group` | 0.0974 | 4.19 | 0.0001 | 0.9030 | 0.0001 |
| `cough_observed` | 0.0316 | 2.67 | 0.0322 | 0.9684 | 0.0322 |
| `diff_breath_observed` | 0.0281 | 2.36 | 0.0531 | 0.9719 | 0.0531 |
| `sex` | 0.0068 | 0.56 | 0.6891 | 0.9932 | 0.6891 |

## 4. Lin's Concordance (CCC) & WHO Fast-Breathing Classification
| Method | Lin's CCC | WHO Sensitivity | WHO Specificity | WHO F1 | Cohen's $\kappa$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Raw Diff | 0.167 | 31.0% | 87.5% | 0.369 | 0.206 |
| Legacy EVM | 0.100 | 25.0% | 98.0% | 0.382 | 0.298 |
| Lambda1(2f) | 0.210 | 29.8% | 91.1% | 0.382 | 0.245 |
| Online Goertzel | 0.627 | 78.6% | 83.1% | 0.688 | 0.563 |
| Selective Fused | 0.615 | 70.2% | 87.9% | 0.682 | 0.570 |
| Selective Signed EVM | 0.656 | 75.0% | 86.7% | 0.700 | 0.589 |
