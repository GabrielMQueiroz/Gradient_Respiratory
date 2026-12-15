# Experiment 15: Full Mendeley Evaluation of Plateau Depth-ROI & SQI Fallback (N = 332)

- **Depth model:** `depth-anything/Depth-Anything-V2-Small-hf` (`392×392`, FP16, stride `1/12`)
- **Mean compute:** Depth Anything V2 = `0.50 ms/frame` (amortized) | Dual-IIR EVM = `3.99 ms/frame`

## 1. Overall Comparison (N = 332) with Paired 95% Bootstrap CIs vs. Baseline

| stratum | n | mae_ref | mae_new | delta_mae | ci95_lo | ci95_hi | medae_ref | medae_new | rmse_ref | rmse_new | w5_ref_pct | w5_new_pct | r_ref | r_new | rescued_gt2_n | worsened_gt2_n | wilcoxon_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Always-On Depth-ROI (Pure EVM vs Base EVM) | 332 | 4.70 | 4.80 | 0.10 | -0.46 | 0.60 | 2.01 | 2.03 | 9.14 | 8.66 | 72.59 | 71.69 | 0.81 | 0.84 | 12 | 15 | 0.994 |
| Always-On Depth-ROI (Windowed vs Base Win) | 332 | 4.13 | 4.00 | -0.13 | -0.56 | 0.33 | 2.06 | 1.91 | 7.61 | 7.48 | 76.51 | 75.90 | 0.88 | 0.88 | 31 | 19 | 0.073 |
| SQI Fallback τ=0.35 (Windowed vs Base Win) | 332 | 4.13 | 4.09 | -0.04 | -0.38 | 0.32 | 2.06 | 2.06 | 7.61 | 7.56 | 76.51 | 76.81 | 0.88 | 0.88 | 13 | 5 | 0.118 |
| SQI Fallback τ=0.45 (Windowed vs Base Win) | 332 | 4.13 | 4.05 | -0.09 | -0.44 | 0.28 | 2.06 | 2.06 | 7.61 | 7.48 | 76.51 | 76.51 | 0.88 | 0.88 | 18 | 10 | 0.088 |
| SQI Fallback τ=0.55 (Windowed vs Base Win) | 332 | 4.13 | 4.11 | -0.03 | -0.40 | 0.35 | 2.06 | 2.16 | 7.61 | 7.55 | 76.51 | 75.30 | 0.88 | 0.88 | 20 | 17 | 0.542 |
| SQI Fallback τ=0.45 (Hybrid DepEVM on low SQI) | 332 | 4.13 | 4.75 | 0.62 | -0.09 | 1.33 | 2.06 | 2.06 | 7.61 | 8.57 | 76.51 | 73.19 | 0.88 | 0.84 | 14 | 37 | 0.006 |

## 2. Scene Difficulty & Merged Age Strata (Always-On Depth-ROI Windowed vs. Baseline Windowed)

| stratum | n | mae_ref | mae_new | delta_mae | ci95_lo | ci95_hi | medae_ref | medae_new | rmse_ref | rmse_new | w5_ref_pct | w5_new_pct | r_ref | r_new | rescued_gt2_n | worsened_gt2_n | wilcoxon_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Low SQI (<0.45) — Difficult | 87 | 7.97 | 7.63 | -0.33 | -1.71 | 1.18 | 5.52 | 5.26 | 12.21 | 11.91 | 47.13 | 47.13 | 0.75 | 0.76 | 18 | 10 | 0.088 |
| High SQI (>=0.45) — Clean | 245 | 2.77 | 2.71 | -0.06 | -0.40 | 0.29 | 1.52 | 1.45 | 5.05 | 5.06 | 86.94 | 86.12 | 0.94 | 0.94 | 13 | 9 | 0.450 |
| Low SQI (<0.45) — Pure EVM | 87 | 9.89 | 10.32 | 0.44 | -1.62 | 2.19 | 6.23 | 8.03 | 15.66 | 14.42 | 42.53 | 34.48 | 0.54 | 0.63 | 5 | 14 | 0.293 |
| High SQI (>=0.45) — Pure EVM | 245 | 2.86 | 2.84 | -0.02 | -0.23 | 0.27 | 1.42 | 1.42 | 5.10 | 5.27 | 83.27 | 84.90 | 0.94 | 0.94 | 7 | 1 | 0.200 |
| Age 0-11 mo (Neonate+Infant) | 172 | 5.12 | 5.10 | -0.02 | -0.77 | 0.80 | 2.26 | 2.33 | 9.34 | 9.47 | 70.35 | 70.35 | 0.83 | 0.82 | 22 | 15 | 0.177 |
| Age 12-23 mo (Toddler) | 57 | 3.90 | 3.28 | -0.62 | -1.70 | 0.09 | 2.14 | 1.73 | 6.44 | 4.92 | 75.44 | 73.68 | 0.85 | 0.92 | 5 | 2 | 0.301 |
| Age 24-59 mo (Child) | 103 | 2.61 | 2.56 | -0.05 | -0.25 | 0.17 | 1.56 | 1.45 | 4.24 | 4.19 | 87.38 | 86.41 | 0.93 | 0.93 | 4 | 2 | 0.536 |

## 3. SQI Fallback Trigger Rate & Amortized GPU Cost

- **τ = 0.35:** triggers Depth on **12.0%** of videos (40/332), amortized GPU cost = **0.06 ms/frame**
- **τ = 0.45:** triggers Depth on **26.2%** of videos (87/332), amortized GPU cost = **0.13 ms/frame**
- **τ = 0.55:** triggers Depth on **35.8%** of videos (119/332), amortized GPU cost = **0.18 ms/frame**
