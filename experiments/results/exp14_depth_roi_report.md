# Experiment 14: Depth-Analysis ROI & YOLO-Seg Comparison on Directional EVM (N = 48)

- **Depth model:** `depth-anything/Depth-Anything-V2-Small-hf` (full-frame inference, stride 1/5)
- **Segmentation model:** `yolo11n-seg.pt` (`person` class, mean detection coverage: 93.7%)
- **Compute cost:** NN (Depth+YOLO-seg) = 1.53 ms/frame (amortized over stride 5) vs. Directional EVM = 3.14 ms/frame

## 1. Pure Directional EVM (4x4 Cross-Spectral) ROI Ablation

| method | mae_rpm | median_ae_rpm | rmse_rpm | within_3rpm_pct | within_5rpm_pct | pearson_r | lins_ccc | who_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Directional EVM (Dual-IIR) | 6.30 | 2.22 | 13.04 | 54.17 | 68.75 | 0.66 | 0.66 | 0.67 |
| YOLO-Seg Only + Directional EVM | 6.04 | 2.67 | 12.51 | 52.08 | 68.75 | 0.72 | 0.71 | 0.73 |
| YOLO-Seg ∩ Dual-IIR + Directional EVM | 6.73 | 2.67 | 13.61 | 52.08 | 68.75 | 0.62 | 0.62 | 0.67 |
| Depth-ROI Only + Directional EVM | 5.57 | 2.62 | 9.39 | 54.17 | 68.75 | 0.90 | 0.85 | 0.76 |
| Depth-ROI ∩ Dual-IIR + Directional EVM | 4.79 | 2.22 | 8.38 | 56.25 | 70.83 | 0.91 | 0.88 | 0.79 |
| Depth+YOLO-Seg ∩ Dual-IIR + Directional EVM | 5.87 | 2.22 | 11.87 | 56.25 | 68.75 | 0.72 | 0.71 | 0.71 |

### Paired Wilcoxon vs. Baseline Directional EVM

| method | delta_mae_rpm | improved_pct | worsened_pct | cohens_dz | p_raw | p_holm |
| --- | --- | --- | --- | --- | --- | --- |
| YOLO-Seg Only + Directional EVM | -0.264 | 14.583 | 14.583 | -0.096 | 0.689 | 1.000 |
| YOLO-Seg ∩ Dual-IIR + Directional EVM | 0.424 | 10.417 | 16.667 | 0.100 | 0.588 | 1.000 |
| Depth-ROI Only + Directional EVM | -0.733 | 18.750 | 20.833 | -0.072 | 0.600 | 1.000 |
| Depth-ROI ∩ Dual-IIR + Directional EVM | -1.517 | 22.917 | 14.583 | -0.160 | 0.289 | 1.000 |
| Depth+YOLO-Seg ∩ Dual-IIR + Directional EVM | -0.429 | 20.833 | 16.667 | -0.154 | 0.441 | 1.000 |

## 2. Full Windowed Pipeline, Multimodal Fusion & Standalone `breathing_estimation`

| method | mae_rpm | median_ae_rpm | rmse_rpm | within_3rpm_pct | within_5rpm_pct | pearson_r | lins_ccc | who_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Windowed EVM (Dual-IIR) | 5.76 | 2.24 | 12.33 | 56.25 | 72.92 | 0.69 | 0.69 | 0.76 |
| YOLO-Seg Only + Windowed EVM | 5.46 | 2.27 | 11.37 | 56.25 | 72.92 | 0.74 | 0.73 | 0.73 |
| YOLO-Seg ∩ Dual-IIR + Windowed EVM | 4.49 | 2.27 | 8.08 | 56.25 | 75.00 | 0.90 | 0.88 | 0.84 |
| Depth-ROI Only + Windowed EVM | 6.81 | 2.31 | 13.32 | 52.08 | 66.67 | 0.66 | 0.65 | 0.75 |
| Depth-ROI ∩ Dual-IIR + Windowed EVM | 5.67 | 2.10 | 12.28 | 60.42 | 75.00 | 0.70 | 0.70 | 0.77 |
| Depth+YOLO-Seg ∩ Dual-IIR + Windowed EVM | 5.56 | 2.23 | 11.93 | 58.33 | 77.08 | 0.72 | 0.71 | 0.80 |
| Multimodal: Baseline EVM + Depth z_score PSD | 5.71 | 2.42 | 12.48 | 54.17 | 75.00 | 0.68 | 0.68 | 0.76 |
| Multimodal: Depth+Seg EVM + Depth z_score PSD | 5.76 | 2.24 | 12.31 | 56.25 | 75.00 | 0.72 | 0.71 | 0.77 |
| Standalone Depth ROI vs Global (Welch PSD) | 12.31 | 5.84 | 19.59 | 37.50 | 47.92 | 0.29 | 0.23 | 0.40 |
| Standalone Depth FG (no YOLO) (Welch PSD) | 12.53 | 6.21 | 19.52 | 31.25 | 45.83 | 0.27 | 0.26 | 0.54 |
| Standalone Depth ROI vs Global (Adaptive Hyst.) | 22.44 | 18.25 | 27.86 | 6.25 | 10.42 | -0.07 | -0.02 | 0.00 |

### Paired Wilcoxon vs. Baseline Windowed EVM

| method | delta_mae_rpm | improved_pct | worsened_pct | cohens_dz | p_raw | p_holm |
| --- | --- | --- | --- | --- | --- | --- |
| YOLO-Seg Only + Windowed EVM | -0.299 | 22.917 | 18.750 | -0.128 | 0.833 | 1.000 |
| YOLO-Seg ∩ Dual-IIR + Windowed EVM | -1.268 | 20.833 | 12.500 | -0.161 | 0.548 | 1.000 |
| Depth-ROI Only + Windowed EVM | 1.051 | 25.000 | 29.167 | 0.195 | 0.439 | 1.000 |
| Depth-ROI ∩ Dual-IIR + Windowed EVM | -0.095 | 33.333 | 22.917 | -0.060 | 0.705 | 1.000 |
| Depth+YOLO-Seg ∩ Dual-IIR + Windowed EVM | -0.200 | 39.583 | 18.750 | -0.117 | 0.247 | 1.000 |
| Multimodal: Baseline EVM + Depth z_score PSD | -0.051 | 20.833 | 18.750 | -0.058 | 0.818 | 1.000 |
| Multimodal: Depth+Seg EVM + Depth z_score PSD | 0.002 | 35.417 | 27.083 | 0.001 | 0.665 | 1.000 |
| Standalone Depth ROI vs Global (Welch PSD) | 6.552 | 27.083 | 60.417 | 0.509 | 0.001 | 0.007 |
| Standalone Depth FG (no YOLO) (Welch PSD) | 6.772 | 20.833 | 70.833 | 0.600 | 0.000 | 0.001 |
| Standalone Depth ROI vs Global (Adaptive Hyst.) | 16.677 | 8.333 | 89.583 | 1.165 | 0.000 | 0.000 |

## 3. Age-Stratified Performance Comparison

### MAE (RPM) by Pediatric Age Group

| Method | <2 mo (Neonate) | 2-11 mo (Infant) | 12-23 mo (Toddler) | 24-59 mo (Child) |
| --- | ---: | ---: | ---: | ---: |
| Baseline EVM (Windowed) | 3.88 | 9.10 | 3.10 | 3.73 |
| Depth+Seg ∩ Dual-IIR (Win) | 2.96 | 8.80 | 2.89 | 3.82 |
| Depth-ROI ∩ Dual-IIR (EVM) | 2.80 | 6.81 | 3.42 | 3.64 |
| Standalone Depth (Adaptive) | 18.50 | 31.90 | 20.19 | 13.85 |
| Standalone Depth (Welch PSD) | 4.06 | 17.50 | 9.03 | 10.01 |
| YOLO-Seg ∩ Dual-IIR (Win) | 3.70 | 5.98 | 2.70 | 3.86 |

### Within ±5 RPM (%) by Pediatric Age Group

| Method | <2 mo (Neonate) | 2-11 mo (Infant) | 12-23 mo (Toddler) | 24-59 mo (Child) |
| --- | ---: | ---: | ---: | ---: |
| Baseline EVM (Windowed) | 50.0% | 68.4% | 75.0% | 82.4% |
| Depth+Seg ∩ Dual-IIR (Win) | 100.0% | 68.4% | 87.5% | 76.5% |
| Depth-ROI ∩ Dual-IIR (EVM) | 75.0% | 57.9% | 75.0% | 82.4% |
| Standalone Depth (Adaptive) | 0.0% | 0.0% | 25.0% | 17.6% |
| Standalone Depth (Welch PSD) | 75.0% | 36.8% | 50.0% | 52.9% |
| YOLO-Seg ∩ Dual-IIR (Win) | 75.0% | 68.4% | 75.0% | 82.4% |
