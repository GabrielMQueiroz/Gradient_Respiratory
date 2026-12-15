"""
Generate a clean 2-panel publication MAE Complementarity Heatmap for Experiment 14:
  - Panel A: Method x Pediatric Age-Group MAE Heatmap (with Δ% vs. Baseline & per-column winner highlight)
  - Panel B: Complementarity Matrix showing how Dual-IIR EVM + Depth-ROI / YOLO-Seg
             outperform either family used alone (Standalone / Replace vs. Gated ∩ Dual-IIR).

Outputs:
  - experiments/figures/fig14e_mae_complementarity_heatmap.png
  - experiments/figures/fig14e_mae_complementarity_heatmap.pdf
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(REPO_ROOT, "experiments", "results")
FIGURES_DIR = os.path.join(REPO_ROOT, "experiments", "figures")
CSV_PATH = os.path.join(RESULTS_DIR, "exp14_depth_roi_comparison.csv")


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def main() -> None:
    setup_style()
    df = pd.read_csv(CSV_PATH)
    gt_all = df["gt_rpm"].values

    bins = [-0.1, 2.0, 12.0, 24.0, 100.0]
    grp_keys = ["<2m", "2-11m", "12-23m", "24-59m"]
    df["age_grp"] = pd.cut(df["age_months"], bins=bins, labels=grp_keys, right=False)

    # ------------------------------------------------------------------
    # Panel A Data: Method x Age-Group MAE (RPM)
    # ------------------------------------------------------------------
    row_specs = [
        ("Standalone Depth\n(Adaptive Hyst.)", "depth_roi_adaptive"),
        ("Standalone Depth\n(Welch PSD)", "depth_roi_psd"),
        ("Baseline Dual-IIR\n(Pure 4×4 EVM)", "base_evm"),
        ("Baseline Dual-IIR\n(Windowed f+2f)", "base_win"),
        ("Depth-ROI ∩ Dual-IIR\n(Pure 4×4 EVM)", "depth_gated_evm"),
        ("YOLO-Seg ∩ Dual-IIR\n(Windowed f+2f)", "seg_gated_win"),
        ("Depth+Seg ∩ Dual-IIR\n(Windowed f+2f)", "depth_seg_gated_win"),
    ]

    col_labels = []
    for k, nice in zip(grp_keys, ["<2 mo\nNeonate", "2–11 mo\nInfant", "12–23 mo\nToddler", "24–59 mo\nChild"]):
        n_k = int((df["age_grp"] == k).sum())
        col_labels.append(f"{nice}\n(n={n_k})")
    col_labels.append(f"Overall\nAll Ages\n(N={len(df)})")

    mat_a = np.zeros((len(row_specs), len(col_labels)), dtype=np.float64)
    for r_i, (_, col_name) in enumerate(row_specs):
        for c_i, k in enumerate(grp_keys):
            sub = df[df["age_grp"] == k]
            mat_a[r_i, c_i] = float(np.mean(np.abs(sub[col_name].values - sub["gt_rpm"].values)))
        mat_a[r_i, -1] = float(np.mean(np.abs(df[col_name].values - gt_all)))

    # Reference row for delta% annotation: Baseline Dual-IIR (Windowed f+2f) at row index 3
    base_row = mat_a[3, :]

    # ------------------------------------------------------------------
    # Panel B Data: Complementarity Matrix (External Spatial Cue x Integration Mode)
    # Shows Standalone/Replace vs. Complementary Gating (∩ Dual-IIR)
    # ------------------------------------------------------------------
    comp_rows = [
        "No External ROI\n(Dual-IIR Only)",
        "YOLO-Seg\n(Anatomical Mask)",
        "Depth-ROI\n(Depth Anything V2)",
        "Depth + YOLO-Seg\n(Combined Spatial)",
    ]
    comp_cols = [
        "Replace Dual-IIR /\nStandalone",
        "Complement ∩ Dual-IIR\n(Pure 4×4 EVM)",
        "Complement ∩ Dual-IIR\n(Windowed f+2f)",
    ]
    # Exact MAE values from N=48 benchmark
    # Row 0 (No External ROI): Standalone = N/A (nan), Pure EVM = base_evm, Windowed = base_win
    # Row 1 (YOLO-Seg): Replace = seg_only_evm, Pure EVM = seg_gated_evm, Windowed = seg_gated_win
    # Row 2 (Depth-ROI): Replace = depth_only_evm (and note Standalone Depth PSD=12.31), Pure EVM = depth_gated_evm, Windowed = depth_gated_win
    # Row 3 (Depth+YOLO-Seg): Standalone Depth ROI PSD = depth_roi_psd, Pure EVM = depth_seg_gated_evm, Windowed = depth_seg_gated_win
    def mae_of(c: str) -> float:
        return float(np.mean(np.abs(df[c].values - gt_all)))

    def r_of(c: str) -> float:
        return float(np.corrcoef(gt_all, df[c].values)[0, 1])

    def w5_of(c: str) -> float:
        return float(100.0 * np.mean(np.abs(df[c].values - gt_all) <= 5.0))

    comp_cols_map = [
        [None, "base_evm", "base_win"],
        ["seg_only_evm", "seg_gated_evm", "seg_gated_win"],
        ["depth_only_evm", "depth_gated_evm", "depth_gated_win"],
        ["depth_roi_psd", "depth_seg_gated_evm", "depth_seg_gated_win"],
    ]
    mat_b = np.full((4, 3), np.nan, dtype=np.float64)
    meta_b = [["" for _ in range(3)] for _ in range(4)]
    for ri in range(4):
        for ci in range(3):
            cname = comp_cols_map[ri][ci]
            if cname is None:
                continue
            m_val = mae_of(cname)
            r_val = r_of(cname)
            w_val = w5_of(cname)
            mat_b[ri, ci] = m_val
            extra = "\n[Depth PSD]" if cname == "depth_roi_psd" else ""
            meta_b[ri][ci] = f"{m_val:.2f} RPM\n(r={r_val:.2f}, {w_val:.0f}% ≤5){extra}"

    # ------------------------------------------------------------------
    # Render 2-panel Figure
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(16.8, 6.8), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.34)

    # --- Panel A ---
    ax1 = fig.add_subplot(gs[0, 0])
    # Cap color scale at 16 RPM so differences in the 2.5 - 10 RPM clinical range have crisp visual contrast
    im1 = ax1.imshow(mat_a, cmap="RdYlGn_r", vmin=2.2, vmax=15.0, aspect="auto")

    ax1.set_xticks(np.arange(len(col_labels)))
    ax1.set_xticklabels(col_labels, fontsize=9.0)
    ax1.set_yticks(np.arange(len(row_specs)))
    ax1.set_yticklabels([r[0] for r in row_specs], fontsize=8.8)
    ax1.set_title("A. MAE (RPM) Across Pediatric Age Groups & Overall", pad=12, loc="left")

    # Subtle separator before "Overall" column and between Standalone / Baseline / Combined
    ax1.axvline(3.5, color="#111827", linewidth=2.0)
    ax1.axhline(1.5, color="#111827", linewidth=1.2, linestyle="--", alpha=0.65)
    ax1.axhline(3.5, color="#111827", linewidth=1.2, linestyle="--", alpha=0.65)

    for ri in range(mat_a.shape[0]):
        for ci in range(mat_a.shape[1]):
            val = mat_a[ri, ci]
            delta_pct = 100.0 * (val - base_row[ci]) / max(base_row[ci], 1e-6)
            # Choose high-contrast text color
            txt_col = "white" if (val >= 12.0 or val <= 3.1) else "#111827"
            if ri == 3:
                cell_str = f"{val:.2f}\n(ref)"
            else:
                sign = "+" if delta_pct > 0 else ""
                cell_str = f"{val:.2f}\n({sign}{delta_pct:.0f}%)"
            ax1.text(ci, ri, cell_str, ha="center", va="center", fontsize=8.2, fontweight="bold" if ri >= 4 else "normal", color=txt_col)

    # Highlight lowest MAE cell in each column with a crisp dark border
    for ci in range(mat_a.shape[1]):
        best_r = int(np.argmin(mat_a[:, ci]))
        rect = Rectangle((ci - 0.48, best_r - 0.48), 0.96, 0.96, fill=False, edgecolor="#0F172A", linewidth=2.4)
        ax1.add_patch(rect)

    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.042, pad=0.02)
    cbar1.set_label("MAE (RPM) — Lower (Green) is Better", fontsize=9.2)

    # --- Panel B: Complementarity Matrix ---
    ax2 = fig.add_subplot(gs[0, 1])
    masked_b = np.ma.masked_invalid(mat_b)
    cmap_b = plt.get_cmap("RdYlGn_r").copy()
    cmap_b.set_bad(color="#E5E7EB")
    im2 = ax2.imshow(masked_b, cmap=cmap_b, vmin=4.0, vmax=12.5, aspect="auto")

    ax2.set_xticks(np.arange(len(comp_cols)))
    ax2.set_xticklabels(comp_cols, fontsize=8.8)
    ax2.set_yticks(np.arange(len(comp_rows)))
    ax2.set_yticklabels(comp_rows, fontsize=8.8)
    ax2.set_title("B. Complementarity Matrix (Standalone vs. ∩ Dual-IIR)", pad=12, loc="left")

    for ri in range(4):
        for ci in range(3):
            val = mat_b[ri, ci]
            if np.isnan(val):
                ax2.text(ci, ri, "—\n(Baseline is\nDual-IIR)", ha="center", va="center", fontsize=8.3, color="#6B7280", style="italic")
                continue
            txt_col = "white" if (val >= 10.5 or val <= 4.85) else "#111827"
            ax2.text(
                ci, ri, meta_b[ri][ci],
                ha="center", va="center", fontsize=8.2,
                fontweight="bold" if val < 5.0 else "normal",
                color=txt_col,
            )

    # Highlight the two complementary winners (< 5.0 RPM: Depth-ROI ∩ Dual-IIR & YOLO-Seg ∩ Dual-IIR)
    for (ri, ci) in [(2, 1), (1, 2)]:
        rect = Rectangle((ci - 0.48, ri - 0.48), 0.96, 0.96, fill=False, edgecolor="#0F172A", linewidth=2.5)
        ax2.add_patch(rect)

    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.045, pad=0.02)
    cbar2.set_label("Overall MAE (RPM, N = 48)", fontsize=9.2)

    fig.suptitle(
        "Complementary Gain of Depth-Analysis ROI & YOLO-Seg with Dual-IIR Directional EVM (Mendeley N = 48)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    os.makedirs(FIGURES_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        out = os.path.join(FIGURES_DIR, f"fig14e_mae_complementarity_heatmap.{ext}")
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap: {os.path.join(FIGURES_DIR, 'fig14e_mae_complementarity_heatmap.png')}", flush=True)


if __name__ == "__main__":
    main()
