"""
Experiment 10: Comprehensive Statistical Analysis (ANOVA, MANOVA, Non-Parametric,
Concordance, and WHO Clinical Classification) on the Full N=332 Mendeley Benchmark.

Outputs:
  - experiments/results/statistical_analysis.json
  - experiments/results/statistical_analysis_report.md
  - experiments/figures/fig10_statistical_analysis.png / .pdf
"""

import glob
import json
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

from sttensor.benchmarks import setup_publication_style


def repeated_measures_anova(X: np.ndarray) -> Dict[str, float]:
    """
    One-way repeated-measures ANOVA for N subjects x K methods.
    Returns F, df1, df2, p-value, partial eta-squared, and Greenhouse-Geisser epsilon.
    """
    n, k = X.shape
    grand_mean = np.mean(X)
    subj_means = np.mean(X, axis=1, keepdims=True)
    meth_means = np.mean(X, axis=0, keepdims=True)

    ss_treat = n * float(np.sum((meth_means - grand_mean) ** 2))
    ss_subj = k * float(np.sum((subj_means - grand_mean) ** 2))
    ss_total = float(np.sum((X - grand_mean) ** 2))
    ss_err = max(ss_total - ss_treat - ss_subj, 1e-12)

    df1 = k - 1
    df2 = (n - 1) * (k - 1)
    ms_treat = ss_treat / df1
    ms_err = ss_err / df2
    F = ms_treat / ms_err
    p = float(stats.f.sf(F, df1, df2))
    eta_p2 = ss_treat / (ss_treat + ss_err)

    # Greenhouse-Geisser sphericity epsilon
    S = np.cov(X, rowvar=False)
    S_mean = np.mean(S)
    S_row = np.mean(S, axis=1, keepdims=True)
    S_double = S - S_row - S_row.T + S_mean
    tr_S = float(np.trace(S_double))
    tr_S2 = float(np.sum(S_double * S_double))
    gg_eps = float(np.clip((tr_S ** 2) / max((k - 1) * tr_S2, 1e-12), 1.0 / (k - 1), 1.0))
    p_gg = float(stats.f.sf(F, df1 * gg_eps, df2 * gg_eps))

    return {
        "F": float(F),
        "df1": int(df1),
        "df2": int(df2),
        "p_value": p,
        "gg_epsilon": gg_eps,
        "p_value_gg": p_gg,
        "partial_eta_sq": float(eta_p2),
    }


def oneway_manova(Y: np.ndarray, groups: np.ndarray) -> Dict[str, float]:
    """
    Exact One-Way MANOVA (Pillai's Trace & Wilks' Lambda with F-approximations).
    Y: (N, p) dependent variable matrix; groups: (N,) categorical group labels.
    """
    uniq = np.unique(groups)
    g = len(uniq)
    n, p = Y.shape
    grand_mean = np.mean(Y, axis=0, keepdims=True)

    H = np.zeros((p, p), dtype=np.float64)
    E = np.zeros((p, p), dtype=np.float64)
    for grp in uniq:
        Yg = Y[groups == grp]
        ng = Yg.shape[0]
        mg = np.mean(Yg, axis=0, keepdims=True)
        diff_b = mg - grand_mean
        H += ng * (diff_b.T @ diff_b)
        diff_w = Yg - mg
        E += diff_w.T @ diff_w

    # Generalized eigenvalues of E^{-1} H
    eigvals = np.real(np.linalg.eigvals(np.linalg.pinv(E) @ H))
    eigvals = np.maximum(eigvals, 0.0)

    wilks = float(np.prod(1.0 / (1.0 + eigvals)))
    pillai = float(np.sum(eigvals / (1.0 + eigvals)))

    df_h = g - 1
    df_e = n - g
    s = min(p, df_h)
    m = 0.5 * (abs(p - df_h) - 1.0)
    N_param = 0.5 * (df_e - p - 1.0)

    # Pillai's trace F-approximation
    f_pillai = ((2.0 * N_param + s + 1.0) / max(2.0 * m + s + 1.0, 1e-9)) * (
        pillai / max(s - pillai, 1e-9)
    )
    df1_p = s * (2.0 * m + s + 1.0)
    df2_p = s * (2.0 * N_param + s + 1.0)
    p_pillai = float(stats.f.sf(f_pillai, df1_p, df2_p))

    # Rao's F-approximation for Wilks' Lambda
    t_num = p * p * df_h * df_h - 4.0
    t_den = p * p + df_h * df_h - 5.0
    t = np.sqrt(t_num / t_den) if t_den > 0 and t_num > 0 else 1.0
    w_stat = df_e + df_h - 0.5 * (p + df_h + 1.0)
    df1_w = p * df_h
    df2_w = w_stat * t - 0.5 * (p * df_h - 2.0)
    lam_1t = wilks ** (1.0 / t)
    f_wilks = ((1.0 - lam_1t) / max(lam_1t, 1e-12)) * (df2_w / max(df1_w, 1e-12))
    p_wilks = float(stats.f.sf(f_wilks, df1_w, df2_w))

    return {
        "n": int(n),
        "n_groups": int(g),
        "n_vars": int(p),
        "pillai_trace": pillai,
        "F_pillai": float(f_pillai),
        "df1_pillai": float(df1_p),
        "df2_pillai": float(df2_p),
        "p_pillai": p_pillai,
        "wilks_lambda": wilks,
        "F_wilks": float(f_wilks),
        "df1_wilks": float(df1_w),
        "df2_wilks": float(df2_w),
        "p_wilks": p_wilks,
    }


def lins_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Lin's Concordance Correlation Coefficient (measures both precision & accuracy)."""
    mt, mp = float(np.mean(y_true)), float(np.mean(y_pred))
    vt, vp = float(np.var(y_true)), float(np.var(y_pred))
    cov = float(np.mean((y_true - mt) * (y_pred - mp)))
    return float((2.0 * cov) / (vt + vp + (mt - mp) ** 2 + 1e-12))


def who_fast_breathing_cutoff(age_months: np.ndarray) -> np.ndarray:
    """WHO IMCI fast-breathing thresholds: >=60 (<2m), >=50 (2-11m), >=40 (12-59m)."""
    cut = np.full_like(age_months, 40.0, dtype=np.float64)
    cut[age_months < 12] = 50.0
    cut[age_months < 2] = 60.0
    return cut


def main() -> None:
    setup_publication_style()
    bench = pd.read_csv(os.path.join("experiments", "results", "mendeley_benchmark.csv"))
    dta_path = glob.glob(os.path.join("data", "mendeley_72dd3rkttf", "**", "*.dta"), recursive=True)[0]
    meta = pd.read_stata(dta_path)

    df = bench.merge(
        meta[["child_id", "sex", "cough_history", "cough_observed", "diff_breath_history", "diff_breath_observed"]],
        on="child_id",
        how="left",
    )

    gt = df["gt_rpm"].values
    method_cols = [
        ("Raw Diff", "rr_raw_diff"),
        ("Legacy EVM", "rr_legacy_eulerian"),
        ("Lambda1(2f)", "rr_lambda1_2f"),
        ("Causal Dual-Axis Goertzel", "rr_selective_goertzel"),
        ("Selective Cross-Spectral EVM", "rr_evm_signed"),
        ("Selective Fused (f+2f)", "rr_selective_fused"),
        ("Selective Windowed SNR-Median", "rr_windowed_rpm"),
    ]
    err_mat = np.column_stack([np.abs(df[c].values - gt) for _, c in method_cols])

    # 1. Repeated-Measures ANOVA & Friedman test across methods
    rm_anova = repeated_measures_anova(err_mat)
    friedman_stat, friedman_p = stats.friedmanchisquare(*[err_mat[:, j] for j in range(err_mat.shape[1])])

    # 2. Pairwise Wilcoxon signed-rank vs Selective Windowed SNR-Median (Holm-Bonferroni corrected)
    ref_idx = len(method_cols) - 1  # Selective Windowed SNR-Median
    ref_err = err_mat[:, ref_idx]
    pairwise = []
    raw_ps = []
    for j, (name, col) in enumerate(method_cols[:-1]):
        stat, p = stats.wilcoxon(err_mat[:, j], ref_err)
        diff = err_mat[:, j] - ref_err
        dz = float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-12))
        pairwise.append({"comparison": f"{name} vs Selective Windowed SNR-Median", "wilcoxon_W": float(stat), "p_raw": float(p), "cohens_dz": dz, "mean_diff_rpm": float(np.mean(diff))})
        raw_ps.append(float(p))

    # Holm-Bonferroni correction
    order = np.argsort(raw_ps)
    m = len(raw_ps)
    for rank, idx in enumerate(order):
        pairwise[idx]["p_holm"] = float(min(1.0, raw_ps[idx] * (m - rank)))

    # 3. MANOVA on multivariate outcomes [err_windowed, err_evm, err_goertzel, sqi]
    Y_multi = np.column_stack([
        np.abs(df["rr_windowed_rpm"].values - gt),
        np.abs(df["rr_evm_signed"].values - gt),
        np.abs(df["rr_selective_goertzel"].values - gt),
        df["sqi"].values,
    ])
    df["age_group"] = pd.cut(df["age_months"], bins=[-1, 1.9, 11.9, 60.0], labels=["<2m (neonate)", "2-11m (infant)", "12-59m (child)"])

    manova_results = {
        "facility_code": oneway_manova(Y_multi, df["facility"].astype(str).values),
        "age_group": oneway_manova(Y_multi, df["age_group"].astype(str).values),
        "cough_observed": oneway_manova(Y_multi, df["cough_observed"].astype(str).values),
        "diff_breath_observed": oneway_manova(Y_multi, df["diff_breath_observed"].astype(str).values),
        "sex": oneway_manova(Y_multi, df["sex"].astype(str).values),
    }

    # 4. Concordance (Lin's CCC) & WHO Fast-Breathing Clinical Classification
    cutoffs = who_fast_breathing_cutoff(df["age_months"].values)
    y_true_who = (gt >= cutoffs).astype(int)

    clinical_metrics = []
    for name, col in method_cols:
        pred = df[col].values
        ccc = lins_ccc(gt, pred)
        y_pred_who = (pred >= cutoffs).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_who, y_pred_who).ravel()
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        f1 = float(f1_score(y_true_who, y_pred_who))
        kappa = float(cohen_kappa_score(y_true_who, y_pred_who))
        clinical_metrics.append({
            "method": name,
            "lins_ccc": ccc,
            "who_sensitivity": float(sens),
            "who_specificity": float(spec),
            "who_f1": f1,
            "cohen_kappa": kappa,
        })

    # 5. Subgroup breakdown for Selective Windowed SNR-Median
    subgroups = {}
    for col_name in ["facility", "age_group", "cough_observed", "diff_breath_observed"]:
        grp_rows = []
        for val, gdf in df.groupby(col_name, observed=False):
            e = np.abs(gdf["rr_windowed_rpm"].values - gdf["gt_rpm"].values)
            grp_rows.append({
                "group": str(val),
                "n": int(len(gdf)),
                "mae_rpm": float(np.mean(e)),
                "median_ae_rpm": float(np.median(e)),
                "within_5rpm_pct": float(100.0 * np.mean(e <= 5.0)),
            })
        subgroups[col_name] = grp_rows

    results = {
        "n_subjects": int(len(df)),
        "repeated_measures_anova": rm_anova,
        "friedman_test": {"chi2": float(friedman_stat), "p_value": float(friedman_p)},
        "pairwise_wilcoxon_holm": pairwise,
        "manova_clinical_factors": manova_results,
        "clinical_concordance_and_who": clinical_metrics,
        "subgroups_selective_evm": subgroups,
    }

    os.makedirs(os.path.join("experiments", "results"), exist_ok=True)
    with open(os.path.join("experiments", "results", "statistical_analysis.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Write Markdown report
    lines = [
        "# Statistical Analysis Report (Mendeley Pediatric Dataset, N = 332)",
        "",
        "## 1. Omnibus Method Comparison (Repeated-Measures ANOVA & Friedman)",
        f"- **Repeated-Measures ANOVA** on absolute error across 6 methods: "
        f"$F({rm_anova['df1']}, {rm_anova['df2']}) = {rm_anova['F']:.2f}$, $p = {rm_anova['p_value']:.3e}$, "
        f"Greenhouse-Geisser $\\varepsilon = {rm_anova['gg_epsilon']:.3f}$ ($p_{{GG}} = {rm_anova['p_value_gg']:.3e}$), "
        f"$\\eta_p^2 = {rm_anova['partial_eta_sq']:.3f}$.",
        f"- **Friedman non-parametric test**: $\\chi^2(5) = {friedman_stat:.2f}$, $p = {friedman_p:.3e}$.",
        "",
        "## 2. Post-Hoc Pairwise Wilcoxon Signed-Rank (Holm-Bonferroni Corrected)",
        "| Comparison | Mean Diff (RPM) | Cohen's $d_z$ | $p_{\\mathrm{Holm}}$ |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for pw in pairwise:
        lines.append(f"| {pw['comparison']} | {pw['mean_diff_rpm']:+.2f} | {pw['cohens_dz']:+.2f} | {pw['p_holm']:.3e} |")

    lines += [
        "",
        "## 3. One-Way MANOVA on Clinical Covariates (DV = [Err_EVM, Err_Fused, Err_Goertzel, SNR])",
        "| Clinical Factor | Pillai's Trace | $F_{\\mathrm{Pillai}}$ | $p_{\\mathrm{Pillai}}$ | Wilks' $\\Lambda$ | $p_{\\mathrm{Wilks}}$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for fac, mres in manova_results.items():
        lines.append(
            f"| `{fac}` | {mres['pillai_trace']:.4f} | {mres['F_pillai']:.2f} | {mres['p_pillai']:.4f} | "
            f"{mres['wilks_lambda']:.4f} | {mres['p_wilks']:.4f} |"
        )

    lines += [
        "",
        "## 4. Lin's Concordance (CCC) & WHO Fast-Breathing Classification",
        "| Method | Lin's CCC | WHO Sensitivity | WHO Specificity | WHO F1 | Cohen's $\\kappa$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cm in clinical_metrics:
        lines.append(
            f"| {cm['method']} | {cm['lins_ccc']:.3f} | {100*cm['who_sensitivity']:.1f}% | "
            f"{100*cm['who_specificity']:.1f}% | {cm['who_f1']:.3f} | {cm['cohen_kappa']:.3f} |"
        )

    report_path = os.path.join("experiments", "results", "statistical_analysis_report.md")
    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nSaved JSON and Markdown report to {report_path}")


if __name__ == "__main__":
    main()
