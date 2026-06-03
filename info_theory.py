#!/usr/bin/env python3
"""
PathoTrace v10.4 — Information-Theoretic Bounds via Fano Inequality
"""
import numpy as np
import pandas as pd
from pathlib import Path


def binary_entropy(p):
    """Shannon binary entropy H(p) in bits."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def fano_bounds(empirical_error_rate, prior_lab=0.558):
    """
    Compute information-theoretic bounds from empirical error rate.
    Returns dict with mutual info lower bound, info capture rate, etc.
    """
    P_e = empirical_error_rate
    H_Pe = binary_entropy(P_e)

    # Balanced priors
    max_info_balanced = 1.0  # bits
    I_xy_balanced = max(0, max_info_balanced - H_Pe)
    capture_rate_balanced = I_xy_balanced / max_info_balanced

    # Empirical priors
    p_lab = prior_lab
    p_nat = 1 - p_lab
    H_Y_emp = -(p_lab * np.log2(p_lab) + p_nat * np.log2(p_nat))
    max_info_empirical = H_Y_emp
    I_xy_empirical = max(0, max_info_empirical - H_Pe)
    capture_rate_empirical = I_xy_empirical / max_info_empirical if max_info_empirical > 0 else 0

    # Information gap
    gap_balanced = max_info_balanced - I_xy_balanced
    gap_empirical = max_info_empirical - I_xy_empirical

    return {
        "empirical_error_rate": P_e,
        "binary_entropy_Pe": H_Pe,
        "I_xy_balanced_bits": I_xy_balanced,
        "capture_rate_balanced_pct": capture_rate_balanced * 100,
        "I_xy_empirical_bits": I_xy_empirical,
        "capture_rate_empirical_pct": capture_rate_empirical * 100,
        "H_Y_empirical_bits": H_Y_emp,
        "information_gap_balanced_bits": gap_balanced,
        "information_gap_empirical_bits": gap_empirical,
    }


def compute_ppv_npv(sensitivity, specificity, prevalence):
    """Positive and negative predictive values."""
    sens = sensitivity
    spec = specificity
    prev = prevalence
    PPV = (sens * prev) / (sens * prev + (1 - spec) * (1 - prev))
    NPV = (spec * (1 - prev)) / (spec * (1 - prev) + (1 - sens) * prev)
    NNE = 1 / (sens * prev + (1 - spec) * (1 - prev)) if (sens * prev + (1 - spec) * (1 - prev)) > 0 else np.inf
    return PPV, NPV, NNE


def diagnostic_table(sens=0.82, spec=0.85, thresholds=[0.43, 0.70, 0.90], prevalences=[0.001, 0.05, 0.50]):
    """Generate Table 3 equivalent."""
    rows = []
    # Sensitivity/specificity pairs at each threshold (simplified)
    th_metrics = {
        0.43: (0.82, 0.85),
        0.70: (0.65, 0.93),
        0.90: (0.45, 0.98),
    }
    for th in thresholds:
        s, sp = th_metrics.get(th, (sens, spec))
        for prev in prevalences:
            ppv, npv, nne = compute_ppv_npv(s, sp, prev)
            rows.append({
                "threshold": th,
                "sensitivity": s,
                "specificity": sp,
                "prevalence": prev,
                "ppv": ppv,
                "npv": npv,
                "nne": nne,
            })
    return pd.DataFrame(rows)


def sample_size_requirement(capture_rate, target_confidence=0.95, target_precision=0.05):
    """
    Estimate required sample size to achieve a given information capture
    with specified confidence and precision, using the normal approximation.
    n >= (Z^2 * p * (1-p)) / e^2
    """
    from scipy.stats import norm
    Z = norm.ppf(1 - (1 - target_confidence) / 2)
    p = capture_rate
    n = (Z**2 * p * (1 - p)) / (target_precision**2)
    return int(np.ceil(n))


def save_info_theory(output_dir: Path, empirical_error=0.167):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bounds = fano_bounds(empirical_error, prior_lab=0.558)
    print("[InfoTheory] Fano bounds:")
    for k, v in bounds.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Sample size requirement for 95% CI on capture rate
    n_req = sample_size_requirement(bounds["capture_rate_balanced_pct"] / 100.0)
    bounds["required_n_for_95CI_5pct_precision"] = n_req
    print(f"  required_n_for_95CI_5pct_precision: {n_req}")

    df_bounds = pd.DataFrame([bounds])
    df_bounds.to_csv(output_dir / "info_theory_bounds.csv", index=False)

    df_diag = diagnostic_table()
    df_diag.to_csv(output_dir / "diagnostic_epidemiology.csv", index=False)
    print("[InfoTheory] Diagnostic table (first 6 rows):")
    print(df_diag.head(6).to_string(index=False))

    return df_bounds, df_diag


if __name__ == "__main__":
    save_info_theory(Path("output"))
