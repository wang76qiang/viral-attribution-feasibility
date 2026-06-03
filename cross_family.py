#!/usr/bin/env python3
"""
PathoTrace v10.6 — Cross-Family Generalization via Attribution Phase Transition Theory.
Replaces v10.5 SNR model with two-parameter APTT framework.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from phase_transition import compute_gamma, compute_snr_eff, compute_theoretical_auc, classify_phase, K_VIRAL


def build_viral_family_atlas():
    """
    Literature-derived parameters for major viral families using APTT.
    Gamma = K_VIRAL * sqrt(L), calibrated on betacoronavirus (SNR_eff = 1.45).
    """
    families = [
        ("Betacoronavirus", 30.0, 8e-4, 10, 0.15, "Calibrated: AUC_obs=0.847"),
        ("Alphacoronavirus", 28.0, 1e-3, 10, 0.13, "Literature"),
        ("Influenza A", 13.5, 2e-3, 5, 0.08, "Literature"),
        ("Filovirus (Ebola)", 19.0, 7e-4, 20, 0.10, "Literature"),
        ("Paramyxovirus", 15.0, 1e-3, 10, 0.09, "Literature"),
        ("Picornavirus (Rhinovirus)", 7.5, 3e-3, 5, 0.05, "Literature"),
        ("Flavivirus (Zika)", 11.0, 1e-3, 8, 0.07, "Literature"),
        ("Arenavirus", 10.5, 1.5e-3, 15, 0.06, "Literature"),
        ("Bunyavirus", 12.0, 1e-3, 10, 0.07, "Literature"),
        ("Poxvirus", 190.0, 1e-5, 50, 0.20, "Literature"),
    ]
    
    results = []
    for family, L_kb, mu, t, delta_comp, source in families:
        L = L_kb * 1000
        gamma = compute_gamma(K_VIRAL, L)
        snr_base = delta_comp / np.sqrt(L * mu * t)
        snr_eff = compute_snr_eff(delta_comp, gamma, L, mu, t)
        auc_theory = compute_theoretical_auc(snr_eff)
        phase = classify_phase(snr_eff)
        
        results.append({
            "family": family,
            "genome_length_kb": L_kb,
            "mutation_rate": mu,
            "evolution_time_years": t,
            "delta_compositional": delta_comp,
            "gamma_amplification": round(gamma, 2),
            "snr_base": round(snr_base, 5),
            "snr_effective": round(snr_eff, 3),
            "theoretical_auc": round(auc_theory, 4),
            "phase": phase,
            "source": source,
        })
    
    return pd.DataFrame(results)


def save_cross_family(output_dir: Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("[CrossFamily] Building viral family attribution phase atlas...")
    df_atlas = build_viral_family_atlas()
    df_atlas.to_csv(output_dir / "cross_family_atlas.csv", index=False)
    print(df_atlas.to_string(index=False))
    
    ordered = df_atlas[df_atlas["phase"] == "ORDERED"]
    critical = df_atlas[df_atlas["phase"] == "CRITICAL"]
    disordered = df_atlas[df_atlas["phase"] == "DISORDERED"]
    print(f"\n[CrossFamily] ORDERED: {list(ordered['family'])}")
    print(f"[CrossFamily] CRITICAL: {list(critical['family'])}")
    print(f"[CrossFamily] DISORDERED: {list(disordered['family'])}")
    
    return df_atlas


if __name__ == "__main__":
    save_cross_family(Path("output"))
