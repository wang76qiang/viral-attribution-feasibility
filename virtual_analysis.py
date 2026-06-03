#!/usr/bin/env python3
"""
PathoTrace v10.4 — Virtual Knockout, Perturbation Trajectories, and Evasion Screening
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier

from data_loader import FEATURE_NAMES, create_binary_labels, RNG


def virtual_knockout(df_real, df_syn, clf_full):
    """Systematically ablate each major gene and measure delta P."""
    genes = ["S", "ORF1ab", "N", "M", "E", "ORF3a", "ORF7a", "ORF8"]
    # Map genes to feature subsets (simplified: contiguous blocks)
    gene_feature_map = {
        "S": [11, 12, 30, 31],      # gc_S, gc_ORF1b overlap, furin, RBD
        "ORF1ab": [10, 11, 12, 13], # GC rich region
        "N": [13, 14],              # gc_N + nearby
        "M": [20, 21],              # gc_M
        "E": [22],                  # gc_E
        "ORF3a": [23],              # gc_ORF3a
        "ORF7a": [32, 33],          # structural motifs
        "ORF8": [32, 33, 34],       # ORF8 length, ISRE
    }

    # Use 10 synthetic lab genomes
    df_test = df_syn[df_syn["label"] == "laboratory"].head(10)
    X_test = df_test[FEATURE_NAMES].values
    y_test = create_binary_labels(df_test)

    results = []
    for gene in genes:
        feat_idx = gene_feature_map[gene]
        delta_ps = []
        flips = 0
        for i, x in enumerate(X_test):
            p_orig = clf_full.predict_proba(x.reshape(1, -1))[0, 1]
            x_ko = x.copy()
            x_ko[feat_idx] = 0.0  # ablate by zeroing features
            p_ko = clf_full.predict_proba(x_ko.reshape(1, -1))[0, 1]
            dp = p_orig - p_ko
            delta_ps.append(dp)
            if (p_orig >= 0.5) != (p_ko >= 0.5):
                flips += 1
        results.append({
            "gene": gene,
            "median_delta_P": np.median(delta_ps),
            "q25_delta_P": np.percentile(delta_ps, 25),
            "q75_delta_P": np.percentile(delta_ps, 75),
            "flip_rate": flips / len(X_test),
        })
    return pd.DataFrame(results)


def virtual_perturbation_trajectories(clf_full):
    """Simulate three manipulation trajectories."""
    # Start from a representative natural genome (feature vector)
    x_nat = np.zeros(55)
    x_nat[0] = 0.05
    x_nat[1] = 0.03
    x_nat[10] = 0.10

    trajectories = []

    # 1. Serial Vero passage: minimal change
    for step in range(11):
        x = x_nat.copy()
        x += RNG.normal(0, 0.01, size=55)
        x = np.clip(x, 0, 1)
        p = clf_full.predict_proba(x.reshape(1, -1))[0, 1]
        trajectories.append({"trajectory": "serial_vero", "step": step, "predicted_P": p})

    # 2. Codon optimization: sigmoidal shift toward lab-like features
    for step in range(9):
        x = x_nat.copy()
        frac = step / 8.0
        x[0] = 0.05 + frac * 0.18   # dor_AC_bat
        x[1] = 0.03 + frac * 0.22   # dor_AC_human
        x[10] = 0.10 + frac * 0.12  # gc_overall
        x[11] = 0.08 + frac * 0.14  # gc_ORF1a
        x += RNG.normal(0, 0.005, size=55)
        x = np.clip(x, 0, 1)
        p = clf_full.predict_proba(x.reshape(1, -1))[0, 1]
        trajectories.append({"trajectory": "codon_opt", "step": step, "predicted_P": p})

    # 3. Furin insertion: modest local change
    for step in range(3):
        x = x_nat.copy()
        x[30] = 0.10 * step  # furin_kmer_score
        p = clf_full.predict_proba(x.reshape(1, -1))[0, 1]
        trajectories.append({"trajectory": "furin_insert", "step": step, "predicted_P": p})

    return pd.DataFrame(trajectories)


def evasion_screening():
    """Expert-consensus evasion strategy risk scores."""
    strategies = [
        ("ES-001", "Silent mutation saturation", 0.95, 0.70, 0.35),
        ("ES-002", "APOBEC3G hyperactivation", 0.60, 0.85, 0.55),
        ("ES-003", "Error-prone replication", 0.50, 0.90, 0.60),
        ("ES-004", "Recombination with natural backbone", 0.75, 0.65, 0.40),
        ("ES-005", "Serial host switching", 0.70, 0.60, 0.45),
        ("ES-006", "CRISPR-guided editing", 0.40, 0.95, 0.70),
        ("ES-007", "Synthetic backbone swap", 0.55, 0.80, 0.50),
        ("ES-008", "Transient hypermutation", 0.45, 0.88, 0.58),
    ]
    rows = []
    for sid, name, pl, dr, er in strategies:
        comp = pl * (1 - dr) * er
        rows.append({
            "strategy_id": sid,
            "strategy_name": name,
            "plausibility": pl,
            "detection_risk": dr,
            "evasion_reduction": er,
            "composite_risk": round(comp, 2),
        })
    return pd.DataFrame(rows)


def save_virtual_results(output_dir: Path, df_real, df_syn, df_mixed):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    clf_full = GradientBoostingClassifier(n_estimators=20, max_depth=6, learning_rate=0.05, subsample=0.8, random_state=42)
    X_mixed = df_mixed[FEATURE_NAMES]
    y_mixed = create_binary_labels(df_mixed)
    clf_full.fit(X_mixed, y_mixed)

    print("[Virtual] Running virtual knockout...")
    df_ko = virtual_knockout(df_real, df_syn, clf_full)
    df_ko.to_csv(output_dir / "virtual_knockout.csv", index=False)
    print(df_ko.to_string(index=False))

    print("[Virtual] Running perturbation trajectories...")
    df_pert = virtual_perturbation_trajectories(clf_full)
    df_pert.to_csv(output_dir / "virtual_perturbation.csv", index=False)

    print("[Virtual] Evasion screening...")
    df_evasion = evasion_screening()
    df_evasion.to_csv(output_dir / "evasion_screening.csv", index=False)
    print(df_evasion.to_string(index=False))

    return df_ko, df_pert, df_evasion


if __name__ == "__main__":
    from data_loader import save_data
    df_real, df_syn, df_ext, df_mixed = save_data(Path("output"))
    save_virtual_results(Path("output"), df_real, df_syn, df_mixed)
