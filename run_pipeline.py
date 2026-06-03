#!/usr/bin/env python3
"""PathoTrace v10.6 — Complete Analysis Pipeline (Science Phase-Transition Reframing)"""
import numpy as np
from pathlib import Path
from data_loader import save_data
from evaluation import save_results
from adversarial import save_adversarial_results
from info_theory import save_info_theory
from virtual_analysis import save_virtual_results
from cost_effectiveness import save_cost_effectiveness
from phase_transition import save_phase_transition
from impossibility_triangle import save_impossibility_triangle
from uncertainty_principle import save_uncertainty_principle
from generate_figures import generate_all_figures

if __name__ == '__main__':
    RNG = np.random.default_rng(42)
    output_dir = Path(__file__).parent / "output"
    print("="*70 + "\nPathoTrace v10.6 — Phase-Transition Framework for Complex-System\n"
          "                     Non-Natural Intervention Detection\n" + "="*70)
    
    # Generate pre-computed CSVs first (needed by figures)
    import generate_all_csvs
    
    df_real, df_syn, df_ext, df_mixed = save_data(output_dir)
    save_results(output_dir, df_real, df_syn)
    save_adversarial_results(output_dir, df_real, df_mixed)
    save_info_theory(output_dir, empirical_error=0.167)
    save_virtual_results(output_dir, df_real, df_syn, df_mixed)
    save_cost_effectiveness(output_dir)
    
    # v10.6 NEW: Phase transition theory
    save_phase_transition(output_dir)
    save_impossibility_triangle(output_dir)
    save_uncertainty_principle(output_dir, df_real)
    
    # Generate all figures (1–10)
    generate_all_figures()
    
    print("\n[Done] All v10.6 outputs generated in", output_dir)
    print("[Done] Figures saved to", output_dir / "figures")
