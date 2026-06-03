#!/usr/bin/env python3
"""
PathoTrace v10.4 — Cost-Effectiveness Monte Carlo Simulation
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)


def simulate_scenario(genomes_per_year, prevalence, n_iter=10000,
                      seq_cost_range=(20, 200), review_time_range=(2, 20),
                      hourly_rate_range=(75, 250), infra_annual=2.5e6,
                      it_cost=1.2e6, sensitivity=0.82, specificity=0.85):
    """
    Monte Carlo cost-effectiveness for one deployment scenario.
    Returns summary statistics and break-even point.
    """
    seq_costs = RNG.uniform(*seq_cost_range, size=n_iter)
    review_times = RNG.uniform(*review_time_range, size=n_iter)
    hourly_rates = RNG.uniform(*hourly_rate_range, size=n_iter)

    # Expert-only baseline cost
    total_hours_baseline = genomes_per_year * review_times
    cost_baseline = total_hours_baseline * hourly_rates + genomes_per_year * seq_costs

    # PathoTrace triage
    flagged = genomes_per_year * ((1 - prevalence) * (1 - specificity) + prevalence * sensitivity)
    review_hours_triage = flagged * review_times
    cost_triage = review_hours_triage * hourly_rates + genomes_per_year * seq_costs + infra_annual + it_cost

    savings = cost_baseline - cost_triage
    savings_pct = savings / cost_baseline * 100
    time_savings_py = (total_hours_baseline - review_hours_triage) / 2000  # 2000 h/year

    # Break-even: review time at which savings = 0
    # Solving: (G*rt - flagged*rt)*hr = infra + it
    # => rt_be = (infra + it) / ((G - flagged) * hr_mean)
    hr_mean = np.mean(hourly_rates)
    rt_be = (infra_annual + it_cost) / ((genomes_per_year - np.median(flagged)) * hr_mean) / 3600  # rough hours
    # Actually let's compute exactly
    # We want: G*rt*hr = flagged*rt*hr + infra + it
    # rt_be = (infra + it) / ((G - flagged) * hr)
    # But flagged depends on prevalence/sens/spec, so use median flagged
    flagged_median = np.median(flagged)
    rt_be_exact = (infra_annual + it_cost) / ((genomes_per_year - flagged_median) * hr_mean)

    return {
        "genomes_per_year": genomes_per_year,
        "prevalence": prevalence,
        "cost_savings_median": np.median(savings),
        "cost_savings_mean": np.mean(savings),
        "cost_savings_pct_median": np.median(savings_pct),
        "cost_savings_pct_mean": np.mean(savings_pct),
        "time_savings_person_years_median": np.median(time_savings_py),
        "break_even_hours": rt_be_exact,
        "n_iter": n_iter,
    }


def run_all_scenarios():
    scenarios = [
        ("routine_surveillance", 50000, 0.001, (20, 200), (2, 20), (75, 250)),
        ("routine_surveillance_opt", 50000, 0.001, (20, 20), (2, 2), (75, 75)),
        ("routine_surveillance_pess", 50000, 0.001, (200, 200), (20, 20), (250, 250)),
        ("emergency_response", 5000, 0.05, (20, 200), (2, 20), (75, 250)),
        ("emergency_response_opt", 5000, 0.05, (20, 20), (2, 2), (75, 75)),
        ("emergency_response_pess", 5000, 0.05, (200, 200), (20, 20), (250, 250)),
        ("forensic_investigation", 100, 0.50, (20, 200), (2, 20), (75, 250)),
        ("forensic_investigation_pess", 100, 0.50, (200, 200), (20, 20), (250, 250)),
    ]
    rows = []
    for name, gpy, prev, seq_r, rev_r, hr_r in scenarios:
        res = simulate_scenario(gpy, prev, seq_cost_range=seq_r, review_time_range=rev_r, hourly_rate_range=hr_r)
        res["scenario"] = name
        rows.append(res)
    return pd.DataFrame(rows)


def save_cost_effectiveness(output_dir: Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = run_all_scenarios()
    df.to_csv(output_dir / "cost_effectiveness.csv", index=False)
    print("[CostEffect] Cost-effectiveness results:")
    print(df[["scenario", "genomes_per_year", "prevalence", "cost_savings_pct_median", "time_savings_person_years_median", "break_even_hours"]].to_string(index=False))
    return df


if __name__ == "__main__":
    save_cost_effectiveness(Path("output"))
