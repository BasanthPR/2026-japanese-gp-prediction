"""
ensemble.py — Combine 5-model outputs into final ensemble predictions
2026 F1 Japanese GP Prediction System
"""

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

from utils import print_progress, get_driver_team, QUALIFYING_GRID_2026_JAPAN


def _normalize(prob_dict: dict) -> dict:
    """Normalize a probability dict to sum to 1."""
    total = sum(prob_dict.values())
    if total <= 0:
        n = len(prob_dict)
        return {k: 1.0 / n for k in prob_dict}
    return {k: v / total for k, v in prob_dict.items()}


def combine(bayesian_results: dict,
            monte_carlo_results: dict,
            xgboost_results: dict,
            tyre_results: dict,
            sc_results: dict,
            df_features: pd.DataFrame) -> dict:
    """
    Combine all model outputs into ensemble win probabilities.
    Returns dict with final_win_prob, podium_probs, agreement_scores, and all model outputs.
    """
    drivers = df_features['driver'].tolist()
    n = len(drivers)

    # ── 1. Extract win probabilities from each model ──────────
    bayesian_win_prob = bayesian_results.get('win_prob', {})
    monte_carlo_win_prob = monte_carlo_results.get('win_prob', {})
    xgboost_win_prob = xgboost_results.get('win_prob', {})

    # Ensure all drivers are present (fill missing with uniform)
    uniform = 1.0 / n
    for d in drivers:
        if d not in bayesian_win_prob:
            bayesian_win_prob[d] = uniform
        if d not in monte_carlo_win_prob:
            monte_carlo_win_prob[d] = uniform
        if d not in xgboost_win_prob:
            xgboost_win_prob[d] = uniform

    bayesian_win_prob = _normalize(bayesian_win_prob)
    monte_carlo_win_prob = _normalize(monte_carlo_win_prob)
    xgboost_win_prob = _normalize(xgboost_win_prob)

    # ── 2. Tyre-adjusted MC probabilities ────────────────────
    mean_deg = df_features['fp2_race_sim_deg_rate'].replace(0, np.nan).mean()
    if np.isnan(mean_deg) or mean_deg == 0:
        mean_deg = 0.055

    tyre_adjusted = {}
    for d in drivers:
        row = df_features[df_features['driver'] == d]
        if row.empty:
            deg = mean_deg
        else:
            deg = float(row['fp2_race_sim_deg_rate'].values[0])
            if np.isnan(deg):
                deg = mean_deg
        tyre_factor = 1.0 - (deg / mean_deg) * 0.1
        tyre_factor = float(np.clip(tyre_factor, 0.5, 1.5))
        tyre_adjusted[d] = monte_carlo_win_prob[d] * tyre_factor

    tyre_adjusted = _normalize(tyre_adjusted)

    # ── 3. SC-adjusted delta ──────────────────────────────────
    sc_position_gain = sc_results.get('sc_position_gain', {})
    sc_adjusted_delta = {}
    for d in drivers:
        row = df_features[df_features['driver'] == d]
        if row.empty:
            grid_pos = 11
        else:
            grid_pos = int(row['grid_position'].values[0])
        gain = sc_position_gain.get(grid_pos, 0.0)
        sc_adjusted_delta[d] = float(gain * 0.01)

    # ── 4. Final ensemble combination ─────────────────────────
    # Weights: Bayesian 0.35, MC 0.30, XGBoost 0.20, Tyre-adj MC 0.10, SC 0.05
    raw_final = {}
    for d in drivers:
        sc_comp = float(np.clip(sc_adjusted_delta[d] + 1.0 / n, 0.0, 1.0))
        raw_final[d] = (
            0.35 * bayesian_win_prob[d]
            + 0.30 * monte_carlo_win_prob[d]
            + 0.20 * xgboost_win_prob[d]
            + 0.10 * tyre_adjusted[d]
            + 0.05 * sc_comp
        )

    final_win_prob = _normalize(raw_final)

    # ── 5. Podium probabilities (from MC as primary) ──────────
    p1_prob = _normalize(monte_carlo_win_prob)
    p2_prob = _normalize(monte_carlo_results.get('p2_prob', {d: uniform for d in drivers}))
    p3_prob = _normalize(monte_carlo_results.get('p3_prob', {d: uniform for d in drivers}))

    podium_probs = {}
    for d in drivers:
        podium_probs[d] = {
            'p1': final_win_prob[d],
            'p2': p2_prob.get(d, uniform),
            'p3': p3_prob.get(d, uniform),
            'top3': (final_win_prob[d]
                     + p2_prob.get(d, uniform)
                     + p3_prob.get(d, uniform)),
        }

    # ── 6. Model agreement score ─────────────────────────────
    # Get top 5 from each model
    def top5(prob_dict):
        return set(sorted(prob_dict, key=prob_dict.get, reverse=True)[:5])

    top5_bayes = top5(bayesian_win_prob)
    top5_mc = top5(monte_carlo_win_prob)
    top5_xgb = top5(xgboost_win_prob)
    top5_tyre = top5(tyre_adjusted)
    top5_ens = top5(final_win_prob)

    all_top5_sets = [top5_bayes, top5_mc, top5_xgb, top5_tyre, top5_ens]

    agreement_scores = {}
    for d in drivers:
        count = sum(1 for s in all_top5_sets if d in s)
        agreement_scores[d] = count

    high_confidence = {d for d, s in agreement_scores.items() if s >= 4}
    uncertain = {d for d, s in agreement_scores.items() if s <= 2}

    # ── 7. Print ensemble results ─────────────────────────────
    print()
    print("=" * 60)
    print("2026 JAPANESE GP — ENSEMBLE WIN PROBABILITIES")
    print("=" * 60)

    sorted_drivers = sorted(drivers, key=lambda d: final_win_prob[d], reverse=True)
    for rank, d in enumerate(sorted_drivers, 1):
        team = get_driver_team(d)
        prob = final_win_prob[d]
        conf = " ★" if d in high_confidence else ("  ?" if d in uncertain else "  ")
        print(f"P{rank:2d}  {d:<25} {prob * 100:5.1f}%  [{team}]{conf}")

    print("=" * 60)
    top3 = sorted_drivers[:3]
    print("Top 3 predicted podium:")
    for rank, d in enumerate(top3, 1):
        print(f"  P{rank}: {d} ({final_win_prob[d] * 100:.1f}%)")
    print("=" * 60)

    # ── 8. Per-model top-5 table ──────────────────────────────
    model_top5 = {
        'Bayesian': sorted(bayesian_win_prob, key=bayesian_win_prob.get, reverse=True)[:5],
        'MonteCarlo': sorted(monte_carlo_win_prob, key=monte_carlo_win_prob.get, reverse=True)[:5],
        'XGBoost': sorted(xgboost_win_prob, key=xgboost_win_prob.get, reverse=True)[:5],
        'TyreAdj': sorted(tyre_adjusted, key=tyre_adjusted.get, reverse=True)[:5],
        'Ensemble': sorted_drivers[:5],
    }

    return {
        'final_win_prob': final_win_prob,
        'podium_probs': podium_probs,
        'agreement_scores': agreement_scores,
        'high_confidence': high_confidence,
        'uncertain': uncertain,
        'bayesian_win_prob': bayesian_win_prob,
        'monte_carlo_win_prob': monte_carlo_win_prob,
        'xgboost_win_prob': xgboost_win_prob,
        'tyre_adjusted': tyre_adjusted,
        'sc_adjusted_delta': sc_adjusted_delta,
        'model_top5': model_top5,
        'sorted_drivers': sorted_drivers,
        'drivers': drivers,
    }
