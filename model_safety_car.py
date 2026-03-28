"""
model_safety_car.py — Safety car probability and position impact model
2026 F1 Japanese GP Prediction System
"""

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

from utils import print_progress, QUALIFYING_GRID_2026_JAPAN

# Known Suzuka SC history
SC_HISTORY = {
    2019: {'sc': True,  'laps': [37]},
    2021: {'sc': False, 'laps': []},
    2022: {'sc': True,  'laps': [1, 2, 3]},   # red flag + SC
    2023: {'sc': False, 'laps': []},
    2024: {'sc': True,  'laps': [3]},
    2018: {'sc': True,  'laps': [1]},
    2017: {'sc': False, 'laps': []},
    2016: {'sc': False, 'laps': []},
    2015: {'sc': True,  'laps': [2]},
    2014: {'sc': True,  'laps': [1, 43]},
    2013: {'sc': True,  'laps': [1]},
    2012: {'sc': False, 'laps': []},
    2011: {'sc': True,  'laps': [2]},
    2010: {'sc': True,  'laps': [1]},
}

RACE_LAPS = 53


def _bucket_lap(lap, total_laps=RACE_LAPS):
    """Classify lap into early / mid / late bucket."""
    frac = lap / total_laps
    if frac < 0.30:
        return 'early'
    elif frac < 0.75:
        return 'mid'
    else:
        return 'late'


def fit(hist_sessions: dict, df_features: pd.DataFrame) -> dict:
    """
    Fit safety car probability model using historical Suzuka data.
    Returns sc_probability, sc_position_gain, sc_beneficiary_score per driver.
    """
    n_races = len(SC_HISTORY)
    n_sc = sum(1 for v in SC_HISTORY.values() if v['sc'])

    # ── 1. SC probability ─────────────────────────────────────
    lambda_sc = n_sc / n_races
    # Use the calibrated constant from utils (0.68) but anchor to historical base
    # The Poisson estimate is supplemented by the prior SC_PROBABILITY constant
    from utils import SC_PROBABILITY as SC_PROB_PRIOR
    sc_probability_raw = 1.0 - np.exp(-lambda_sc)
    # Blend: 50% historical Poisson + 50% prior constant
    sc_probability = 0.5 * sc_probability_raw + 0.5 * SC_PROB_PRIOR

    # ── 2. Lap distribution of SC deployment ─────────────────
    all_sc_laps = []
    for v in SC_HISTORY.values():
        if v['sc']:
            all_sc_laps.extend(v['laps'])

    bucket_counts = {'early': 0, 'mid': 0, 'late': 0}
    for lap in all_sc_laps:
        b = _bucket_lap(lap)
        bucket_counts[b] += 1

    total_sc_deployments = max(1, sum(bucket_counts.values()))
    bucket_probs = {b: bucket_counts[b] / total_sc_deployments
                    for b in bucket_counts}

    # Smooth probabilities (add-1 Laplace smoothing)
    for b in bucket_probs:
        bucket_probs[b] = (bucket_counts[b] + 1) / (total_sc_deployments + 3)

    # ── 3. Grid position impact model ────────────────────────
    # sc_gain[pos] = (11 - pos) * 0.4
    # Positive = improvement (mid-field drivers gain), negative = slight harm (leaders lose)
    sc_position_gain = {}
    for pos in range(1, 23):
        gain = (11 - pos) * 0.4
        # Clamp: leaders lose at most 1.0, backmarkers gain at most ~4.4
        gain = float(np.clip(gain, -1.0, 4.5))
        sc_position_gain[pos] = gain

    # Fine-tuning:
    # P1-P5: slight negative
    for pos in range(1, 6):
        sc_position_gain[pos] = -0.5 - (5 - pos) * 0.1

    # P6-P10: roughly neutral
    for pos in range(6, 11):
        sc_position_gain[pos] = (10 - pos) * 0.1

    # P11-P15: positive
    for pos in range(11, 16):
        sc_position_gain[pos] = 1.5 + (pos - 11) * 0.3

    # P16-P22: moderate positive
    for pos in range(16, 23):
        sc_position_gain[pos] = 1.0 + (pos - 16) * 0.15

    # ── 4. Verstappen special scenario (P11) ─────────────────
    verstappen_grid = 11
    sc_gain_verstappen = sc_position_gain[verstappen_grid]
    print(f"\n  Verstappen SC scenario: P{verstappen_grid} start, "
          f"expected SC gain = +{sc_gain_verstappen:.1f} positions")

    # Expected benefit considering SC probability
    expected_gain_verstappen = sc_gain_verstappen * sc_probability
    print(f"  (Expected gain accounting for SC prob {sc_probability:.0%}: "
          f"+{expected_gain_verstappen:.2f} positions)")

    # ── 5. Compute sc_beneficiary_score per driver ────────────
    sc_beneficiary_score = {}
    driver_grid = {}

    for pos, info in QUALIFYING_GRID_2026_JAPAN.items():
        d = info['driver']
        driver_grid[d] = pos

    for _, row in df_features.iterrows():
        d = row['driver']
        grid_pos = int(row.get('grid_position', 11))
        score = sc_position_gain.get(grid_pos, 0.0) * sc_probability
        sc_beneficiary_score[d] = float(score)

    # Write back to df_features
    for i, row in df_features.iterrows():
        d = row['driver']
        df_features.at[i, 'sc_beneficiary_score'] = sc_beneficiary_score.get(d, 0.0)

    print_progress(
        f"SC model: P(SC)={sc_probability:.1%} | "
        f"Early={bucket_probs['early']:.1%} Mid={bucket_probs['mid']:.1%} Late={bucket_probs['late']:.1%}"
    )

    return {
        'sc_probability': float(sc_probability),
        'sc_position_gain': sc_position_gain,
        'sc_beneficiary_score': sc_beneficiary_score,
        'bucket_probs': bucket_probs,
        'lambda_sc': float(lambda_sc),
        'n_races_analyzed': n_races,
        'n_sc_races': n_sc,
        'verstappen_sc_gain': float(sc_gain_verstappen),
        'all_sc_laps': all_sc_laps,
    }
