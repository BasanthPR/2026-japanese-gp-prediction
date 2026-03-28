"""
model_tyre.py — Tyre degradation model for Suzuka 2026
2026 F1 Japanese GP Prediction System
"""

import warnings
import numpy as np
import pandas as pd
from scipy.stats import linregress

warnings.filterwarnings('ignore')

from utils import (
    SOFT_DEG_BASE, MEDIUM_DEG_BASE, HARD_DEG_BASE,
    FUEL_CORRECTION, RACE_LAPS, print_progress,
)


def _extract_stint_data(race_session):
    """
    Extract (compound, stint_age, corrected_lap_time) tuples from a race session.
    Returns list of dicts.
    """
    if race_session is None:
        return []

    records = []
    try:
        laps = race_session.laps
        if laps is None or laps.empty:
            return records

        # Filter accurate laps
        if 'IsAccurate' in laps.columns:
            laps = laps[laps['IsAccurate'] == True].copy()

        # Remove pit in/out laps
        if 'PitInTime' in laps.columns:
            laps = laps[laps['PitInTime'].isna()]
        if 'PitOutTime' in laps.columns:
            laps = laps[laps['PitOutTime'].isna()]

        # Convert lap time to seconds
        def to_seconds(t):
            try:
                return float(t.total_seconds())
            except Exception:
                try:
                    return float(t)
                except Exception:
                    return np.nan

        laps = laps.copy()
        if 'LapTime' in laps.columns:
            laps['LapTime_s'] = laps['LapTime'].apply(to_seconds)
        else:
            return records

        laps = laps[laps['LapTime_s'].notna()]
        laps = laps[(laps['LapTime_s'] > 60) & (laps['LapTime_s'] < 200)]

        # Remove SC laps — times significantly slower than median
        lap_median = laps['LapTime_s'].median()
        laps = laps[laps['LapTime_s'] < lap_median + 15]

        # Group by driver and stint
        stint_col = 'Stint' if 'Stint' in laps.columns else None
        if stint_col is None:
            # Infer stints by consecutive lap numbers per driver
            laps = laps.copy()
            laps['_stint'] = 0
            for drv, grp in laps.groupby('Driver'):
                lap_nums = grp['LapNumber'].values if 'LapNumber' in grp.columns else np.arange(len(grp))
                stint = 0
                prev = -999
                stints = []
                for ln in lap_nums:
                    if ln - prev > 3:
                        stint += 1
                    stints.append(stint)
                    prev = ln
                laps.loc[grp.index, '_stint'] = stints
            stint_col = '_stint'

        compound_col = 'Compound' if 'Compound' in laps.columns else None
        driver_col = 'Driver' if 'Driver' in laps.columns else None

        for (drv, stint), group in laps.groupby([driver_col, stint_col]):
            if len(group) < 4:
                continue
            group = group.sort_values('LapNumber' if 'LapNumber' in group.columns else group.index.name)
            lap_nums_race = group['LapNumber'].values if 'LapNumber' in group.columns else np.arange(len(group)) + 1
            lap_times = group['LapTime_s'].values.astype(float)

            # Fuel correction
            fuel_adj = FUEL_CORRECTION * (RACE_LAPS - lap_nums_race)
            corrected = lap_times - fuel_adj

            # Stint age (position within stint)
            stint_ages = np.arange(1, len(corrected) + 1)

            compound = 'Unknown'
            if compound_col:
                counts = group[compound_col].value_counts()
                if len(counts) > 0:
                    compound = str(counts.index[0]).capitalize()

            # Normalize compound names
            if compound.lower() in ['s', 'soft']:
                compound = 'Soft'
            elif compound.lower() in ['m', 'medium']:
                compound = 'Medium'
            elif compound.lower() in ['h', 'hard']:
                compound = 'Hard'
            else:
                compound = 'Medium'

            for age, ct in zip(stint_ages, corrected):
                if not np.isnan(ct):
                    records.append({
                        'compound': compound,
                        'stint_age': float(age),
                        'corrected_lap_time': float(ct),
                    })

    except Exception as e:
        print(f"  Warning: Failed to extract stint data — {e}")

    return records


def _fit_compound(data_points, compound_name, base_slope):
    """
    Fit linear + quadratic degradation model for a compound.
    Returns dict with slope, quadratic, sigma, cliff_lap.
    """
    if len(data_points) < 8:
        # Use fallback constants
        return {
            'slope': base_slope,
            'quadratic': 0.0,
            'sigma': base_slope * 0.3,
            'cliff_lap': None,
        }

    ages = np.array([p['stint_age'] for p in data_points])
    times = np.array([p['corrected_lap_time'] for p in data_points])

    # Remove outliers (IQR)
    q25, q75 = np.percentile(times, 25), np.percentile(times, 75)
    iqr = q75 - q25
    mask = (times >= q25 - 2.5 * iqr) & (times <= q75 + 2.5 * iqr)
    ages = ages[mask]
    times = times[mask]

    if len(ages) < 6:
        return {
            'slope': base_slope,
            'quadratic': 0.0,
            'sigma': base_slope * 0.3,
            'cliff_lap': None,
        }

    # Linear fit
    slope, intercept, r_value, p_value, std_err = linregress(ages, times)
    residuals_linear = times - (slope * ages + intercept)
    sigma_linear = float(np.std(residuals_linear))

    # Quadratic fit
    coeffs = np.polyfit(ages, times, 2)
    quad_coef = float(coeffs[0])
    linear_coef = float(coeffs[1])
    quadratic_intercept = float(coeffs[2])

    # Check if quadratic term is significant (p < 0.05)
    # Use F-test approximation
    residuals_quad = times - np.polyval(coeffs, ages)
    ss_res_lin = np.sum(residuals_linear ** 2)
    ss_res_quad = np.sum(residuals_quad ** 2)
    n = len(ages)
    if ss_res_lin > 0 and n > 3:
        F = ((ss_res_lin - ss_res_quad) / 1) / (ss_res_quad / (n - 3))
        # p-value approximation using F-distribution
        from scipy import stats as scipy_stats
        p_quad = 1 - scipy_stats.f.cdf(F, 1, n - 3)
    else:
        p_quad = 1.0

    use_quadratic = (p_quad < 0.05) and (quad_coef > 0)

    if use_quadratic:
        final_slope = linear_coef
        final_quad = quad_coef
        sigma = float(np.std(residuals_quad))
    else:
        final_slope = float(slope)
        final_quad = 0.0
        sigma = sigma_linear

    # Cliff lap: where quadratic degradation exceeds 1.5x linear rate
    cliff_lap = None
    if use_quadratic and final_quad > 0:
        # Solve: final_quad * t^2 + final_slope * t = 1.5 * final_slope * t
        # => final_quad * t = 0.5 * final_slope
        if final_slope > 0:
            cliff_t = 0.5 * final_slope / final_quad
            cliff_lap = int(max(5, min(40, cliff_t)))

    return {
        'slope': float(final_slope),
        'quadratic': float(final_quad),
        'sigma': float(sigma),
        'cliff_lap': cliff_lap,
    }


def fit(hist_sessions: dict, df_features: pd.DataFrame) -> dict:
    """
    Fit tyre degradation model from historical Suzuka data + weekend calibration.
    Returns dict with 'degradation_curves': {compound: {slope, quadratic, sigma, cliff_lap}}.
    """

    # ── 1. Extract stint data from historical sessions ────────
    all_records = []
    if hist_sessions:
        for year, sess_dict in hist_sessions.items():
            if year < 2021:  # Use 2021–2024 per spec
                continue
            race_sess = sess_dict.get('race')
            recs = _extract_stint_data(race_sess)
            all_records.extend(recs)

    # Organize by compound
    compound_data = {'Soft': [], 'Medium': [], 'Hard': []}
    for rec in all_records:
        c = rec['compound']
        if c in compound_data:
            compound_data[c].append(rec)

    # ── 2. Fit degradation curves ─────────────────────────────
    deg_curves = {
        'Soft':   _fit_compound(compound_data['Soft'],   'Soft',   SOFT_DEG_BASE),
        'Medium': _fit_compound(compound_data['Medium'], 'Medium', MEDIUM_DEG_BASE),
        'Hard':   _fit_compound(compound_data['Hard'],   'Hard',   HARD_DEG_BASE),
    }

    # ── 3. Weekend calibration (Bayesian update) ──────────────
    # Extract observed deg rates from FP sessions
    fp1_degs = df_features['fp1_long_run_deg_rate'].dropna().values
    fp2_degs = df_features['fp2_race_sim_deg_rate'].dropna().values
    all_obs_degs = np.concatenate([fp1_degs, fp2_degs])
    all_obs_degs = all_obs_degs[~np.isnan(all_obs_degs)]

    prior_var = 0.04 ** 2
    obs_var = 0.03 ** 2

    if len(all_obs_degs) >= 3:
        obs_deg_mean = float(np.mean(all_obs_degs))
        for compound in ['Soft', 'Medium', 'Hard']:
            prior_mu = deg_curves[compound]['slope']
            # Bayesian update
            posterior_mu = (
                (prior_mu / prior_var + obs_deg_mean / obs_var)
                / (1.0 / prior_var + 1.0 / obs_var)
            )
            # Compound-specific scaling
            if compound == 'Soft':
                scale = SOFT_DEG_BASE / MEDIUM_DEG_BASE
            elif compound == 'Hard':
                scale = HARD_DEG_BASE / MEDIUM_DEG_BASE
            else:
                scale = 1.0
            deg_curves[compound]['slope'] = float(posterior_mu * scale)
    else:
        print("  Warning: Not enough weekend deg rate observations — keeping historical priors")

    # ── 4. Ensure Soft > Medium > Hard ordering ───────────────
    soft_slope = deg_curves['Soft']['slope']
    medium_slope = deg_curves['Medium']['slope']
    hard_slope = deg_curves['Hard']['slope']

    if not (soft_slope > medium_slope > hard_slope):
        deg_curves['Soft']['slope'] = max(soft_slope, SOFT_DEG_BASE)
        deg_curves['Medium']['slope'] = max(medium_slope, MEDIUM_DEG_BASE)
        deg_curves['Hard']['slope'] = max(hard_slope, HARD_DEG_BASE)
        # Re-enforce ordering
        if deg_curves['Medium']['slope'] >= deg_curves['Soft']['slope']:
            deg_curves['Soft']['slope'] = deg_curves['Medium']['slope'] * 1.8
        if deg_curves['Hard']['slope'] >= deg_curves['Medium']['slope']:
            deg_curves['Medium']['slope'] = deg_curves['Hard']['slope'] * 1.9

    # ── 5. 2026 Suzuka graining adjustment (new asphalt entire circuit) ──
    # Full resurfacing of sectors 2 & 3 for 2026 = low grip fresh asphalt.
    # Graining mechanism: front-axle led, starts aggressively, then plateaus
    # once the surface rubbers in (typically lap 12–15).
    # Model: inflate Soft slope by 1.35x to capture early-stint graining burst.
    # Set cliff_lap = 12 so the MC simulator knows to warn about early degradation.
    # This is the critical strategic variable: Soft starters risk pitting laps 12–16
    # rather than the expected 20–23, which compresses the pit window.
    GRAINING_MULTIPLIER_SOFT_2026 = 1.35
    GRAINING_CLIFF_LAP_SOFT = 12

    deg_curves['Soft']['slope'] = deg_curves['Soft']['slope'] * GRAINING_MULTIPLIER_SOFT_2026
    if deg_curves['Soft']['cliff_lap'] is None or deg_curves['Soft']['cliff_lap'] > GRAINING_CLIFF_LAP_SOFT:
        deg_curves['Soft']['cliff_lap'] = GRAINING_CLIFF_LAP_SOFT

    soft_ms = deg_curves['Soft']['slope'] * 1000
    medium_ms = deg_curves['Medium']['slope'] * 1000
    hard_ms = deg_curves['Hard']['slope'] * 1000

    print_progress(
        f"Tyre model calibrated — Soft: {soft_ms:.0f}ms/lap (+35% graining adj, cliff=L12), "
        f"Medium: {medium_ms:.0f}ms/lap, Hard: {hard_ms:.0f}ms/lap"
    )

    return {
        'degradation_curves': deg_curves,
        'compound_data_counts': {c: len(compound_data[c]) for c in compound_data},
    }
