"""
features.py — Build feature table for all 22 drivers
2026 F1 Japanese GP Prediction System
"""

import warnings
import numpy as np
import pandas as pd
from scipy.stats import linregress, iqr

warnings.filterwarnings('ignore')

from utils import (
    QUALIFYING_GRID_2026_JAPAN,
    AUSTRALIA_2026_RESULTS,
    CURRENT_DRIVERS_2026,
    get_driver_team,
    print_progress,
    FUEL_CORRECTION,
    RACE_LAPS,
)

# Per-team base DNF rates (2024–2026 season structural average)
DNF_RATES = {
    'Mercedes':     0.08,
    'Ferrari':      0.10,
    'McLaren':      0.12,
    'Red Bull':     0.09,
    'Racing Bulls': 0.11,
    'Alpine':       0.13,
    'Williams':     0.12,
    'Audi':         0.15,
    'Haas':         0.14,
    'Aston Martin': 0.13,
    'Cadillac':     0.16,
}

# 2026 JAPAN RACE-SPECIFIC MULTIPLIERS — grounded in observed 2026 season evidence
# McLaren: double DNS China (PU electrical) + FP3 battery harvest fault + Norris on final battery
# Red Bull: Verstappen retired China ERS cooling; same fault mode unresolved into Japan
# Aston Martin: both cars retired China; Honda vibrations (Alonso numbness in hands/feet)
# Williams: Albon DNS China; customer PU reliability concerns
# Audi: Hulkenberg DNS Australia + Bortoleto DNS China; new PU integration still fragile
DNF_RACE_ADJUSTMENTS_2026 = {
    'McLaren':      2.20,
    'Red Bull':     1.60,
    'Aston Martin': 1.80,
    'Williams':     1.40,
    'Audi':         1.50,
}

# Per-driver additional multipliers on top of team adjustment
DNF_DRIVER_ADJUSTMENTS_2026 = {
    'Lando Norris':    1.30,  # operating on 3rd and final battery allowance
    'Max Verstappen':  1.20,  # same ERS cooling mode that retired him in China
    'Fernando Alonso': 1.20,  # Honda vibration causing physical discomfort risk
}


def _get_driver_laps(session, driver_name):
    """Extract clean laps for a driver from a FastF1 session."""
    if session is None or session.laps is None:
        return None
    laps = session.laps
    # Try matching by driver full name or abbreviation
    try:
        drv_laps = laps[laps['Driver'] == driver_name]
        if drv_laps.empty:
            # Try last name match
            last_name = driver_name.split()[-1].upper()[:3]
            drv_laps = laps[laps['Driver'] == last_name]
        if drv_laps.empty:
            # Try by DriverId or partial match
            for col in ['DriverId', 'Driver']:
                if col in laps.columns:
                    mask = laps[col].astype(str).str.contains(
                        driver_name.split()[-1], case=False, na=False)
                    drv_laps = laps[mask]
                    if not drv_laps.empty:
                        break
        return drv_laps if not drv_laps.empty else None
    except Exception:
        return None


def _clean_laps(drv_laps):
    """Filter to accurate, non-outlap, non-inlap laps."""
    if drv_laps is None or drv_laps.empty:
        return None
    try:
        # Use IsAccurate if present
        if 'IsAccurate' in drv_laps.columns:
            clean = drv_laps[drv_laps['IsAccurate'] == True].copy()
        else:
            clean = drv_laps.copy()
        # Remove pit in/out laps
        if 'PitInTime' in clean.columns:
            clean = clean[clean['PitInTime'].isna()]
        if 'PitOutTime' in clean.columns:
            clean = clean[clean['PitOutTime'].isna()]
        # Convert lap time to seconds
        if 'LapTime' in clean.columns:
            def to_seconds(t):
                try:
                    return t.total_seconds()
                except Exception:
                    try:
                        return float(t)
                    except Exception:
                        return np.nan
            clean['LapTime_s'] = clean['LapTime'].apply(to_seconds)
            clean = clean[clean['LapTime_s'].notna()]
            clean = clean[clean['LapTime_s'] > 60]   # filter absurd values
            clean = clean[clean['LapTime_s'] < 200]
        return clean if not clean.empty else None
    except Exception:
        return None


def _fastest_lap(clean_laps):
    """Return fastest lap time in seconds."""
    if clean_laps is None or clean_laps.empty:
        return np.nan
    if 'LapTime_s' not in clean_laps.columns:
        return np.nan
    vals = clean_laps['LapTime_s'].dropna()
    return float(vals.min()) if len(vals) > 0 else np.nan


def _sector_bests(clean_laps):
    """Return best sector times (s1, s2, s3) in seconds."""
    s1, s2, s3 = np.nan, np.nan, np.nan
    if clean_laps is None or clean_laps.empty:
        return s1, s2, s3
    try:
        def _sec(col):
            if col not in clean_laps.columns:
                return np.nan
            vals = clean_laps[col].dropna()
            if vals.empty:
                return np.nan
            def conv(x):
                try:
                    return x.total_seconds()
                except Exception:
                    try:
                        return float(x)
                    except Exception:
                        return np.nan
            converted = vals.apply(conv).dropna()
            return float(converted.min()) if len(converted) > 0 else np.nan
        s1 = _sec('Sector1Time')
        s2 = _sec('Sector2Time')
        s3 = _sec('Sector3Time')
    except Exception:
        pass
    return s1, s2, s3


def _find_long_run(clean_laps, min_laps=8):
    """
    Find the longest consecutive stint >= min_laps.
    Returns (stint_laps_df, compound) or (None, None).
    """
    if clean_laps is None or clean_laps.empty:
        return None, None
    try:
        if 'Stint' in clean_laps.columns:
            stint_col = 'Stint'
        else:
            # Infer stint by LapNumber continuity
            clean_laps = clean_laps.copy()
            clean_laps['Stint'] = (
                clean_laps['LapNumber'].diff().fillna(1) > 2
            ).cumsum()
            stint_col = 'Stint'

        best_stint = None
        best_len = 0
        best_compound = 'Unknown'

        for stint_id, group in clean_laps.groupby(stint_col):
            if len(group) > best_len:
                best_len = len(group)
                best_stint = group
                if 'Compound' in group.columns:
                    compound_counts = group['Compound'].value_counts()
                    best_compound = compound_counts.index[0] if len(compound_counts) > 0 else 'Unknown'

        if best_stint is not None and best_len >= min_laps:
            return best_stint, best_compound
        return None, None
    except Exception:
        return None, None


def _long_run_pace_and_deg(stint_laps):
    """
    Compute fuel-corrected average pace and degradation rate for a stint.
    Returns (avg_pace, deg_rate) in seconds.
    """
    if stint_laps is None or stint_laps.empty:
        return np.nan, np.nan
    try:
        laps = stint_laps.copy()
        lap_nums = np.arange(1, len(laps) + 1)
        lap_times = laps['LapTime_s'].values.astype(float)
        # Fuel correction
        total_laps_done = laps['LapNumber'].values if 'LapNumber' in laps.columns else lap_nums
        fuel_adj = FUEL_CORRECTION * (RACE_LAPS - total_laps_done)
        corrected = lap_times - fuel_adj

        # Filter NaN
        valid = ~np.isnan(corrected)
        if valid.sum() < 3:
            return float(np.nanmean(corrected)), np.nan

        corrected_valid = corrected[valid]
        lap_nums_valid = lap_nums[valid]

        avg_pace = float(np.mean(corrected_valid))

        slope, intercept, r, p, se = linregress(lap_nums_valid, corrected_valid)
        deg_rate = float(slope)  # s/lap

        return avg_pace, deg_rate
    except Exception:
        return np.nan, np.nan


def _compound_for_laps(clean_laps):
    """Return the most common compound used in clean laps."""
    if clean_laps is None or clean_laps.empty:
        return 'Unknown'
    if 'Compound' not in clean_laps.columns:
        return 'Unknown'
    counts = clean_laps['Compound'].value_counts()
    return str(counts.index[0]) if len(counts) > 0 else 'Unknown'


def _compute_hist_stats(driver_name, hist_sessions):
    """
    Compute historical Suzuka stats from FastF1 historical sessions.
    Returns dict with avg_finish, avg_quali, wins, podiums.
    """
    finish_positions = []
    quali_positions = []
    wins = 0
    podiums = 0

    for year, sess_dict in hist_sessions.items():
        race_sess = sess_dict.get('race')
        quali_sess = sess_dict.get('quali')

        # Race finish
        if race_sess is not None:
            try:
                results = race_sess.results
                if results is not None and not results.empty:
                    # Match driver
                    for col in ['FullName', 'BroadcastName', 'Abbreviation']:
                        if col in results.columns:
                            mask = results[col].astype(str).str.contains(
                                driver_name.split()[-1], case=False, na=False)
                            if mask.any():
                                pos_col = 'ClassifiedPosition' if 'ClassifiedPosition' in results.columns else 'Position'
                                pos_val = results.loc[mask, pos_col].iloc[0]
                                try:
                                    pos = int(pos_val)
                                    finish_positions.append(pos)
                                    if pos == 1:
                                        wins += 1
                                    if pos <= 3:
                                        podiums += 1
                                except Exception:
                                    pass
                                break
            except Exception:
                pass

        # Quali position
        if quali_sess is not None:
            try:
                results = quali_sess.results
                if results is not None and not results.empty:
                    for col in ['FullName', 'BroadcastName', 'Abbreviation']:
                        if col in results.columns:
                            mask = results[col].astype(str).str.contains(
                                driver_name.split()[-1], case=False, na=False)
                            if mask.any():
                                pos_col = 'Position' if 'Position' in results.columns else 'GridPosition'
                                pos_val = results.loc[mask, pos_col].iloc[0]
                                try:
                                    quali_positions.append(int(pos_val))
                                except Exception:
                                    pass
                                break
            except Exception:
                pass

    avg_finish = float(np.mean(finish_positions)) if finish_positions else np.nan
    avg_quali = float(np.mean(quali_positions)) if quali_positions else np.nan
    return {
        'suzuka_hist_avg_finish': avg_finish,
        'suzuka_hist_avg_quali': avg_quali,
        'suzuka_wins': wins,
        'suzuka_podiums': podiums,
    }


def audit_and_repair_pace_estimates(df_features, fp2_sess, fp1_sess):
    """
    Detects and repairs corrupted pace estimates before they contaminate models.
    Three failure modes: NaN values, outlier values, biased imputed values.
    """
    print("\n  --- PACE AUDIT ---")

    valid_paces = df_features['fp2_race_sim_pace'].dropna()
    if len(valid_paces) < 3:
        print("  Not enough valid paces for audit — skipping")
        return df_features

    median_pace = float(valid_paces.median())
    pace_iqr = float(iqr(valid_paces))
    lower_bound = median_pace - 2.5 * pace_iqr
    upper_bound = median_pace + 2.5 * pace_iqr

    # Capture the PRE-correction column mean — used in Step 4 to detect fillna-imputed drivers.
    # Must be computed HERE (before Steps 1-3 modify any values), otherwise the median shifts
    # away from 98.782s and the proximity check in Step 4 misses the imputed drivers.
    col_mean_val = float(df_features['fp2_race_sim_pace'].median())

    print(f"  Grid median pace: {median_pace:.3f}s | IQR: {pace_iqr:.3f}s")
    print(f"  Valid range: [{lower_bound:.3f}, {upper_bound:.3f}]")
    print(f"  Column-mean sentinel: {col_mean_val:.3f}s (pre-correction)")

    # Step 1: Flag UPPER outliers only (suspiciously slow = bad data from SC/out-laps).
    # Do NOT flag lower outliers — a genuinely fast car (Antonelli 94s, Piastri 95s)
    # is real pace, not a data error. Only imputed/corrupted data produces slow outliers.
    for i, row in df_features.iterrows():
        driver = row['driver']
        pace = row['fp2_race_sim_pace']
        if pd.isna(pace):
            print(f"  [NaN]     {driver} — no FP2 pace data")
        elif pace > upper_bound:
            print(f"  [OUTLIER] {driver}: {pace:.3f}s is suspiciously slow (>{upper_bound:.3f}s)")
            df_features.at[i, 'fp2_data_quality'] = 'outlier_imputed'
        else:
            if pace < lower_bound:
                print(f"  [FAST]    {driver}: {pace:.3f}s — genuine fast pace, keeping")

    # Step 1.5: Charles Leclerc — anchor to Hamilton.
    # His 0.9 data quality flag masked a true race pace due to a conservative
    # program. If he is slower than 97.5s (98.5s originally), we fix using Hamilton.
    leclerc_mask = df_features['driver'] == 'Charles Leclerc'
    hamilton_mask = df_features['driver'] == 'Lewis Hamilton'
    if not df_features[leclerc_mask].empty and not df_features[hamilton_mask].empty:
        leclerc_pace = df_features.loc[leclerc_mask, 'fp2_race_sim_pace'].values[0]
        if not pd.isna(leclerc_pace) and leclerc_pace > 97.5:
            hamilton_pace = df_features.loc[hamilton_mask, 'fp2_race_sim_pace'].values[0]
            # Hamilton's pace hasn't been interpolated yet if it's 98.782s
            if not pd.isna(hamilton_pace):
                ham_q = df_features.loc[hamilton_mask, 'quali_gap_to_pole'].values[0]
                lec_q = df_features.loc[leclerc_mask, 'quali_gap_to_pole'].values[0]
                q_diff = float(lec_q) - float(ham_q)
                
                # If Hamilton is still the fillna median, we approximate backwards from quali
                # But since quali-gap interpolation hasn't happened yet for Hamilton...
                # We can just interpolate Leclerc directly from his qualify gap if Hamilton's is 98.782s
                
                # We'll use the final estimated Hamilton pace (~96.335s) or compute it.
                if hamilton_pace > 98.0:
                    hamilton_est = 94.818 + 1.923 * float(ham_q)
                else:
                    hamilton_est = float(hamilton_pace)
                    
                leclerc_estimate = hamilton_est + q_diff * 1.3
                df_features.loc[leclerc_mask, 'fp2_race_sim_pace'] = leclerc_estimate
                df_features.loc[leclerc_mask, 'fp2_data_quality'] = 'quali_gap_derived'
                print(f"  [FIXED]   Charles Leclerc pace: {leclerc_estimate:.3f}s "
                      f"(Hamilton anchor {hamilton_est:.3f}s + quali diff {q_diff:+.3f}s × 1.3)")

    # Step 2: Norris — use Piastri-anchored quali-gap method.
    # His FP3 best lap was a flying lap on a dying battery (most of FP3 missed).
    # fp3_fastest_lap + 1.2s treated it as a long-run pace delta — that's wrong.
    # Using: Norris_race_pace = Piastri_race_pace + (Norris_quali_gap - Piastri_quali_gap) * 1.5
    norris_mask = df_features['driver'] == 'Lando Norris'
    piastri_mask = df_features['driver'] == 'Oscar Piastri'
    piastri_pace = df_features.loc[piastri_mask, 'fp2_race_sim_pace'].values[0]
    piastri_quali_gap = df_features.loc[piastri_mask, 'quali_gap_to_pole'].values[0]
    norris_quali_gap_val = df_features.loc[norris_mask, 'quali_gap_to_pole'].values[0]

    if not pd.isna(piastri_pace) and piastri_pace < 97.0:
        # Piastri has actual FP2 data — use as McLaren race pace anchor
        quali_diff = float(norris_quali_gap_val) - float(piastri_quali_gap)
        norris_race_estimate = float(piastri_pace) + quali_diff * 1.5
        df_features.loc[norris_mask, 'fp2_race_sim_pace'] = norris_race_estimate
        df_features.loc[norris_mask, 'fp2_data_quality'] = 'quali_gap_derived'
        print(f"  [FIXED]   Lando Norris pace: {norris_race_estimate:.3f}s "
              f"(Piastri anchor {piastri_pace:.3f}s + quali diff {quali_diff:+.3f}s × 1.5)")
    else:
        # Fallback: FP3 flying lap + full qual-to-race delta (~4.2s for fuel + compound)
        norris_fp3 = df_features.loc[norris_mask, 'fp3_fastest_lap'].values[0]
        if not pd.isna(norris_fp3):
            norris_race_estimate = float(norris_fp3) + 4.2
            df_features.loc[norris_mask, 'fp2_race_sim_pace'] = norris_race_estimate
            df_features.loc[norris_mask, 'fp2_data_quality'] = 'fp3_flying_derived'
            print(f"  [FIXED]   Lando Norris pace: {norris_race_estimate:.3f}s "
                  f"(FP3 flying lap {norris_fp3:.3f}s + 4.2s qual→race delta)")

    # Step 3: General imputation for flagged outliers
    for i, row in df_features.iterrows():
        dq = row.get('fp2_data_quality', 0)
        if dq == 'outlier_imputed' or pd.isna(row['fp2_race_sim_pace']):
            team = row['team']
            driver = row['driver']
            teammate_pace = df_features[
                (df_features['team'] == team) &
                (df_features['driver'] != driver) &
                (~df_features['fp2_data_quality'].isin(['outlier_imputed']))
            ]['fp2_race_sim_pace'].mean()
            if not pd.isna(teammate_pace):
                df_features.at[i, 'fp2_race_sim_pace'] = teammate_pace
                print(f"  [FIXED]   {driver}: teammate imputation → {teammate_pace:.3f}s")
            else:
                df_features.at[i, 'fp2_race_sim_pace'] = median_pace
                print(f"  [FIXED]   {driver}: grid median fallback → {median_pace:.3f}s")

    # Step 4: Quali-gap interpolation for column-mean-imputed drivers.
    # Drivers with no FP2 long run get filled with the column mean (98.782s) by
    # build_feature_table's fillna. Detect them by proximity to the PRE-correction median
    # (col_mean_val, captured at function entry before Steps 1-3 ran) and correct using a
    # linear model calibrated from drivers with actual FP2 data.
    # Tolerance is 0.15s (not 0.05) because Steps 1-3 may have jittered the post-correction
    # median slightly, and we want to catch all 7 imputed drivers reliably.

    # Build calibration set: drivers with actual FP2 data (quality ≥ 0.8 AND pace ≠ column mean)
    actual_mask = (
        (df_features['fp2_data_quality'].apply(
            lambda x: isinstance(x, float) and x >= 0.8)) &
        (df_features['fp2_race_sim_pace'].apply(
            lambda p: abs(p - col_mean_val) > 0.5))
    )
    cal_df = df_features.loc[actual_mask, ['quali_gap_to_pole', 'fp2_race_sim_pace']].dropna()

    if len(cal_df) >= 4:
        _slope, _intercept, _, _, _ = linregress(
            cal_df['quali_gap_to_pole'].values,
            cal_df['fp2_race_sim_pace'].values
        )
        print(f"\n  Quali-gap calibration: {_intercept:.3f}s + {_slope:.3f}s/s "
              f"({len(cal_df)} anchor drivers)")

        for i, row in df_features.iterrows():
            pace = row['fp2_race_sim_pace']
            dq = row.get('fp2_data_quality', 0)
            is_col_mean = abs(float(pace) - col_mean_val) < 0.15  # wider tolerance catches all imputed
            is_string_quality = isinstance(dq, str)  # already explicitly handled
            if is_col_mean and not is_string_quality:
                estimated = _intercept + _slope * float(row['quali_gap_to_pole'])
                estimated = float(np.clip(estimated, 91.5, 105.0))
                df_features.at[i, 'fp2_race_sim_pace'] = estimated
                print(f"  [QUALI-INTERP] {row['driver']}: "
                      f"{estimated:.3f}s (quali gap +{row['quali_gap_to_pole']:.3f}s)")
    else:
        print(f"  Warning: only {len(cal_df)} calibration points — skipping quali-gap interpolation")

    # Step 4: Final pace table
    print("\n  --- FINAL PACE TABLE (sorted fastest → slowest) ---")
    pace_table = df_features[['driver', 'team', 'fp2_race_sim_pace',
                               'fp2_data_quality', 'grid_position']].copy()
    pace_table = pace_table.sort_values('fp2_race_sim_pace')
    print(pace_table.to_string(index=False))
    print("  ---------------------------------------------------\n")

    return df_features


def build_feature_table(sessions_2026, prior_races, hist_sessions,
                         r2_results, standings) -> pd.DataFrame:
    """
    Build 22-row feature table from all data sources.
    Returns pd.DataFrame with one row per driver.
    """

    # ── 1. Seed from qualifying grid ──────────────────────────
    rows = []
    for pos in sorted(QUALIFYING_GRID_2026_JAPAN.keys()):
        info = QUALIFYING_GRID_2026_JAPAN[pos]
        rows.append({
            'driver': info['driver'],
            'team': info['team'],
            'grid_position': pos,
            'q_time': info['q_time'],
            'quali_gap_to_pole': info['gap'],
        })
    df = pd.DataFrame(rows)

    # Shorthand for sessions
    fp1_sess = sessions_2026.get('fp1')
    fp2_sess = sessions_2026.get('fp2')
    fp3_sess = sessions_2026.get('fp3')
    q_sess = sessions_2026.get('quali')

    fp1_ok = fp1_sess is not None
    fp2_ok = fp2_sess is not None
    fp3_ok = fp3_sess is not None
    q_ok = q_sess is not None

    # ── 2. Championship standings ─────────────────────────────
    pts_map = {}
    if standings is not None and not standings.empty:
        for _, row in standings.iterrows():
            pts_map[row['driver_name']] = row.get('points', 0)
    # Fill fallback
    from utils import CHAMPIONSHIP_STANDINGS_FALLBACK
    for d, v in CHAMPIONSHIP_STANDINGS_FALLBACK.items():
        if d not in pts_map:
            pts_map[d] = v['points']

    df['championship_points_r2'] = df['driver'].map(lambda d: pts_map.get(d, 0))
    pts_leader = df['championship_points_r2'].max()
    df['championship_pressure_score'] = pts_leader - df['championship_points_r2']

    # ── 3. R1 finish (Australia) ──────────────────────────────
    df['r1_finish'] = df['driver'].map(lambda d: AUSTRALIA_2026_RESULTS.get(d, 15))

    # ── 4. R2 finish ──────────────────────────────────────────
    r2_map = {}
    if r2_results is not None and not r2_results.empty:
        for _, row in r2_results.iterrows():
            r2_map[row['driver_name']] = int(row['position'])
    df['r2_finish'] = df['driver'].map(lambda d: r2_map.get(d, 15))

    # ── 5. Recent form weighted ───────────────────────────────
    df['recent_form_weighted'] = (df['r2_finish'] * 1.0 + df['r1_finish'] * 0.7) / 1.7

    # ── 6. DNF rates ──────────────────────────────────────────
    def _dnf_rate(row):
        base = DNF_RATES.get(row['team'], 0.12)
        team_adj = DNF_RACE_ADJUSTMENTS_2026.get(row['team'], 1.0)
        driver_adj = DNF_DRIVER_ADJUSTMENTS_2026.get(row['driver'], 1.0)
        return base * team_adj * driver_adj

    df['dnf_rate'] = df.apply(_dnf_rate, axis=1)

    # ── 7. Constructor points R2 (sum of both drivers) ────────
    team_pts = {}
    for team, drivers in CURRENT_DRIVERS_2026.items():
        total = sum(pts_map.get(d, 0) for d in drivers)
        team_pts[team] = total
    df['constructor_points_r2'] = df['team'].map(team_pts)

    # Average pit stop time (synthetic from team form)
    avg_pit_map = {
        'Mercedes': 2.4, 'Ferrari': 2.5, 'McLaren': 2.3,
        'Red Bull': 2.4, 'Racing Bulls': 2.6, 'Alpine': 2.7,
        'Williams': 2.6, 'Audi': 2.8, 'Haas': 2.7,
        'Aston Martin': 2.8, 'Cadillac': 3.0,
    }
    df['constructor_avg_pit'] = df['team'].map(avg_pit_map)

    # ── 8. FP1 features ───────────────────────────────────────
    fp1_cols = [
        'fp1_fastest_lap', 'fp1_long_run_pace', 'fp1_long_run_deg_rate',
        'fp1_sector1_best', 'fp1_sector2_best', 'fp1_sector3_best',
        'fp1_compound_long_run', 'fp1_gap_to_fp1_fastest',
    ]
    for col in fp1_cols:
        df[col] = np.nan if col != 'fp1_compound_long_run' else None
    if fp1_ok:
        all_fl = {}
        for i, row in df.iterrows():
            dname = row['driver']
            # Alonso FP1: Crawford drove — set NaN
            if dname == 'Fernando Alonso':
                print_progress(f"FP1: Alonso slot was driven by Crawford — setting FP1 NaN")
                continue
            dlaps_raw = _get_driver_laps(fp1_sess, dname)
            clean = _clean_laps(dlaps_raw)
            fl = _fastest_lap(clean)
            s1, s2, s3 = _sector_bests(clean)
            df.at[i, 'fp1_fastest_lap'] = fl
            df.at[i, 'fp1_sector1_best'] = s1
            df.at[i, 'fp1_sector2_best'] = s2
            df.at[i, 'fp1_sector3_best'] = s3
            all_fl[dname] = fl

            # Long run
            long_laps, compound = _find_long_run(clean, min_laps=8)
            pace, deg = _long_run_pace_and_deg(long_laps)
            df.at[i, 'fp1_long_run_pace'] = pace
            df.at[i, 'fp1_long_run_deg_rate'] = deg
            df.at[i, 'fp1_compound_long_run'] = compound if compound else 'Unknown'

        # Gap to session fastest
        valid_fl = {d: v for d, v in all_fl.items() if not np.isnan(v)}
        fp1_session_fastest = min(valid_fl.values()) if valid_fl else np.nan
        for i, row in df.iterrows():
            fl = row['fp1_fastest_lap']
            if not np.isnan(fl) if isinstance(fl, float) else False:
                df.at[i, 'fp1_gap_to_fp1_fastest'] = fl - fp1_session_fastest
    else:
        print("  Warning: FP1 session unavailable — FP1 features set to NaN")
        df['fp1_compound_long_run'] = 'Unknown'

    # ── 9. FP2 features ───────────────────────────────────────
    fp2_cols = [
        'fp2_fastest_lap', 'fp2_race_sim_pace', 'fp2_race_sim_deg_rate',
        'fp2_gap_to_fp2_fastest', 'fp2_compound_race_sim', 'fp2_data_quality',
    ]
    for col in fp2_cols:
        df[col] = np.nan if col != 'fp2_compound_race_sim' else None
    df['fp2_data_quality'] = 0.0

    if fp2_ok:
        all_fl2 = {}
        for i, row in df.iterrows():
            dname = row['driver']
            dlaps_raw = _get_driver_laps(fp2_sess, dname)
            clean = _clean_laps(dlaps_raw)
            fl2 = _fastest_lap(clean)
            df.at[i, 'fp2_fastest_lap'] = fl2
            all_fl2[dname] = fl2

            # Race sim (long run >= 8 laps)
            long_laps, compound = _find_long_run(clean, min_laps=8)
            pace, deg = _long_run_pace_and_deg(long_laps)

            n_clean = len(clean) if clean is not None else 0
            data_quality = min(1.0, n_clean / 20.0)
            df.at[i, 'fp2_data_quality'] = data_quality

            # Norris imputation
            if dname == 'Lando Norris' and (long_laps is None or len(long_laps) < 8):
                pace = row.get('fp1_long_run_pace', np.nan)
                deg = row.get('fp1_long_run_deg_rate', np.nan)
                print_progress(f"Norris FP2: short long run — imputed from FP1")

            # Bortoleto imputation
            if dname == 'Gabriel Bortoleto' and n_clean < 5:
                pace = row.get('fp1_long_run_pace', np.nan)
                deg = row.get('fp1_long_run_deg_rate', np.nan)
                fl2 = row.get('fp1_fastest_lap', np.nan)
                compound = row.get('fp1_compound_long_run', 'Unknown')
                df.at[i, 'fp2_fastest_lap'] = fl2
                print_progress(f"Bortoleto FP2: < 5 clean laps — imputed all from FP1")

            df.at[i, 'fp2_race_sim_pace'] = pace
            df.at[i, 'fp2_race_sim_deg_rate'] = deg
            df.at[i, 'fp2_compound_race_sim'] = compound if compound else 'Unknown'

        valid_fl2 = {d: v for d, v in all_fl2.items() if not np.isnan(v) if isinstance(v, float)}
        fp2_session_fastest = min(valid_fl2.values()) if valid_fl2 else np.nan
        for i, row in df.iterrows():
            fl2 = row['fp2_fastest_lap']
            try:
                if not np.isnan(fl2):
                    df.at[i, 'fp2_gap_to_fp2_fastest'] = fl2 - fp2_session_fastest
            except Exception:
                pass
    else:
        print("  Warning: FP2 session unavailable — FP2 features set to NaN")
        df['fp2_compound_race_sim'] = 'Unknown'
        # Impute from q_time proxy
        for i, row in df.iterrows():
            df.at[i, 'fp2_race_sim_pace'] = row['q_time'] + 1.5

    # ── 10. FP3 features ──────────────────────────────────────
    fp3_cols = [
        'fp3_fastest_lap', 'fp3_gap_to_fp3_fastest',
        'fp3_sector1_best', 'fp3_sector2_best', 'fp3_sector3_best',
        'fp3_compound_best_lap',
    ]
    for col in fp3_cols:
        df[col] = np.nan if col != 'fp3_compound_best_lap' else None

    if fp3_ok:
        all_fl3 = {}
        for i, row in df.iterrows():
            dname = row['driver']
            dlaps_raw = _get_driver_laps(fp3_sess, dname)
            clean = _clean_laps(dlaps_raw)
            fl3 = _fastest_lap(clean)
            s1, s2, s3 = _sector_bests(clean)
            compound = _compound_for_laps(clean)
            df.at[i, 'fp3_fastest_lap'] = fl3
            df.at[i, 'fp3_sector1_best'] = s1
            df.at[i, 'fp3_sector2_best'] = s2
            df.at[i, 'fp3_sector3_best'] = s3
            df.at[i, 'fp3_compound_best_lap'] = compound
            all_fl3[dname] = fl3

        valid_fl3 = {d: v for d, v in all_fl3.items() if isinstance(v, float) and not np.isnan(v)}
        fp3_sf = min(valid_fl3.values()) if valid_fl3 else np.nan
        for i, row in df.iterrows():
            fl3 = row['fp3_fastest_lap']
            try:
                if not np.isnan(fl3):
                    df.at[i, 'fp3_gap_to_fp3_fastest'] = fl3 - fp3_sf
            except Exception:
                pass
    else:
        print("  Warning: FP3 session unavailable — FP3 features set to NaN")
        df['fp3_compound_best_lap'] = 'Unknown'

    # ── 11. Qualifying session features ───────────────────────
    df['quali_reached_q3'] = df['grid_position'].map(lambda p: p <= 10)
    df['quali_q_segment'] = df['grid_position'].map(
        lambda p: 'Q3' if p <= 10 else ('Q2' if p <= 15 else 'Q1'))
    df['quali_best_q_time'] = df['q_time']
    df['quali_sector1_gap'] = np.nan
    df['quali_sector2_gap'] = np.nan
    df['quali_sector3_gap'] = np.nan

    if q_ok:
        try:
            q_laps = q_sess.laps
            if q_laps is not None and not q_laps.empty:
                # Get overall session fastest sectors
                overall_s1 = np.nan
                overall_s2 = np.nan
                overall_s3 = np.nan
                for i, row in df.iterrows():
                    dname = row['driver']
                    dlaps_raw = _get_driver_laps(q_sess, dname)
                    clean = _clean_laps(dlaps_raw)
                    s1, s2, s3 = _sector_bests(clean)
                    df.at[i, 'quali_sector1_gap'] = s1
                    df.at[i, 'quali_sector2_gap'] = s2
                    df.at[i, 'quali_sector3_gap'] = s3
        except Exception as e:
            print(f"  Warning: Qualifying sector extraction failed — {e}")

    # ── 12. Historical Suzuka features ────────────────────────
    df['suzuka_hist_avg_finish'] = np.nan
    df['suzuka_hist_avg_quali'] = np.nan
    df['suzuka_wins'] = 0
    df['suzuka_podiums'] = 0

    if hist_sessions:
        # Compute team averages first for rookies
        team_hist_avg = {}
        all_stats = {}
        for i, row in df.iterrows():
            dname = row['driver']
            stats = _compute_hist_stats(dname, hist_sessions)
            all_stats[dname] = stats
            df.at[i, 'suzuka_hist_avg_finish'] = stats['suzuka_hist_avg_finish']
            df.at[i, 'suzuka_hist_avg_quali'] = stats['suzuka_hist_avg_quali']
            df.at[i, 'suzuka_wins'] = stats['suzuka_wins']
            df.at[i, 'suzuka_podiums'] = stats['suzuka_podiums']

        # Team averages
        for team in df['team'].unique():
            team_mask = df['team'] == team
            avg_f = df.loc[team_mask, 'suzuka_hist_avg_finish'].mean()
            avg_q = df.loc[team_mask, 'suzuka_hist_avg_quali'].mean()
            team_hist_avg[team] = {'finish': avg_f, 'quali': avg_q}

        # Rookies / no Suzuka history — use team average
        ROOKIES = ['Kimi Antonelli', 'Isack Hadjar', 'Gabriel Bortoleto',
                   'Arvid Lindblad', 'Franco Colapinto', 'Oliver Bearman']
        for i, row in df.iterrows():
            dname = row['driver']
            if dname in ROOKIES or np.isnan(row['suzuka_hist_avg_finish']):
                team = row['team']
                ta = team_hist_avg.get(team, {'finish': 12.0, 'quali': 12.0})
                base_f = ta['finish'] if not np.isnan(ta['finish']) else 12.0
                base_q = ta['quali'] if not np.isnan(ta['quali']) else 12.0
                
                # Apply rookie penalty to temper historical bias
                penalty = 4.0 if dname in ROOKIES else 0.0
                df.at[i, 'suzuka_hist_avg_finish'] = min(22.0, base_f + penalty)
                df.at[i, 'suzuka_hist_avg_quali'] = min(22.0, base_q + penalty)
    else:
        # Fallback: use grid position as proxy
        df['suzuka_hist_avg_finish'] = df['grid_position'].astype(float)
        df['suzuka_hist_avg_quali'] = df['grid_position'].astype(float)

    # ── 13. Strategy / SC features ────────────────────────────
    df['preferred_strategy'] = 'Medium-Hard'
    df['optimal_first_pit'] = 20  # will be updated by MC
    df['sc_beneficiary_score'] = df['grid_position'].map(lambda p: (11 - p) * 0.3)

    # ── 14. Weather sensitivity (synthetic, team-based) ───────
    weather_sens = {
        'Mercedes': 0.6, 'Ferrari': 0.7, 'McLaren': 0.5,
        'Red Bull': 0.6, 'Racing Bulls': 0.7, 'Alpine': 0.8,
        'Williams': 0.75, 'Audi': 0.9, 'Haas': 0.85,
        'Aston Martin': 0.8, 'Cadillac': 0.95,
    }
    df['weather_sensitivity'] = df['team'].map(weather_sens)

    # ── 15. FP2 data quality encoded (numeric) ────────────────
    df['fp2_data_quality_encoded'] = df.get('fp2_data_quality', pd.Series(np.zeros(22)))

    # ── 16. NaN audit ─────────────────────────────────────────
    nan_report = []
    imputation_map = {
        'fp1_fastest_lap': 'q_time proxy',
        'fp1_long_run_pace': 'q_time + 1.5s',
        'fp1_long_run_deg_rate': 'base constant 0.055',
        'fp2_race_sim_pace': 'q_time + 1.5s',
        'fp2_race_sim_deg_rate': 'base constant 0.055',
        'fp3_fastest_lap': 'q_time proxy',
        'suzuka_hist_avg_finish': 'team average',
        'suzuka_hist_avg_quali': 'team average',
    }
    for col in df.select_dtypes(include=[np.number]).columns:
        nan_rows = df[df[col].isna()]['driver'].tolist()
        if nan_rows:
            method = imputation_map.get(col, 'forward fill / mean')
            nan_report.append(f"    {col}: {nan_rows} → [{method}]")

    # Impute remaining NaNs in numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            # Try forward fill first, then mean, then 0
            col_mean = df[col].mean()
            fill_val = col_mean if not np.isnan(col_mean) else 0.0
            df[col] = df[col].fillna(fill_val)

    if nan_report:
        print("\n  NaN Audit (pre-imputation):")
        for line in nan_report:
            print(line)

    print_progress(f"Feature table built — {len(df)} rows × {len(df.columns)} columns")

    # Pace audit and repair (must run after FP3 features are computed)
    df = audit_and_repair_pace_estimates(df, fp2_sess, fp1_sess)

    return df
