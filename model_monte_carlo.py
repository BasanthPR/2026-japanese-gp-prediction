"""
model_monte_carlo.py — Monte Carlo race simulator (50,000 simulations)
2026 F1 Japanese GP Prediction System
"""

import time
import warnings
import numpy as np
from collections import Counter

warnings.filterwarnings('ignore')

from utils import (
    RACE_LAPS, PIT_LOSS_TIME, FUEL_CORRECTION,
    SC_PROBABILITY, OVERTAKE_PROB_2026,
    MC_SIMULATIONS, RANDOM_SEED, F1_POINTS_TABLE,
    print_progress,
)


def _validate_mc_outputs(win_probs: dict, df_features, drivers: list) -> list:
    """
    Applies domain knowledge checks to MC win probabilities.
    Flags violations of F1 physics without modifying probabilities.
    """
    import pandas as pd
    print("\n  --- MONTE CARLO SANITY CHECK ---")

    # Check 1: Sum to 1.0
    total = sum(win_probs.values())
    assert abs(total - 1.0) < 0.001, f"Win probs sum to {total:.4f}, not 1.0"
    print(f"  ✓ Win probs sum: {total:.4f}")

    sorted_drivers = sorted(win_probs.items(), key=lambda x: x[1], reverse=True)

    # Check 2: Pole sitter Antonelli should be in top 3
    top3 = [d for d, _ in sorted_drivers[:3]]
    antonelli_prob = win_probs.get('Kimi Antonelli', 0)
    if 'Kimi Antonelli' not in top3:
        print(f"  ⚠ WARNING: Pole sitter Antonelli not in top 3 — "
              f"win prob is {antonelli_prob:.1%}. Check fp2_race_sim_pace.")
    else:
        print(f"  ✓ Pole sitter Antonelli in top 3: {antonelli_prob:.1%}")

    # Check 3: Verstappen from P11 should not exceed ~18%
    verstappen_prob = win_probs.get('Max Verstappen', 0)
    if verstappen_prob > 0.18:
        print(f"  ⚠ WARNING: Verstappen win prob {verstappen_prob:.1%} is high for P11. "
              f"Check OVERTAKE_PROB_2026={OVERTAKE_PROB_2026} is applied. "
              f"Verify grid position is P11.")
    else:
        print(f"  ✓ Verstappen (P11): {verstappen_prob:.1%} — plausible")

    # Check 4: P1–P3 starters should collectively hold > 40%
    front3_prob = sum([
        win_probs.get('Kimi Antonelli', 0),
        win_probs.get('George Russell', 0),
        win_probs.get('Oscar Piastri', 0),
    ])
    if front3_prob < 0.40:
        print(f"  ⚠ WARNING: P1–P3 starters at {front3_prob:.1%} — expected >40%. "
              f"Overtaking probability may be too high.")
    else:
        print(f"  ✓ P1–P3 collective win prob: {front3_prob:.1%}")

    # Check 5: No top-10 starter below 0.5%
    grid_pos_map = dict(zip(df_features['driver'], df_features['grid_position']))
    for d, prob in win_probs.items():
        gpos = grid_pos_map.get(d, 99)
        if gpos <= 10 and prob < 0.005:
            print(f"  ⚠ WARNING: {d} (P{gpos}) has only {prob:.1%} win prob. "
                  f"Audit fp2_race_sim_pace.")

    print("  Top 5 MC predictions:")
    for d, prob in sorted_drivers[:5]:
        gpos = grid_pos_map.get(d, '?')
        print(f"    P{gpos} {d}: {prob:.1%}")
    print("  --- END SANITY CHECK ---\n")

    return sorted_drivers


def simulate(df_features, deg_curves: dict, qualifying_grid: dict) -> dict:
    """
    Run Monte Carlo race simulation (50,000 simulations).
    Returns comprehensive results dict.
    """
    np.random.seed(RANDOM_SEED)
    t_start = time.time()

    # ── Build driver list sorted by grid position ─────────────
    sorted_grid = sorted(qualifying_grid.items(), key=lambda x: x[0])
    drivers = [info['driver'] for pos, info in sorted_grid]
    n = len(drivers)

    # ── Extract pace per driver ───────────────────────────────
    driver_data = {row['driver']: row for _, row in df_features.iterrows()}

    pace = {}
    for d in drivers:
        row = driver_data.get(d, {})
        p = row.get('fp2_race_sim_pace', np.nan)
        if np.isnan(p):
            p = row.get('fp1_long_run_pace', np.nan)
        if np.isnan(p):
            p = row.get('q_time', 90.0) + 1.5
        pace[d] = float(p)

    dnf_rate = {}
    for d in drivers:
        row = driver_data.get(d, {})
        rate = float(row.get('dnf_rate', 0.12))
        dnf_rate[d] = rate

    dnf_rate_per_lap = {d: dnf_rate[d] / RACE_LAPS for d in drivers}

    # ── Storage ───────────────────────────────────────────────
    results = {d: [] for d in drivers}
    pit_laps_recorded = {d: [] for d in drivers}
    strategy_sequences = {d: [] for d in drivers}
    sc_triggered_wins = {d: 0 for d in drivers}
    no_sc_wins = {d: 0 for d in drivers}

    # Compound degradation params
    compound_params = {}
    for compound in ['Soft', 'Medium', 'Hard']:
        c_data = deg_curves.get(compound, {})
        compound_params[compound] = {
            'slope': float(c_data.get('slope', {'Soft': 0.10, 'Medium': 0.055, 'Hard': 0.028}[compound])),
            'quadratic': float(c_data.get('quadratic', 0.0)),
            'cliff_lap': c_data.get('cliff_lap', None),
            'sigma': float(c_data.get('sigma', 0.02)),
        }

    # ── Main simulation loop ──────────────────────────────────
    # Ferrari launch advantage — empirically documented across R1 + R2 2026.
    # Hamilton moved from P9 row to race lead at T1 in China (277m run).
    # Haas (Ferrari engine customer) benefits at smaller magnitude.
    # Encoded as: on lap 1, subtract a time offset from cumulative_time
    # (represents gaining ground on the run to Turn 1 before lap timing begins).
    # Distribution over positions gained; each position ≈ 0.6s at Suzuka T1.
    FERRARI_LAUNCH = {
        # gains: [0, 1, 2] positions, probs must sum to 1.0
        'Charles Leclerc': {'gains': [0, 1, 2], 'probs': [0.15, 0.55, 0.30]},
        'Lewis Hamilton':  {'gains': [0, 1, 2], 'probs': [0.25, 0.50, 0.25]},
        'Esteban Ocon':    {'gains': [0, 1],    'probs': [0.65, 0.35]},
        'Oliver Bearman':  {'gains': [0, 1],    'probs': [0.70, 0.30]},
    }
    LAUNCH_TIME_PER_POSITION = 0.6   # seconds per position gained at Suzuka T1 run

    rng = np.random.default_rng(RANDOM_SEED)

    # Pre-generate random numbers for efficiency
    CHUNK = 1000  # process in chunks for memory efficiency

    for sim_batch_start in range(0, MC_SIMULATIONS, CHUNK):
        batch_size = min(CHUNK, MC_SIMULATIONS - sim_batch_start)

        # Pre-generate DNF rolls: batch_size × n × RACE_LAPS
        dnf_rolls = rng.random((batch_size, n, RACE_LAPS))
        pace_noise = rng.normal(0, 0.15, (batch_size, n, RACE_LAPS))
        overtake_rolls = rng.random((batch_size, n, RACE_LAPS))
        sc_rolls = rng.random(batch_size)
        sc_bucket_rolls = rng.random(batch_size)
        sc_lap_rolls = rng.random(batch_size)
        sc_dur_rolls = rng.integers(3, 5, batch_size)
        deg_noise = rng.normal(0, 0.02, (batch_size, n, RACE_LAPS))
        ot_pair_rolls = rng.random((batch_size, n, RACE_LAPS))

        for b in range(batch_size):
            # ── Initialize state ──────────────────────────────
            active = [True] * n
            cumulative_time = np.array([pace[d] for d in drivers], dtype=float)
            # Initialize to 0 cumulative, add full-race lap-by-lap
            cumulative_time[:] = 0.0

            stint_age = np.zeros(n, dtype=int)
            current_compound = ['Medium'] * n
            for i in range(n):
                if i < 5:
                    current_compound[i] = 'Soft'
                elif i < 15:
                    current_compound[i] = 'Medium'
                else:
                    current_compound[i] = 'Hard'

            used_compounds = [{current_compound[i]} for i in range(n)]
            first_pit_lap = [None] * n
            compound_seq = [[current_compound[i]] for i in range(n)]
            dnf_lap = [None] * n

            # ── Safety car determination ──────────────────────
            sc_occurs = sc_rolls[b] < SC_PROBABILITY
            if sc_occurs:
                bp = sc_bucket_rolls[b]
                # 2026 new-asphalt adjustment: higher early-window probability
                # Full circuit resurfacing = lower grip at race start → more T1 incidents
                if bp < 0.50:    # early  (was 0.40)
                    sc_lap = int(1 + sc_lap_rolls[b] * 15)
                elif bp < 0.90:  # mid    (was 0.85 → window 0.50+0.40=0.90)
                    sc_lap = int(16 + sc_lap_rolls[b] * 25)
                else:            # late   (was 0.15 → now 0.10)
                    sc_lap = int(41 + sc_lap_rolls[b] * 12)
                sc_lap = max(1, min(RACE_LAPS - 2, sc_lap))
                sc_duration = int(sc_dur_rolls[b])
            else:
                sc_lap = -1
                sc_duration = 0

            sc_active_set = set(range(sc_lap, sc_lap + sc_duration)) if sc_occurs else set()

            # ── Ferrari launch advantage (lap 1 only) ─────────
            # Applied as negative time offset on run to Turn 1, before lap timing.
            # Each position gained on 277m run to T1 ≈ 0.6s advantage.
            launch_rolls = rng.random(n)
            for i, d in enumerate(drivers):
                if d in FERRARI_LAUNCH:
                    gains = FERRARI_LAUNCH[d]['gains']
                    probs = FERRARI_LAUNCH[d]['probs']
                    r = launch_rolls[i]
                    cumulative_prob = 0.0
                    positions_gained = 0
                    for g, p in zip(gains, probs):
                        cumulative_prob += p
                        if r < cumulative_prob:
                            positions_gained = g
                            break
                    if positions_gained > 0:
                        cumulative_time[i] -= positions_gained * LAUNCH_TIME_PER_POSITION

            # ── Per-lap simulation ────────────────────────────
            for lap_idx in range(RACE_LAPS):
                lap = lap_idx + 1

                for i, d in enumerate(drivers):
                    if not active[i]:
                        continue

                    # DNF check
                    if dnf_rolls[b, i, lap_idx] < dnf_rate_per_lap[d]:
                        active[i] = False
                        dnf_lap[i] = lap
                        continue

                    # Base lap time with noise
                    base = pace[d] + pace_noise[b, i, lap_idx]

                    # Fuel correction
                    fuel_adj = FUEL_CORRECTION * (RACE_LAPS - lap)

                    # Tyre degradation
                    compound = current_compound[i]
                    params = compound_params[compound]
                    slope = params['slope']
                    quad = params['quadratic']
                    cliff = params['cliff_lap']

                    stint_age[i] += 1
                    age = stint_age[i]
                    deg = slope * age
                    if cliff and age > cliff:
                        deg += quad * (age - cliff) ** 2
                    deg += deg_noise[b, i, lap_idx]

                    lap_time = base - fuel_adj + max(0.0, deg)

                    # SC pace
                    if lap in sc_active_set:
                        lap_time = 80.0

                    cumulative_time[i] += lap_time

                    # Pit stop decision
                    if lap not in sc_active_set:
                        should_pit = False
                        remaining = RACE_LAPS - lap

                        # Rule a: degradation cost projection
                        proj_deg_cost = sum(slope * (age + k) for k in range(1, 6))
                        if proj_deg_cost > PIT_LOSS_TIME and remaining > 10:
                            should_pit = True

                        # Rule d: cliff approaching
                        if cliff and age >= cliff - 2 and remaining > 8:
                            should_pit = True

                        # Compound mandate: force pit if only 1 compound used and < 20 laps left
                        if remaining <= 20 and len(used_compounds[i]) < 2:
                            should_pit = True

                        if should_pit:
                            if compound == 'Soft':
                                next_comp = 'Medium' if remaining > 20 else 'Hard'
                            elif compound == 'Medium':
                                next_comp = 'Hard' if remaining > 15 else 'Soft'
                            else:
                                next_comp = 'Medium'

                            current_compound[i] = next_comp
                            used_compounds[i].add(next_comp)
                            stint_age[i] = 0
                            cumulative_time[i] += PIT_LOSS_TIME
                            compound_seq[i].append(next_comp)

                            if first_pit_lap[i] is None:
                                first_pit_lap[i] = lap

                # Post-SC bunch-up
                if sc_occurs and lap == sc_lap + sc_duration - 1:
                    active_indices = [i for i in range(n) if active[i]]
                    if active_indices:
                        active_times = [(cumulative_time[i], i) for i in active_indices]
                        active_times.sort()
                        for j in range(1, len(active_times)):
                            prev_t, _ = active_times[j - 1]
                            curr_t, curr_i = active_times[j]
                            if curr_t - prev_t > 2.0:
                                cumulative_time[curr_i] = prev_t + 2.0

                # Overtaking
                if lap not in sc_active_set:
                    active_indices = [i for i in range(n) if active[i]]
                    sorted_active = sorted(active_indices, key=lambda i: cumulative_time[i])
                    for j in range(1, len(sorted_active)):
                        ahead_i = sorted_active[j - 1]
                        behind_i = sorted_active[j]
                        gap = cumulative_time[behind_i] - cumulative_time[ahead_i]
                        if gap < 1.5 and pace[drivers[behind_i]] < pace[drivers[ahead_i]]:
                            if ot_pair_rolls[b, behind_i, lap_idx] < OVERTAKE_PROB_2026:
                                cumulative_time[behind_i] -= 1.6

            # ── Determine finishing order ─────────────────────
            final_times = []
            for i, d in enumerate(drivers):
                if active[i]:
                    final_times.append((cumulative_time[i], d))
                else:
                    final_times.append((1e9 + float(dnf_lap[i] or 0), d))
            final_times.sort()

            for pos, (_, d) in enumerate(final_times, 1):
                results[d].append(pos)

            # Track pit laps and strategy sequences
            for i, d in enumerate(drivers):
                if first_pit_lap[i] is not None:
                    pit_laps_recorded[d].append(first_pit_lap[i])
                strategy_sequences[d].append(tuple(compound_seq[i]))

            # SC vs no-SC wins
            winner = final_times[0][1]
            if sc_occurs:
                sc_triggered_wins[winner] += 1
            else:
                no_sc_wins[winner] += 1

    # ── Aggregate results ─────────────────────────────────────
    win_prob = {d: results[d].count(1) / MC_SIMULATIONS for d in drivers}

    # Normalize so probabilities sum exactly to 1.0
    total_prob = sum(win_prob.values())
    if total_prob > 0:
        win_prob = {d: v / total_prob for d, v in win_prob.items()}
    p2_prob = {d: results[d].count(2) / MC_SIMULATIONS for d in drivers}
    p3_prob = {d: results[d].count(3) / MC_SIMULATIONS for d in drivers}
    expected_finish = {d: float(np.mean(results[d])) for d in drivers}
    expected_points = {
        d: float(np.mean([F1_POINTS_TABLE.get(p, 0) for p in results[d]]))
        for d in drivers
    }

    modal_strategy = {}
    for d in drivers:
        if strategy_sequences[d]:
            modal_strategy[d] = Counter(strategy_sequences[d]).most_common(1)[0][0]
        else:
            modal_strategy[d] = ('Medium', 'Hard')

    modal_first_pit = {}
    for d in drivers:
        if pit_laps_recorded[d]:
            modal_first_pit[d] = Counter(pit_laps_recorded[d]).most_common(1)[0][0]
        else:
            modal_first_pit[d] = 20

    # SC win delta
    total_sc_wins = max(1, sum(sc_triggered_wins.values()))
    total_no_sc_wins = max(1, sum(no_sc_wins.values()))
    sc_win_delta = {
        d: (sc_triggered_wins[d] / total_sc_wins) - (no_sc_wins[d] / total_no_sc_wins)
        for d in drivers
    }

    # Finish distributions (for plotting)
    finish_distributions = {}
    for d in drivers:
        counts = np.bincount(results[d], minlength=23)[1:]  # positions 1..22
        finish_distributions[d] = counts / MC_SIMULATIONS

    # Percentiles (10th / 90th) for uncertainty bars
    finish_pctiles = {}
    for d in drivers:
        arr = np.array(results[d])
        finish_pctiles[d] = {
            'p10': float(np.percentile(arr, 10)),
            'p50': float(np.percentile(arr, 50)),
            'p90': float(np.percentile(arr, 90)),
        }

    t_elapsed = time.time() - t_start
    print_progress(f"Monte Carlo complete — {MC_SIMULATIONS:,} sims in {t_elapsed:.1f}s")

    # ── Sanity check ──────────────────────────────────────────
    _validate_mc_outputs(win_prob, df_features, drivers)

    return {
        'win_prob': win_prob,
        'p2_prob': p2_prob,
        'p3_prob': p3_prob,
        'expected_finish': expected_finish,
        'expected_points': expected_points,
        'modal_strategy': modal_strategy,
        'modal_first_pit': modal_first_pit,
        'sc_win_delta': sc_win_delta,
        'finish_distributions': finish_distributions,
        'finish_pctiles': finish_pctiles,
        'sc_triggered_wins': sc_triggered_wins,
        'no_sc_wins': no_sc_wins,
        'drivers': drivers,
    }
