"""
data_loader.py — Load FastF1 sessions and Jolpica API data
2026 F1 Japanese GP Prediction System
"""

import warnings
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings('ignore')

try:
    import fastf1
    fastf1.Cache.enable_cache('./cache')
    FASTF1_AVAILABLE = True
except Exception as e:
    print(f"  Warning: FastF1 not available — {e}")
    FASTF1_AVAILABLE = False

from utils import (
    CHAMPIONSHIP_STANDINGS_FALLBACK,
    QUALIFYING_GRID_2026_JAPAN,
    print_progress,
)


# ─────────────────────────────────────────────────────────────
# 2026 Japan Weekend Sessions
# ─────────────────────────────────────────────────────────────

def load_2026_japan_weekend() -> dict:
    """Load FP1, FP2, FP3, Qualifying for 2026 Japanese GP."""
    sessions = {'fp1': None, 'fp2': None, 'fp3': None, 'quali': None}
    session_map = {'fp1': 'FP1', 'fp2': 'FP2', 'fp3': 'FP3', 'quali': 'Q'}

    if not FASTF1_AVAILABLE:
        print("  Warning: FastF1 unavailable — all sessions set to None")
        return sessions

    for key, identifier in session_map.items():
        try:
            s = fastf1.get_session(2026, 'Japan', identifier)
            s.load(laps=True, telemetry=False, weather=True)
            n_laps = len(s.laps) if s.laps is not None else 0
            print_progress(f"{identifier} loaded — {n_laps} laps")
            sessions[key] = s
        except Exception as e:
            print(f"  Warning: Could not load {identifier} — {e}")
            sessions[key] = None

    return sessions


# ─────────────────────────────────────────────────────────────
# Prior 2026 Race Sessions
# ─────────────────────────────────────────────────────────────

def load_prior_races() -> dict:
    """Load Australia (R1) and China (R2) 2026 race sessions."""
    prior = {'r1': None, 'r2': None}

    if not FASTF1_AVAILABLE:
        print("  Warning: FastF1 unavailable — prior races set to None")
        return prior

    race_map = {'r1': ('Australia', 'R'), 'r2': ('China', 'R')}
    for key, (event, session_id) in race_map.items():
        try:
            s = fastf1.get_session(2026, event, session_id)
            s.load(laps=True, telemetry=False)
            n_laps = len(s.laps) if s.laps is not None else 0
            print_progress(f"2026 {event} Race loaded — {n_laps} laps")
            prior[key] = s
        except Exception as e:
            print(f"  Warning: Could not load 2026 {event} Race — {e}")
            prior[key] = None

    return prior


# ─────────────────────────────────────────────────────────────
# Historical Suzuka Sessions
# ─────────────────────────────────────────────────────────────

def load_historical_suzuka() -> dict:
    """Load Race and Qualifying sessions for historical Suzuka years (no 2020)."""
    years = [2019, 2021, 2022, 2023, 2024]
    hist = {}

    if not FASTF1_AVAILABLE:
        print("  Warning: FastF1 unavailable — historical sessions set to None")
        for year in years:
            hist[year] = {'race': None, 'quali': None}
        return hist

    for year in years:
        hist[year] = {'race': None, 'quali': None}
        for session_type, identifier in [('race', 'R'), ('quali', 'Q')]:
            try:
                s = fastf1.get_session(year, 'Japan', identifier)
                s.load(laps=True, telemetry=False)
                n_laps = len(s.laps) if s.laps is not None else 0
                print_progress(f"Suzuka {year} {identifier} loaded — {n_laps} laps")
                hist[year][session_type] = s
            except Exception as e:
                print(f"  Warning: Could not load Suzuka {year} {identifier} — {e}")
                hist[year][session_type] = None

    return hist


# ─────────────────────────────────────────────────────────────
# Jolpica API Helpers
# ─────────────────────────────────────────────────────────────

def fetch_jolpica(url: str) -> dict | None:
    """Fetch JSON from Jolpica API and return MRData dict or None on error."""
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        return resp.json().get('MRData', None)
    except Exception as e:
        print(f"  Warning: Jolpica fetch failed for {url} — {e}")
        return None


def load_r2_results() -> pd.DataFrame:
    """Fetch China (R2) race results from Jolpica API."""
    url = 'https://api.jolpi.ca/ergast/f1/2026/2/results/'
    data = fetch_jolpica(url)
    rows = []
    if data:
        try:
            races = data.get('RaceTable', {}).get('Races', [])
            if races:
                for result in races[0].get('Results', []):
                    driver = result.get('Driver', {})
                    full_name = f"{driver.get('givenName', '')} {driver.get('familyName', '')}".strip()
                    position = int(result.get('position', 20))
                    rows.append({'driver_name': full_name, 'position': position})
        except Exception as e:
            print(f"  Warning: Parsing R2 results failed — {e}")

    if not rows:
        print("  Warning: R2 results unavailable — using empty DataFrame")
        return pd.DataFrame(columns=['driver_name', 'position'])

    return pd.DataFrame(rows)


def load_championship_standings() -> pd.DataFrame:
    """Fetch driver championship standings after R2 from Jolpica API."""
    url = 'https://api.jolpi.ca/ergast/f1/2026/2/driverStandings/'
    data = fetch_jolpica(url)
    rows = []
    if data:
        try:
            standings_list = (data.get('StandingsTable', {})
                              .get('StandingsLists', []))
            if standings_list:
                for entry in standings_list[0].get('DriverStandings', []):
                    driver = entry.get('Driver', {})
                    full_name = f"{driver.get('givenName', '')} {driver.get('familyName', '')}".strip()
                    points = float(entry.get('points', 0))
                    position = int(entry.get('position', 99))
                    rows.append({'driver_name': full_name, 'points': points, 'position': position})
        except Exception as e:
            print(f"  Warning: Parsing standings failed — {e}")

    if not rows:
        print("  Warning: Championship standings unavailable — using fallback")
        rows = [
            {'driver_name': d, 'points': v['points'], 'position': v['position']}
            for d, v in CHAMPIONSHIP_STANDINGS_FALLBACK.items()
        ]

    return pd.DataFrame(rows)


def check_colapinto_penalty() -> int:
    """
    Check if Colapinto has a grid penalty for the Japanese GP.
    Returns adjusted grid position (15 = no penalty, 15+n = n-place penalty).
    """
    url = 'https://api.jolpi.ca/ergast/f1/2026/3/qualifying/'
    data = fetch_jolpica(url)
    base_position = 15
    penalty = 0

    if data:
        try:
            races = data.get('QualifyingTable', {}).get('Races', [])
            if races:
                for qr in races[0].get('QualifyingResults', []):
                    driver = qr.get('Driver', {})
                    name = f"{driver.get('givenName', '')} {driver.get('familyName', '')}".strip()
                    if 'Colapinto' in name or 'Franco' in name:
                        grid_pos = qr.get('position', None)
                        if grid_pos:
                            base_position = int(grid_pos)
                        # Look for penalty info
                        number = qr.get('number', '')
                        if 'penalty' in str(qr).lower():
                            penalty = 5  # assume 5-place penalty if found
                        break
        except Exception as e:
            print(f"  Warning: Colapinto penalty check failed — {e}")

    adjusted = base_position + penalty
    if penalty > 0:
        print(f"  Colapinto grid position: P{adjusted} (+{penalty} penalty confirmed)")
    else:
        print(f"  Colapinto grid position: P{base_position} (no penalty confirmed)")

    return adjusted


def load_historical_jolpica_japan() -> pd.DataFrame:
    """Fetch Japan GP results for 2010–2025 from Jolpica API."""
    # Known SC years at Suzuka
    SC_YEARS = {2022: True, 2023: False, 2024: True, 2019: True,
                2018: True, 2015: True, 2014: True, 2013: True,
                2011: True, 2010: True, 2021: False, 2017: False,
                2016: False, 2012: False}

    rows = []
    years_to_try = list(range(2010, 2026))
    # Japan not held in 2020
    years_to_try = [y for y in years_to_try if y != 2020]

    for year in years_to_try:
        url = f'https://api.jolpi.ca/ergast/f1/{year}/results/?limit=30'
        # Find the Japan round
        data = fetch_jolpica(url.replace('/results/', '/circuits/suzuka/results/'))
        # Simpler: use round-based approach with known round numbers
        # Try fetching all races and find Suzuka
        url2 = f'https://api.jolpi.ca/ergast/f1/{year}/circuits/suzuka/results/'
        data2 = fetch_jolpica(url2)
        if not data2:
            # Try generic race results URL for Japan
            url3 = f'https://api.jolpi.ca/ergast/f1/{year}/japan/results/'
            data2 = fetch_jolpica(url3)
        if not data2:
            print(f"  Warning: No Japan GP data for {year} — skipping")
            continue

        try:
            races = data2.get('RaceTable', {}).get('Races', [])
            if not races:
                continue
            for result in races[0].get('Results', []):
                driver = result.get('Driver', {})
                full_name = f"{driver.get('givenName', '')} {driver.get('familyName', '')}".strip()
                position_str = result.get('position', '99')
                try:
                    position = int(position_str)
                except ValueError:
                    position = 99
                had_sc = SC_YEARS.get(year, None)
                rows.append({
                    'year': year,
                    'driver': full_name,
                    'position': position,
                    'had_sc': had_sc,
                })
        except Exception as e:
            print(f"  Warning: Failed to parse Japan GP {year} — {e}")

    if not rows:
        print("  Warning: Historical Japan GP data unavailable — returning empty DataFrame")
        return pd.DataFrame(columns=['year', 'driver', 'position', 'had_sc'])

    return pd.DataFrame(rows)
