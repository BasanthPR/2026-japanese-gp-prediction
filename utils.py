"""
utils.py — Shared constants, data, and helper functions
2026 F1 Japanese GP Prediction System
"""

import numpy as np

# ─────────────────────────────────────────────────────────────
# Race / Simulation Constants
# ─────────────────────────────────────────────────────────────
RACE_LAPS = 53
N_DRIVERS = 22
PIT_LOSS_TIME = 22.0
FUEL_LOAD_START = 110.0
FUEL_CORRECTION = 0.03
SC_PROBABILITY = 0.68
SOFT_DEG_BASE = 0.10
MEDIUM_DEG_BASE = 0.055
HARD_DEG_BASE = 0.028
MC_SIMULATIONS = 50_000
BAYESIAN_DRAWS = 2000
BAYESIAN_TUNE = 1000
BAYESIAN_CHAINS = 4
OVERTAKE_PROB_2026 = 0.06
RANDOM_SEED = 42

# ─────────────────────────────────────────────────────────────
# Points Table
# ─────────────────────────────────────────────────────────────
F1_POINTS_TABLE = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10,
                   6: 8,  7: 6,  8: 4,  9: 2,  10: 1}

# ─────────────────────────────────────────────────────────────
# 2026 Japanese GP Qualifying Grid
# ─────────────────────────────────────────────────────────────
QUALIFYING_GRID_2026_JAPAN = {
    1:  {'driver': 'Kimi Antonelli',    'team': 'Mercedes',       'gap': 0.000, 'q_time': 88.778},
    2:  {'driver': 'George Russell',    'team': 'Mercedes',       'gap': 0.298, 'q_time': 89.076},
    3:  {'driver': 'Oscar Piastri',     'team': 'McLaren',        'gap': 0.354, 'q_time': 89.132},
    4:  {'driver': 'Charles Leclerc',   'team': 'Ferrari',        'gap': 0.627, 'q_time': 89.405},
    5:  {'driver': 'Lando Norris',      'team': 'McLaren',        'gap': 0.631, 'q_time': 89.409},
    6:  {'driver': 'Lewis Hamilton',    'team': 'Ferrari',        'gap': 0.789, 'q_time': 89.567},
    7:  {'driver': 'Pierre Gasly',      'team': 'Alpine',         'gap': 0.913, 'q_time': 89.691},
    8:  {'driver': 'Isack Hadjar',      'team': 'Red Bull',       'gap': 1.200, 'q_time': 89.978},
    9:  {'driver': 'Gabriel Bortoleto', 'team': 'Audi',           'gap': 1.496, 'q_time': 90.274},
    10: {'driver': 'Arvid Lindblad',    'team': 'Racing Bulls',   'gap': 1.541, 'q_time': 90.319},
    11: {'driver': 'Max Verstappen',    'team': 'Red Bull',       'gap': 1.214, 'q_time': 89.992},
    12: {'driver': 'Esteban Ocon',      'team': 'Haas',           'gap': 1.261, 'q_time': 90.039},
    13: {'driver': 'Nico Hulkenberg',   'team': 'Audi',           'gap': 1.330, 'q_time': 90.108},
    14: {'driver': 'Liam Lawson',       'team': 'Racing Bulls',   'gap': 1.447, 'q_time': 90.225},
    15: {'driver': 'Franco Colapinto',  'team': 'Alpine',         'gap': 1.579, 'q_time': 90.357},
    16: {'driver': 'Carlos Sainz',      'team': 'Williams',       'gap': 1.985, 'q_time': 90.763},
    17: {'driver': 'Alexander Albon',   'team': 'Williams',       'gap': 1.173, 'q_time': 89.951},
    18: {'driver': 'Oliver Bearman',    'team': 'Haas',           'gap': 1.175, 'q_time': 89.953},
    19: {'driver': 'Sergio Perez',      'team': 'Cadillac',       'gap': 2.291, 'q_time': 91.069},
    20: {'driver': 'Valtteri Bottas',   'team': 'Cadillac',       'gap': 2.415, 'q_time': 91.193},
    21: {'driver': 'Fernando Alonso',   'team': 'Aston Martin',   'gap': 2.731, 'q_time': 91.509},
    22: {'driver': 'Lance Stroll',      'team': 'Aston Martin',   'gap': 3.005, 'q_time': 92.783},
}

# ─────────────────────────────────────────────────────────────
# 2026 Driver–Team Assignments
# ─────────────────────────────────────────────────────────────
CURRENT_DRIVERS_2026 = {
    'Mercedes':     ['Kimi Antonelli', 'George Russell'],
    'Ferrari':      ['Charles Leclerc', 'Lewis Hamilton'],
    'McLaren':      ['Lando Norris', 'Oscar Piastri'],
    'Red Bull':     ['Max Verstappen', 'Isack Hadjar'],
    'Racing Bulls': ['Liam Lawson', 'Arvid Lindblad'],
    'Alpine':       ['Pierre Gasly', 'Franco Colapinto'],
    'Williams':     ['Alexander Albon', 'Carlos Sainz'],
    'Audi':         ['Nico Hulkenberg', 'Gabriel Bortoleto'],
    'Haas':         ['Esteban Ocon', 'Oliver Bearman'],
    'Aston Martin': ['Fernando Alonso', 'Lance Stroll'],
    'Cadillac':     ['Sergio Perez', 'Valtteri Bottas'],
}

# ─────────────────────────────────────────────────────────────
# Team Colors
# ─────────────────────────────────────────────────────────────
TEAM_COLORS_2026 = {
    'Mercedes':     '#27F4D2',
    'Ferrari':      '#E8002D',
    'McLaren':      '#FF8000',
    'Red Bull':     '#3671C6',
    'Racing Bulls': '#6692FF',
    'Alpine':       '#0093CC',
    'Williams':     '#64C4FF',
    'Audi':         '#888888',
    'Haas':         '#B6BABD',
    'Aston Martin': '#229971',
    'Cadillac':     '#CC0000',
}

# ─────────────────────────────────────────────────────────────
# Prior Race Results
# ─────────────────────────────────────────────────────────────
AUSTRALIA_2026_RESULTS = {
    # Confirmed via jolpica /2026/1/results/
    'George Russell': 1, 'Kimi Antonelli': 2, 'Charles Leclerc': 3,
    'Lewis Hamilton': 4, 'Lando Norris': 5, 'Max Verstappen': 6,
    'Oliver Bearman': 7, 'Arvid Lindblad': 8, 'Gabriel Bortoleto': 9,
    'Pierre Gasly': 10, 'Esteban Ocon': 11, 'Alexander Albon': 12,
    'Liam Lawson': 13, 'Franco Colapinto': 14, 'Carlos Sainz': 15,
    'Sergio Perez': 16, 'Lance Stroll': 17,
    'Fernando Alonso': 20,   # DNF - Retired
    'Valtteri Bottas': 20,   # DNF - Retired
    'Isack Hadjar': 20,      # DNF - Retired
    'Oscar Piastri': 20,     # DNS
    'Nico Hulkenberg': 20,   # DNS
}

# ─────────────────────────────────────────────────────────────
# Championship Standings Fallback (after R2)
# ─────────────────────────────────────────────────────────────
CHAMPIONSHIP_STANDINGS_FALLBACK = {
    # Confirmed via jolpica /2026/2/driverStandings/
    'George Russell':    {'points': 51, 'position': 1},
    'Kimi Antonelli':    {'points': 47, 'position': 2},
    'Charles Leclerc':   {'points': 34, 'position': 3},
    'Lewis Hamilton':    {'points': 33, 'position': 4},
    'Oliver Bearman':    {'points': 17, 'position': 5},
    'Lando Norris':      {'points': 15, 'position': 6},
    'Pierre Gasly':      {'points':  9, 'position': 7},
    'Max Verstappen':    {'points':  8, 'position': 8},
    'Liam Lawson':       {'points':  8, 'position': 9},
    'Arvid Lindblad':    {'points':  4, 'position': 10},
    'Isack Hadjar':      {'points':  4, 'position': 11},
    'Oscar Piastri':     {'points':  3, 'position': 12},
    'Carlos Sainz':      {'points':  2, 'position': 13},
    'Gabriel Bortoleto': {'points':  2, 'position': 14},
    'Franco Colapinto':  {'points':  1, 'position': 15},
}

# ─────────────────────────────────────────────────────────────
# Plot Theme
# ─────────────────────────────────────────────────────────────
PLOT_THEME = {'bg': '#1a1a2e', 'accent': '#e8002d', 'text': 'white'}


# ─────────────────────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────────────────────

def get_driver_team(driver_name: str) -> str:
    """Return team name for a given driver from CURRENT_DRIVERS_2026."""
    for team, drivers in CURRENT_DRIVERS_2026.items():
        if driver_name in drivers:
            return team
    return 'Unknown'


def get_team_color(team_name: str) -> str:
    """Return hex color string for a given team."""
    return TEAM_COLORS_2026.get(team_name, '#FFFFFF')


def softmax(arr: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    arr = np.asarray(arr, dtype=float)
    arr = arr - np.max(arr)
    e = np.exp(arr)
    return e / e.sum()


def print_progress(msg: str) -> None:
    """Print a progress message with a checkmark."""
    print(f"  ✓ {msg}")
