"""
model_xgboost.py — XGBoost qualifying→race transfer model
2026 F1 Japanese GP Prediction System
"""

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

from utils import RANDOM_SEED, softmax, print_progress, QUALIFYING_GRID_2026_JAPAN

FEATURE_COLS = [
    'grid_position', 'quali_gap_to_pole', 'fp2_race_sim_pace',
    'fp2_race_sim_deg_rate', 'fp1_long_run_pace',
    'fp3_gap_to_fp3_fastest', 'recent_form_weighted',
    'championship_points_r2', 'suzuka_hist_avg_finish',
    'suzuka_hist_avg_quali', 'constructor_points_r2',
    'dnf_rate', 'fp2_data_quality_encoded',
]


def _build_synthetic_training_data(df_features: pd.DataFrame) -> tuple:
    """
    Build synthetic training data by augmenting 2026 features with historical
    position-to-finishing-position relationships.
    Uses noise injection to create multiple training samples.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    rows_X = []
    rows_y = []
    weights = []

    # Historical Suzuka results: driver surname → average finishing position
    historical_avg_finish = {
        'Verstappen': 2.0, 'Hamilton': 3.5, 'Leclerc': 4.0,
        'Norris': 7.0, 'Russell': 5.0, 'Piastri': 8.0,
        'Sainz': 6.5, 'Alonso': 4.5, 'Gasly': 10.0,
        'Hulkenberg': 11.0, 'Bottas': 7.5, 'Ocon': 12.0,
        'Perez': 5.5, 'Albon': 11.5, 'Stroll': 14.0,
        'Lawson': 12.0, 'Bearman': 13.0,
    }

    # Generate augmented samples from current 2026 features
    # Year weights: 2026 = 3.0 (current season data)
    for _, row in df_features.iterrows():
        feats = []
        for col in FEATURE_COLS:
            val = float(row.get(col, 15.0))
            if np.isnan(val) or np.isinf(val):
                val = 15.0
            feats.append(val)

        # True label: use suzuka_hist_avg_finish as target (proxy for finish position)
        target = float(row.get('suzuka_hist_avg_finish', row.get('grid_position', 11.0)))
        if np.isnan(target):
            target = float(row.get('grid_position', 11.0))

        # Current features with small noise — 2026 weight
        for _ in range(3):
            noise = rng.normal(0, 0.5, len(feats))
            noisy = [max(1.0, f + n) for f, n in zip(feats, noise)]
            rows_X.append(noisy)
            rows_y.append(target + rng.normal(0, 1.0))
            weights.append(3.0)

    # Historical augmentation based on grid position patterns
    # Simulate 2022–2025 Japan GPs with approximate features
    year_configs = [
        (2022, 1.0), (2023, 0.6), (2024, 1.0), (2025, 1.5),
    ]

    for year, weight in year_configs:
        for pos in range(1, 23):
            info = QUALIFYING_GRID_2026_JAPAN.get(pos, {})
            driver = info.get('driver', f'Driver{pos}')
            grid = pos
            q_gap = info.get('gap', (pos - 1) * 0.2)
            last_name = driver.split()[-1]
            hist_finish = historical_avg_finish.get(last_name, float(pos) * 0.9 + 1.5)

            # Approximate features for historical years
            feats_hist = [
                grid,               # grid_position
                q_gap,              # quali_gap_to_pole
                88.5 + q_gap * 1.2, # fp2_race_sim_pace proxy
                0.055,              # fp2_race_sim_deg_rate
                88.5 + q_gap * 1.1, # fp1_long_run_pace
                q_gap * 0.8,        # fp3_gap_to_fp3_fastest
                float(pos),         # recent_form_weighted
                max(0.0, 50.0 - pos * 2.0),  # championship_points_r2
                hist_finish,        # suzuka_hist_avg_finish
                float(grid),        # suzuka_hist_avg_quali
                max(0.0, 100.0 - pos * 4.0), # constructor_points_r2
                0.10,               # dnf_rate
                0.5,                # fp2_data_quality_encoded
            ]

            # Add noise for variety
            for _ in range(2):
                noise = rng.normal(0, 0.3, len(feats_hist))
                noisy = [max(1.0, f + n) if i > 0 else max(1, f + int(n))
                         for i, (f, n) in enumerate(zip(feats_hist, noise))]
                target_hist = hist_finish + rng.normal(0, 2.0)
                target_hist = float(np.clip(target_hist, 1, 22))
                rows_X.append(noisy)
                rows_y.append(target_hist)
                weights.append(weight)

    X = np.array(rows_X, dtype=float)
    y = np.array(rows_y, dtype=float)
    w = np.array(weights, dtype=float)

    # Replace any remaining NaN/inf
    X = np.nan_to_num(X, nan=15.0, posinf=15.0, neginf=0.0)
    y = np.clip(y, 1.0, 22.0)

    return X, y, w


def fit_and_predict(df_features: pd.DataFrame, prior_races, hist_sessions) -> dict:
    """
    Train XGBoost ranker on historical + current data, predict 2026 Japan GP order.
    Returns: predicted_order (list of dicts), win_prob (dict), feature_importance (dict)
    """
    drivers = df_features['driver'].tolist()
    n = len(drivers)

    # ── 1. Prepare prediction features ───────────────────────
    X_pred = np.zeros((n, len(FEATURE_COLS)), dtype=float)
    for i, (_, row) in enumerate(df_features.iterrows()):
        for j, col in enumerate(FEATURE_COLS):
            val = float(row.get(col, 15.0))
            if np.isnan(val) or np.isinf(val):
                val = 15.0
            X_pred[i, j] = val

    # ── 2. Build training data ────────────────────────────────
    X_train, y_train, w_train = _build_synthetic_training_data(df_features)

    # ── 3. Train XGBoost ──────────────────────────────────────
    model = None
    feature_importance = {}

    try:
        import xgboost as xgb

        dtrain = xgb.DMatrix(X_train, label=y_train, weight=w_train,
                             feature_names=FEATURE_COLS)
        dpred = xgb.DMatrix(X_pred, feature_names=FEATURE_COLS)

        params = {
            'n_estimators': 400,
            'max_depth': 4,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'seed': RANDOM_SEED,
            'verbosity': 0,
        }

        bst = xgb.train(
            params,
            dtrain,
            num_boost_round=400,
            verbose_eval=False,
        )

        scores = bst.predict(dpred)
        feature_importance = bst.get_score(importance_type='gain')
        model = bst

    except ImportError:
        print("  Warning: XGBoost not available — using fallback scoring")
        scores = None
    except Exception as e:
        print(f"  Warning: XGBoost training failed ({e}) — using fallback scoring")
        scores = None

    # ── 4. Fallback scoring ───────────────────────────────────
    if scores is None:
        # Composite score: lower = better predicted finish
        scores = np.zeros(n)
        for i, (_, row) in enumerate(df_features.iterrows()):
            grid = float(row.get('grid_position', 11.0))
            form = float(row.get('recent_form_weighted', 11.0))
            pts = float(row.get('championship_points_r2', 0.0))
            hist = float(row.get('suzuka_hist_avg_finish', grid))
            pace_gap = float(row.get('fp2_race_sim_pace', 91.5)) - 88.5

            score = (grid * 0.4
                     + form * 0.25
                     - pts * 0.03
                     + hist * 0.15
                     + pace_gap * 0.20)
            scores[i] = score

    # ── 5. Convert scores to predicted order ─────────────────
    ranked_idx = np.argsort(scores)
    predicted_order = []
    for rank, idx in enumerate(ranked_idx, 1):
        predicted_order.append({
            'rank': rank,
            'driver': drivers[idx],
            'score': float(scores[idx]),
        })

    # ── 6. Convert rank to win probability ────────────────────
    # Higher rank (lower number) → higher win prob
    ranks_array = np.zeros(n)
    for item in predicted_order:
        driver_idx = drivers.index(item['driver'])
        ranks_array[driver_idx] = item['rank']

    neg_ranks = -ranks_array * 2.0
    win_prob_array = softmax(neg_ranks)
    win_prob = {drivers[i]: float(win_prob_array[i]) for i in range(n)}

    print_progress("XGBoost predictions complete")

    return {
        'predicted_order': predicted_order,
        'win_prob': win_prob,
        'feature_importance': feature_importance,
        'scores': {drivers[i]: float(scores[i]) for i in range(n)},
        'model': model,
    }
