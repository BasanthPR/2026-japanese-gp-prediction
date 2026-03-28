"""
model_bayesian.py — Bayesian hierarchical pace model (PyMC >= 5)
2026 F1 Japanese GP Prediction System
"""

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

from utils import (
    BAYESIAN_DRAWS, BAYESIAN_TUNE, BAYESIAN_CHAINS,
    RANDOM_SEED, print_progress,
)


def fit(df_features: pd.DataFrame) -> dict:
    """
    Fit Bayesian hierarchical model to estimate car and driver pace effects.
    Returns dict with constructor_effects, driver_effects, car_fraction, win_prob, trace.
    """
    np.random.seed(RANDOM_SEED)

    # ── 1. Prepare observations ──────────────────────────────
    drivers = df_features['driver'].tolist()
    teams = df_features['team'].tolist()
    n_drivers = len(drivers)

    # Use fp2_race_sim_pace, fall back to fp1_long_run_pace, then q_time+1.5
    obs_pace = []
    sigma_inflate = []
    for _, row in df_features.iterrows():
        pace = row.get('fp2_race_sim_pace', np.nan)
        inflated = False
        if np.isnan(pace):
            pace = row.get('fp1_long_run_pace', np.nan)
            inflated = True
        if np.isnan(pace):
            pace = row.get('q_time', 90.0) + 1.5
            inflated = True
        obs_pace.append(float(pace))
        sigma_inflate.append(0.15 if inflated else 0.0)

    observed_pace = np.array(obs_pace)
    sigma_inflate_array = np.array(sigma_inflate)

    # Constructor encoding
    unique_constructors = sorted(list(set(teams)))
    n_constructors = len(unique_constructors)
    constructor_map = {c: i for i, c in enumerate(unique_constructors)}
    constructor_idx = np.array([constructor_map[t] for t in teams])

    # ── 2. Try PyMC model ─────────────────────────────────────
    try:
        import pymc as pm
        import arviz as az

        # Constructor lookup for reference
        constructor_lookup = {d: constructor_idx[i] for i, d in enumerate(drivers)}

        with pm.Model(coords={
            "constructor": list(unique_constructors),
            "driver": list(drivers),
        }) as hierarchical_model:

            # --- Hyperpriors (population level) ---
            mu_constructor_hp    = pm.Normal("mu_constructor_hp", mu=0, sigma=1)
            sigma_constructor_hp = pm.HalfNormal("sigma_constructor_hp", sigma=0.5)
            sigma_driver         = pm.HalfNormal("sigma_driver", sigma=0.3)
            sigma_obs            = pm.HalfNormal("sigma_obs", sigma=0.3)
            circuit_intercept    = pm.Normal("circuit_intercept", mu=90.0, sigma=2.0)

            # --- NON-CENTERED PARAMETERIZATION ---
            # Decouples offset geometry from scale, eliminating Neal's funnel.
            alpha_constructor_offset = pm.Normal(
                "alpha_constructor_offset", mu=0, sigma=1, dims="constructor"
            )
            alpha_constructor = pm.Deterministic(
                "alpha_constructor",
                mu_constructor_hp + alpha_constructor_offset * sigma_constructor_hp,
                dims="constructor"
            )

            beta_driver_offset = pm.Normal(
                "beta_driver_offset", mu=0, sigma=1, dims="driver"
            )
            beta_driver = pm.Deterministic(
                "beta_driver",
                beta_driver_offset * sigma_driver,
                dims="driver"
            )

            # --- Observation model ---
            mu_pace = (
                circuit_intercept
                + alpha_constructor[constructor_idx]
                + beta_driver
            )

            # Inflate sigma by 0.15 for drivers with imputed FP2 data
            obs_sigma_per_driver = sigma_obs + sigma_inflate_array

            observed_pace_rv = pm.Normal(
                "observed_pace",
                mu=mu_pace,
                sigma=obs_sigma_per_driver,
                observed=observed_pace,
            )

            # --- Sampling (NCP needs fewer tune steps than centered) ---
            trace = pm.sample(
                draws=BAYESIAN_DRAWS,
                tune=1500,
                chains=BAYESIAN_CHAINS,
                target_accept=0.90,
                random_seed=RANDOM_SEED,
                return_inferencedata=True,
                progressbar=False,
            )

        # Check divergences — NCP should bring this well below 20
        divergences = int(trace.sample_stats['diverging'].values.sum())
        if divergences > 50:
            print(f"  Warning: {divergences} divergences — resampling with target_accept=0.95")
            with hierarchical_model:
                trace = pm.sample(
                    draws=BAYESIAN_DRAWS,
                    tune=1500,
                    chains=BAYESIAN_CHAINS,
                    target_accept=0.95,
                    random_seed=RANDOM_SEED,
                    return_inferencedata=True,
                    progressbar=False,
                )
            divergences = int(trace.sample_stats['diverging'].values.sum())
        print(f"  Divergences after NCP reparameterization: {divergences}")

        print_progress(f"PyMC sampling complete — {BAYESIAN_DRAWS * BAYESIAN_CHAINS} draws, "
                       f"{divergences} divergences")

        # ── 3. Extract posterior means ─────────────────────────
        alpha_samples = trace.posterior['alpha_constructor'].values  # chains×draws×n_constructors
        beta_samples = trace.posterior['beta_driver'].values         # chains×draws×n_drivers
        intercept_samples = trace.posterior['circuit_intercept'].values  # chains×draws

        alpha_mean = alpha_samples.reshape(-1, n_constructors).mean(axis=0)
        beta_mean = beta_samples.reshape(-1, n_drivers).mean(axis=0)

        constructor_effects = {unique_constructors[i]: float(alpha_mean[i])
                               for i in range(n_constructors)}
        driver_effects = {drivers[i]: float(beta_mean[i]) for i in range(n_drivers)}

        # Car fraction per driver
        car_fraction = {}
        for i, d in enumerate(drivers):
            c_idx = constructor_idx[i]
            car_abs = abs(alpha_mean[c_idx])
            drv_abs = abs(beta_mean[i])
            total = car_abs + drv_abs
            car_fraction[d] = float(car_abs / total) if total > 0 else 0.5

        # ── 4. Win probability via joint posterior samples ─────
        # Flatten all samples: (n_samples, ...)
        n_total = BAYESIAN_DRAWS * BAYESIAN_CHAINS
        alpha_flat = alpha_samples.reshape(n_total, n_constructors)
        beta_flat = beta_samples.reshape(n_total, n_drivers)
        intercept_flat = intercept_samples.reshape(n_total)

        win_counts = np.zeros(n_drivers)
        n_win_samples = 20_000
        rng = np.random.default_rng(RANDOM_SEED)
        sample_idx = rng.integers(0, n_total, size=n_win_samples)

        for s_idx in sample_idx:
            total_pace = (intercept_flat[s_idx]
                          + alpha_flat[s_idx][constructor_idx]
                          + beta_flat[s_idx])
            noise = rng.gumbel(0, 0.3, size=n_drivers)
            pace_with_noise = total_pace + noise
            winner = int(np.argmin(pace_with_noise))
            win_counts[winner] += 1

        win_prob = {drivers[i]: float(win_counts[i]) / n_win_samples
                    for i in range(n_drivers)}

        return {
            'constructor_effects': constructor_effects,
            'driver_effects': driver_effects,
            'car_fraction': car_fraction,
            'win_prob': win_prob,
            'trace': trace,
            'alpha_samples': alpha_flat,
            'beta_samples': beta_flat,
            'intercept_samples': intercept_flat,
            'constructor_idx': constructor_idx,
            'unique_constructors': unique_constructors,
            'drivers': drivers,
            'method': 'pymc',
        }

    except ImportError:
        print("  Warning: PyMC not available — falling back to scipy approximation")
        return _scipy_fallback(df_features, drivers, teams, unique_constructors,
                               constructor_idx, observed_pace, sigma_inflate_array,
                               n_constructors, n_drivers)
    except Exception as e:
        print(f"  Warning: PyMC sampling failed ({e}) — falling back to scipy approximation")
        return _scipy_fallback(df_features, drivers, teams, unique_constructors,
                               constructor_idx, observed_pace, sigma_inflate_array,
                               n_constructors, n_drivers)


def _scipy_fallback(df_features, drivers, teams, unique_constructors,
                    constructor_idx, observed_pace, sigma_inflate_array,
                    n_constructors, n_drivers) -> dict:
    """
    Scipy-based approximation when PyMC is unavailable.
    Uses OLS to estimate constructor and driver effects.
    """
    from scipy.stats import norm

    np.random.seed(RANDOM_SEED)

    # Build design matrix: intercept + constructor dummies + driver dummies
    X = np.zeros((n_drivers, 1 + n_constructors + n_drivers))
    X[:, 0] = 1.0  # intercept
    for i in range(n_drivers):
        X[i, 1 + constructor_idx[i]] = 1.0  # constructor
        X[i, 1 + n_constructors + i] = 1.0  # driver

    y = observed_pace.copy()

    # Ridge regression
    from numpy.linalg import lstsq
    lam = 0.5
    XtX = X.T @ X + lam * np.eye(X.shape[1])
    Xty = X.T @ y
    try:
        coef = np.linalg.solve(XtX, Xty)
    except np.linalg.LinAlgError:
        coef = np.zeros(X.shape[1])

    intercept_est = float(coef[0])
    alpha_mean = coef[1:1 + n_constructors]
    beta_mean = coef[1 + n_constructors:]

    constructor_effects = {unique_constructors[i]: float(alpha_mean[i])
                           for i in range(n_constructors)}
    driver_effects = {drivers[i]: float(beta_mean[i]) for i in range(n_drivers)}

    car_fraction = {}
    for i, d in enumerate(drivers):
        c_idx = constructor_idx[i]
        car_abs = abs(alpha_mean[c_idx])
        drv_abs = abs(beta_mean[i])
        total = car_abs + drv_abs
        car_fraction[d] = float(car_abs / total) if total > 0 else 0.5

    # Win probability via Monte Carlo with Gaussian uncertainty
    sigma_est = float(np.std(y - X @ coef)) + 0.1
    win_counts = np.zeros(n_drivers)
    n_win_samples = 20_000
    rng = np.random.default_rng(RANDOM_SEED)

    for _ in range(n_win_samples):
        total_pace = (intercept_est
                      + alpha_mean[constructor_idx]
                      + beta_mean)
        noise = rng.gumbel(0, 0.3, size=n_drivers)
        uncertainty = rng.normal(0, sigma_est * 0.3, size=n_drivers)
        pace_with_noise = total_pace + noise + uncertainty
        winner = int(np.argmin(pace_with_noise))
        win_counts[winner] += 1

    win_prob = {drivers[i]: float(win_counts[i]) / n_win_samples
                for i in range(n_drivers)}

    print_progress(f"Scipy Bayesian fallback complete — {n_win_samples} win samples")

    return {
        'constructor_effects': constructor_effects,
        'driver_effects': driver_effects,
        'car_fraction': car_fraction,
        'win_prob': win_prob,
        'trace': None,
        'alpha_samples': alpha_mean.reshape(1, -1),
        'beta_samples': beta_mean.reshape(1, -1),
        'intercept_samples': np.array([intercept_est]),
        'constructor_idx': constructor_idx,
        'unique_constructors': unique_constructors,
        'drivers': drivers,
        'method': 'scipy_fallback',
    }
