# 2026 Japanese GP | Suzuka Pace and Strategy Forecast

Suzuka, March 29, 2026. Shanghai used a Sprint to estimate race pace. For Suzuka, I built the forecast around practice stints, older circuit sessions, and results available from the first two rounds. The pipeline tracks the quality of the pace inputs and models tyres and safety-car effects separately.

## Forecast and result

| Driver | Starting grid | Saved win rank | Saved P(win) | Official finish |
| --- | ---: | ---: | ---: | ---: |
| Kimi Antonelli | P1 | 1 | 55.7% | P1 |
| George Russell | P2 | 2 | 28.8% | P4 |
| Oscar Piastri | P3 | 3 | 5.1% | P2 |
| Charles Leclerc | P4 | 4 | 3.8% | P3 |
| Max Verstappen | P11 | 14 | 0.3% | P8 |

Antonelli won from pole. His saved probability gives a one-race log loss of **0.585 nats**. The text report calls its three highest win probabilities a predicted podium, but that list ranks drivers by chance of winning. The simulation calculates separate probabilities for second and third place. Russell ranked second by win probability and missed the podium. [Saved text forecast](2026_Japanese_GP_Prediction_Report.txt) · [Official grid](https://www.formula1.com/en/results/2026/races/1281/japan/starting-grid) · [Official result](https://www.formula1.com/en/results/2026/races/1281/japan/race-result)

## From session data to the race forecast

1. **Gather race-weekend evidence.** [data_loader.py](data_loader.py) requests Japan FP1, FP2, FP3, and qualifying through FastF1, plus Australia and China race sessions, historical sessions, and Jolpica standings and results. The session loads request laps with telemetry disabled. The loader can use the FastF1 cache and fall back to checked-in data when a fetch fails. The historical request list and safety-car table include 2021, when the Japanese GP was canceled. That entry should be excluded before the table is used as a real race sample. [Formula 1 cancellation statement](https://corp.formula1.com/formula-1-statement-on-2021-japanese-grand-prix/)
2. **Build and audit the features.** pandas and NumPy combine a 22-driver qualifying grid, sector bests, cleaned long-run pace, tyre compound and degradation, recent form, reliability, and historical Suzuka results. The pace audit can estimate missing or anomalous stints from teammate or field pace and qualifying evidence, and records a quality flag. The Bayesian model increases observation uncertainty for imputed data. [Feature construction](features.py)
3. **Estimate car and driver pace.** A non-centered hierarchical PyMC model separates constructor and driver effects and reports sampling divergences. It requests four chains and 2,000 draws per chain. A regularized least-squares and sampling approximation runs when PyMC is unavailable or sampling fails. Those estimates are conditional on the included pace inputs and assumptions. [Bayesian model](model_bayesian.py)
4. **Model race strategy.** The tyre module fuel-corrects available stint laps, removes outliers, fits linear and quadratic degradation curves, and uses an approximate F-test to choose curvature. It reports slope, residual variability, and estimated cliff lap, with compound-specific fallback assumptions. The seeded NumPy simulator runs 50,000 races of 53 laps by default and models pit stops, retirements, launch effects, traffic, and overtaking. It exports finishing distributions, expected finish and points, 10th/50th/90th finish percentiles, and pit-stop and safety-car scenarios. [Tyre model](model_tyre.py) · [Monte Carlo model](model_monte_carlo.py)
5. **Add position and safety-car estimates.** XGBoost runs 400 boosting rounds with squared-error regression and RMSE as its configured metric. It fits an augmented synthetic table from current features and historical finish proxies, then maps predicted ranks to win scores with softmax. The repository reports no independent held-out RMSE. A separate safety-car module combines a Poisson estimate from its encoded history with a 68% prior, giving 57.7% under those inputs. The simulator itself draws events from the 68% configuration constant. [XGBoost](model_xgboost.py) · [Safety-car model](model_safety_car.py)

## Ensemble, reports, and verification

| Component | Weight in the checked-in ensemble |
| --- | ---: |
| Hierarchical Bayesian pace | 35% |
| Monte Carlo simulation | 30% |
| XGBoost finish-order score | 20% |
| Tyre-adjusted Monte Carlo | 10% |
| Safety-car adjustment | 5% |

The archived PDF reverses the XGBoost and tyre-adjusted weights. The table above is the blend implemented in [ensemble.py](ensemble.py). Its agreement score counts top-five appearances across the component rankings and the final ensemble. It is a diagnostic for model disagreement. The archived forecast does not include a run manifest tying every setting and cached input to its printed probabilities.

The main runner creates nine Matplotlib diagnostics and a ReportLab report. Plots cover win probabilities, podium estimations, car and driver effects, tyre degradation, pit windows, safety-car scenarios, model agreement, pace posteriors, and Verstappen recovery. The standalone PDF generator uses an embedded forecast table and the existing plots. It does not fit the models.

[Archived PDF](2026_Japanese_GP_Prediction_Report.pdf) · [Podium heatmap](output/plot_02_podium_heatmap.png) · [Tyre degradation](output/plot_04_tyre_degradation_curves.png) · [Model agreement](output/plot_07_model_agreement.png)

## Run locally

```bash
python -m pip install -r requirements.txt
python main.py
```

Run from the repository root in a scratch clone. The base stack is Python, FastF1, pandas, NumPy, SciPy, XGBoost, requests, Matplotlib, and ReportLab. Install `pymc` and `arviz` for the optional MCMC path. The files in `cache/` use serialized FastF1 formats and should come from a trusted checkout. The runner can fetch missing sessions or use fallbacks, so a rerun can differ from the saved pre-race forecast and overwrite its output files.

I checked the 22-driver ensemble, the safety-car output, and the XGBoost and simulation paths with controlled inputs and 24 simulations. This exercised the code without recreating the original live-data run.

## Three-race comparison

| Race | Highest forecast probability | Actual winner | P(actual winner) | Winner rank |
| --- | --- | --- | ---: | ---: |
| [Australia](https://github.com/BasanthPR/2026-australian-gp-prediction) | George Russell, 38.9% | George Russell | 38.9% | 1 |
| [China](https://github.com/BasanthPR/2026-chinese-gp-prediction) | George Russell, 28.6% | Kimi Antonelli | 12.8% | 3 |
| Japan | Kimi Antonelli, 55.7% | Kimi Antonelli | 55.7% | 1 |

The ensemble named two of the three winners as its favorite. The pole-sitter won all three races, so the pole-sitter baseline got three of three. That is a useful check on these snapshots. A longer, chronological backtest is needed to compare grid-only, model, and ensemble probabilities under the same information cutoff. [Official race results](https://www.formula1.com/en/results/2026/races)
