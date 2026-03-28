# 🏎️ 2026 F1 Japanese Grand Prix: 5-Model Prediction System

*Suzuka Circuit | March 29, 2026 | Race 3 of 2026 Season*

Welcome to the ultimate F1 data science rabbit hole.

This repository hosts a production-grade **5-model Machine Learning Ensemble** designed to predict the outcome of the 2026 Japanese Grand Prix at Suzuka. It ignores human bias and media narratives, relying strictly on telemetry, lap-time variance, compound degradation, and probability distributions. 

By passing practice lap times, qualifying gaps, and historical data through a battery of algorithms, the pipeline answers the real questions: How much of the pace is the car? How much is the driver? And who actually has the best chance to win on Sunday?

---

## 🔬 The 5-Model Ensemble Architecture

This prediction isn't a spreadsheet with vibes. It's a blend of five distinct mathematical models, each tackling a different piece of F1 physics and strategy:

### 1. Bayesian Hierarchical Pace Model (35% Weight)
**The Question:** Is the Mercedes fast, or is Antonelli just driving the wheels off it?
**The Method:** We use Non-Centered Parameterization (NCP) via Monte Carlo Markov Chain (MCMC) sampling in PyMC. The model intercepts lap times and mathematically disentangles the "constructor advantage" from the "driver skill".
**The Output:** A posterior distribution isolating exactly who has the fastest true race pace heading into Sunday, discounting anomalous traffic laps.

### 2. Tyre Degradation Engine
**The Question:** When does the tyre hit the cliff?
**The Method:** An empirical degradation model built from historical Suzuka fuel-corrected stint laps (2021-2024). 
**The Suzuka 2026 Factor:** Thanks to a fresh track resurface in Sectors 2 and 3, the model catches a severe front-axle graining cliff on the Soft tyre at Lap 12, fundamentally altering the optimal pit window for leaders.

### 3. 50,000-Iteration Monte Carlo Race Simulator (30% Weight)
**The Question:** How does the race play out over 53 laps when we inject chaos?
**The Method:** We simulate the entire race 50,000 times. Every single lap, the engine rolls probability distributions for:
* **Tyre Deg:** Compound-specific pace loss.
* **Overtaking:** An empirical 6% probability when in DRS range.
* **DNF Risk:** Updated 2026 specific reliability faults (e.g., McLaren's 2.2x structural DNF multiplier from early rounds).
* **Launch:** Ferrari's documented Turn 1 turbo-spool advantage (Leclerc historically gains 1-2 positions off the line).

### 4. XGBoost Qualifying → Race Transfer (10% Weight)
**The Question:** How much does track position matter?
**The Method:** 400 trees evaluating historical 2022-2026 Suzuka finishes. It learns that clean air is absolute king at Suzuka and heavily penalizes anyone starting outside the top 3 on this narrow "Figure-8" layout.

### 5. Safety Car Probability (5% Weight)
**The Question:** Who benefits when the Safety Car inevitably deploys?
**The Method:** A Poisson process trained on 14 years of Suzuka data yields a 57.7% SC likelihood. The model punishes front-runners (who lose hard-earned gaps) and boosts medium-tyre midfield stretchers (who get a cheap pit stop).

---

## 🏆 The Japanese GP Prediction

**Ensemble Win Probabilities:**
1. 🥇 **Kimi Antonelli (Mercedes)** — 55.7% *(Pole sitter with the cleanest air)*
2. 🥈 **George Russell (Mercedes)** — 28.8% *(Reliant on the pit stop undercut)*
3. 🥉 **Oscar Piastri (McLaren)** — 5.1% *(High pace, held back by hardware risk)*
4. 🐎 **Charles Leclerc (Ferrari)** — 3.8% *(The Dark Horse with elite launch phase stats)*

**Where the models disagree:** Both the Bayesian model and the Tyre-Adjusted Monte Carlo deeply punish Max Verstappen for starting P11. While Red Bull fans might expect a trademark charge through the field, the active-aero overtaking models restrict him. P5 or P6 is his ceiling today.

## 📁 Repository Structure

* `main.py` — The primary orchestrator running the 5 models.
* `model_xgboost.py` / `model_bayesian.py` / `model_monte_carlo.py` / `model_tyre.py` / `model_safety_car.py` — The core ML logic.
* `generate_report_pdf.py` — Custom engine to generate the highly-formatted, F1-themed PDF report.
* `/output/` — Contains all 9 generated visualizations (Heatmaps, Posteriors, Strategy Charts).
* **`2026_Japanese_GP_Prediction_Report.pdf`** — The final 10-page analytical report.

## 🚀 Running It Yourself
```bash
# Clone the repository
git clone https://github.com/BasanthPR/2026-japanese-gp-prediction.git
cd 2026-japanese-gp-prediction

# Install requirements (make sure you have FastF1, PyMC, XGBoost, ReportLab)
pip install -r requirements.txt

# Run the 50,000 simulations and generate PDFs/Plots
python main.py
python generate_report_pdf.py
```

*Built for the intersection of Machine Learning and Formula 1 Strategy.*
