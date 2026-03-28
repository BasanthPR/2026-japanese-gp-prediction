#!/usr/bin/env python3
"""
generate_report_pdf.py
Standalone PDF generator for the 2026 F1 Japanese GP Prediction Report.
F1-themed, dark mode, embeds all 9 visualizations + full methodology.
"""

import os
import sys

# ── Try importing ReportLab; install if missing ──
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm, mm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY, TA_RIGHT
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Image,
        Table, TableStyle, PageBreak, HRFlowable, KeepTogether,
    )
    from reportlab.lib.colors import HexColor, white, black
except ImportError:
    print("reportlab not found. Installing...")
    os.system(f"{sys.executable} -m pip install reportlab")
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm, mm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY, TA_RIGHT
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Image,
        Table, TableStyle, PageBreak, HRFlowable, KeepTogether,
    )
    from reportlab.lib.colors import HexColor, white, black

# ── Paths ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'output')
PDF_PATH = os.path.join(SCRIPT_DIR, '2026_Japanese_GP_Prediction_Report.pdf')

# ── F1 Theme Colors ──
BG_DARK     = HexColor('#0d0d1a')
BG_CARD     = HexColor('#1a1a2e')
BG_ROW_ALT  = HexColor('#16213e')
ACCENT_RED  = HexColor('#e8002d')
ACCENT_GOLD = HexColor('#FFD700')
LIGHT_GRAY  = HexColor('#cccccc')
MID_GRAY    = HexColor('#888888')
TEXT_WHITE   = white
GRID_LINE   = HexColor('#333355')

# ── Team Colors ──
TEAM_COLORS = {
    'Mercedes': '#27F4D2', 'Ferrari': '#E8002D', 'McLaren': '#FF8000',
    'Red Bull': '#3671C6', 'Racing Bulls': '#6692FF', 'Alpine': '#0093CC',
    'Williams': '#64C4FF', 'Audi': '#888888', 'Haas': '#B6BABD',
    'Aston Martin': '#229971', 'Cadillac': '#CC0000',
}

# ── Grid & Results Data ──
QUALIFYING_GRID = {
    1: ('Kimi Antonelli', 'Mercedes', 88.778, 0.000),
    2: ('George Russell', 'Mercedes', 89.076, 0.298),
    3: ('Oscar Piastri', 'McLaren', 89.132, 0.354),
    4: ('Charles Leclerc', 'Ferrari', 89.405, 0.627),
    5: ('Lando Norris', 'McLaren', 89.409, 0.631),
    6: ('Lewis Hamilton', 'Ferrari', 89.567, 0.789),
    7: ('Pierre Gasly', 'Alpine', 89.691, 0.913),
    8: ('Isack Hadjar', 'Red Bull', 89.978, 1.200),
    9: ('Gabriel Bortoleto', 'Audi', 90.274, 1.496),
    10: ('Arvid Lindblad', 'Racing Bulls', 90.319, 1.541),
    11: ('Max Verstappen', 'Red Bull', 89.992, 1.214),
    12: ('Esteban Ocon', 'Haas', 90.039, 1.261),
    13: ('Nico Hulkenberg', 'Audi', 90.108, 1.330),
    14: ('Liam Lawson', 'Racing Bulls', 90.225, 1.447),
    15: ('Franco Colapinto', 'Alpine', 90.357, 1.579),
    16: ('Carlos Sainz', 'Williams', 90.763, 1.985),
    17: ('Alexander Albon', 'Williams', 89.951, 1.173),
    18: ('Oliver Bearman', 'Haas', 89.953, 1.175),
    19: ('Sergio Perez', 'Cadillac', 91.069, 2.291),
    20: ('Valtteri Bottas', 'Cadillac', 91.193, 2.415),
    21: ('Fernando Alonso', 'Aston Martin', 91.509, 2.731),
    22: ('Lance Stroll', 'Aston Martin', 92.783, 3.005),
}

ENSEMBLE_RESULTS = [
    ('Kimi Antonelli', 'Mercedes', 55.7),
    ('George Russell', 'Mercedes', 28.8),
    ('Oscar Piastri', 'McLaren', 5.1),
    ('Charles Leclerc', 'Ferrari', 3.8),
    ('Lando Norris', 'McLaren', 0.9),
    ('Lewis Hamilton', 'Ferrari', 0.8),
    ('Franco Colapinto', 'Alpine', 0.4),
    ('Liam Lawson', 'Racing Bulls', 0.3),
    ('Pierre Gasly', 'Alpine', 0.3),
    ('Nico Hulkenberg', 'Audi', 0.3),
    ('Lance Stroll', 'Aston Martin', 0.3),
    ('Esteban Ocon', 'Haas', 0.3),
    ('Fernando Alonso', 'Aston Martin', 0.3),
    ('Max Verstappen', 'Red Bull', 0.3),
    ('Valtteri Bottas', 'Cadillac', 0.3),
    ('Sergio Perez', 'Cadillac', 0.3),
    ('Oliver Bearman', 'Haas', 0.3),
    ('Alexander Albon', 'Williams', 0.3),
    ('Carlos Sainz', 'Williams', 0.3),
    ('Isack Hadjar', 'Red Bull', 0.2),
    ('Gabriel Bortoleto', 'Audi', 0.2),
    ('Arvid Lindblad', 'Racing Bulls', 0.2),
]

CHAMPIONSHIP_STANDINGS = [
    ('George Russell', 51), ('Kimi Antonelli', 47), ('Charles Leclerc', 34),
    ('Lewis Hamilton', 33), ('Oliver Bearman', 17), ('Lando Norris', 15),
    ('Pierre Gasly', 9), ('Max Verstappen', 8), ('Liam Lawson', 8),
    ('Arvid Lindblad', 4), ('Isack Hadjar', 4), ('Oscar Piastri', 3),
    ('Carlos Sainz', 2), ('Gabriel Bortoleto', 2), ('Franco Colapinto', 1),
]


def build_pdf():
    """Build the full F1-themed PDF report."""

    W, H = A4  # 595.27 x 841.89 pts

    def on_page(canvas, doc):
        """Draw dark background + footer on every page."""
        canvas.saveState()
        canvas.setFillColor(BG_DARK)
        canvas.rect(0, 0, W, H, fill=True, stroke=False)
        # Footer
        canvas.setFillColor(MID_GRAY)
        canvas.setFont('Helvetica', 7)
        canvas.drawString(2 * cm, 1 * cm,
                          "2026 F1 Japanese GP Prediction System  |  5-Model ML Ensemble  |  Suzuka Circuit")
        canvas.drawRightString(W - 2 * cm, 1 * cm, f"Page {doc.page}")
        # Top accent stripe
        canvas.setFillColor(ACCENT_RED)
        canvas.rect(0, H - 4 * mm, W, 4 * mm, fill=True, stroke=False)
        canvas.restoreState()

    doc = SimpleDocTemplate(
        PDF_PATH, pagesize=A4,
        rightMargin=2 * cm, leftMargin=2 * cm,
        topMargin=2.5 * cm, bottomMargin=2 * cm,
    )

    styles = getSampleStyleSheet()

    # ── Custom Styles ──
    S_TITLE = ParagraphStyle('F1Title', parent=styles['Title'],
        fontSize=30, textColor=TEXT_WHITE, alignment=TA_CENTER,
        spaceAfter=8, fontName='Helvetica-Bold', leading=36)
    S_SUBTITLE = ParagraphStyle('F1Sub', parent=styles['Normal'],
        fontSize=14, textColor=LIGHT_GRAY, alignment=TA_CENTER, spaceAfter=4)
    S_HEADING = ParagraphStyle('F1H1', parent=styles['Heading1'],
        fontSize=18, textColor=ACCENT_RED, fontName='Helvetica-Bold',
        spaceBefore=16, spaceAfter=8)
    S_SUBHEAD = ParagraphStyle('F1H2', parent=styles['Heading2'],
        fontSize=13, textColor=ACCENT_GOLD, fontName='Helvetica-Bold',
        spaceBefore=10, spaceAfter=4)
    S_BODY = ParagraphStyle('F1Body', parent=styles['Normal'],
        fontSize=10, textColor=HexColor('#dddddd'), spaceAfter=6,
        leading=15, alignment=TA_JUSTIFY)
    S_BODY_SM = ParagraphStyle('F1BodySm', parent=S_BODY, fontSize=9, leading=13)
    S_CAP = ParagraphStyle('F1Cap', parent=S_BODY,
        fontSize=9, textColor=LIGHT_GRAY, alignment=TA_CENTER, spaceAfter=10)
    S_ACCENT = ParagraphStyle('F1Acc', parent=S_BODY,
        fontSize=11, textColor=ACCENT_GOLD, alignment=TA_CENTER, spaceAfter=8)

    TABLE_BASE = TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), ACCENT_RED),
        ('BACKGROUND', (0, 1), (-1, -1), BG_CARD),
        ('TEXTCOLOR', (0, 0), (-1, -1), TEXT_WHITE),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, GRID_LINE),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [BG_CARD, BG_ROW_ALT]),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ])

    story = []

    def hr():
        story.append(HRFlowable(width='100%', thickness=1, color=ACCENT_RED))
        story.append(Spacer(1, 0.3 * cm))

    def add_plot(filename, caption, w=16.5, h=8.2):
        path = os.path.join(OUTPUT_DIR, filename)
        if os.path.exists(path):
            img = Image(path, width=w * cm, height=h * cm)
            story.append(img)
        else:
            story.append(Paragraph(f"[Plot: {caption} — not found]", S_BODY))
        story.append(Paragraph(f"<i>{caption}</i>", S_CAP))

    # ═══════════════════════════════════════════════════════════
    # PAGE 1 — COVER
    # ═══════════════════════════════════════════════════════════
    story.append(Spacer(1, 4 * cm))
    story.append(Paragraph("2026 F1 JAPANESE GRAND PRIX", S_TITLE))
    story.append(Paragraph("PREDICTION REPORT", S_TITLE))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("Suzuka Circuit, Japan  |  March 29, 2026  |  Race 3", S_SUBTITLE))
    story.append(Spacer(1, 1.5 * cm))
    hr()
    story.append(Paragraph("5-Model ML Ensemble Prediction System", S_ACCENT))
    story.append(Paragraph(
        "Bayesian Hierarchical (35%)  ·  Monte Carlo 50K (30%)  ·  "
        "Tyre-Adjusted MC (20%)  ·  XGBoost (10%)  ·  Safety Car (5%)", S_BODY_SM))
    story.append(Spacer(1, 1.5 * cm))

    # Cover summary table
    cover_data = [
        ['Predicted Winner', 'Kimi Antonelli', '55.7%'],
        ['Circuit', 'Suzuka International Racing Course', '53 laps / 5.807 km'],
        ['Safety Car Prob.', '57.7%', 'Historical + 2026 adjustment'],
        ['Models Trained', '5-model ensemble', '~7,749 laps ingested'],
        ['Simulations', '50,000 Monte Carlo', 'Full lap-by-lap physics'],
    ]
    ct = Table(cover_data, colWidths=[5 * cm, 7 * cm, 5 * cm])
    ct.setStyle(TABLE_BASE)
    story.append(ct)
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════
    # PAGE 2 — EXECUTIVE SUMMARY + WIN PROBABILITIES
    # ═══════════════════════════════════════════════════════════
    story.append(Paragraph("EXECUTIVE SUMMARY", S_HEADING))
    hr()
    story.append(Paragraph(
        "Our ensemble predicts a dominant <b>Mercedes 1-2</b> at Suzuka, with Kimi Antonelli "
        "converting pole position into victory at 55.7% probability. George Russell holds "
        "a strong 28.8% from P2 — his only realistic attack being a pit-stop undercut through "
        "the critical Lap 14-17 window. Oscar Piastri completes the predicted podium at 5.1%, "
        "kept in check by McLaren's elevated reliability risk.",
        S_BODY))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(
        "Charles Leclerc (3.8%) is the highest-value dark horse: Ferrari's documented Turn 1 "
        "launch advantage — Hamilton went from P9 to the race lead at China — gives Leclerc a "
        "genuine shot at splitting the Mercedes lockout on Lap 1. Max Verstappen's P11 grid slot "
        "is mathematically devastating at a track where clean air is everything, and the model "
        "projects his most likely finish as P5-P6, not a podium.",
        S_BODY))
    story.append(Spacer(1, 0.5 * cm))

    add_plot('plot_01_win_probability.png',
             'Fig 1: Ensemble Win Probability by Driver (all 22 drivers)')
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════
    # PAGE 3 — QUALIFYING GRID + CHAMPIONSHIP
    # ═══════════════════════════════════════════════════════════
    story.append(Paragraph("QUALIFYING GRID & CHAMPIONSHIP CONTEXT", S_HEADING))
    hr()

    story.append(Paragraph("2026 Japanese GP Qualifying — Final Grid", S_SUBHEAD))
    grid_data = [['Pos', 'Driver', 'Team', 'Q-Time', 'Gap to Pole']]
    for pos in range(1, 23):
        d, team, qt, gap = QUALIFYING_GRID[pos]
        gap_str = f"+{gap:.3f}s" if gap > 0 else "POLE"
        grid_data.append([f"P{pos}", d, team, f"1:{qt:.3f}" if qt < 90 else f"1:{qt:.3f}", gap_str])

    gt = Table(grid_data, colWidths=[1.5*cm, 5*cm, 4*cm, 3*cm, 3*cm])
    gt.setStyle(TABLE_BASE)
    story.append(gt)
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph("Championship Standings (after R2 China)", S_SUBHEAD))
    ch_data = [['Pos', 'Driver', 'Points']]
    for i, (d, pts) in enumerate(CHAMPIONSHIP_STANDINGS, 1):
        ch_data.append([f"P{i}", d, str(pts)])
    cht = Table(ch_data, colWidths=[2*cm, 8*cm, 3*cm])
    cht.setStyle(TABLE_BASE)
    story.append(cht)
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════
    # PAGE 4 — MODEL 1: BAYESIAN HIERARCHICAL
    # ═══════════════════════════════════════════════════════════
    story.append(Paragraph("MODEL 1: BAYESIAN HIERARCHICAL PACE MODEL", S_HEADING))
    story.append(Paragraph("Weight: 35%  |  Method: PyMC MCMC / Scipy Ridge Fallback", S_SUBTITLE))
    hr()

    story.append(Paragraph("<b>The Concept</b>", S_SUBHEAD))
    story.append(Paragraph(
        "Every lap time we observe during Free Practice is the sum of three hidden contributions: "
        "the circuit's intrinsic character (Suzuka is fast, flowing, high-energy), the car's pace "
        "(how aerodynamically efficient is this package?), and the driver's personal contribution "
        "(their ability to extract pace on the limit). The Bayesian model separates these.", S_BODY))

    story.append(Paragraph("<b>The Mathematics</b>", S_SUBHEAD))
    story.append(Paragraph(
        "Formally: <b>pace = circuit_intercept + α<sub>constructor</sub> + β<sub>driver</sub> + ε</b>. "
        "The constructor effects (α) and driver effects (β) are estimated simultaneously via "
        "Markov-Chain Monte Carlo sampling. We use <b>Non-Centered Parameterization</b> (NCP), "
        "meaning instead of sampling α directly, we sample a unit-normal offset and scale it: "
        "α = μ<sub>hp</sub> + offset × σ<sub>hp</sub>. This geometric reparameterization eliminates "
        "Neal's funnel — a pathological sampling geometry that causes MCMC chains to collapse "
        "in hierarchical models.", S_BODY))

    story.append(Paragraph("<b>What It Tells Us</b>", S_SUBHEAD))
    story.append(Paragraph(
        "The constructor-vs-driver decomposition is the most genuinely interesting output. Drivers "
        "like Bottas and Perez show driver contributions dominating (~90%), meaning the model infers "
        "their deficit is mostly the car, not them personally. Between Verstappen and Hadjar "
        "(same Red Bull car, different drivers), the Bayesian decomposition quantifies exactly "
        "how much of RB's qualifying deficit is chassis and how much is the rookie.", S_BODY))
    story.append(Spacer(1, 0.3 * cm))

    add_plot('plot_03_constructor_vs_driver_decomposition.png',
             'Fig 2: Bayesian Car vs. Driver Pace Decomposition')
    story.append(Spacer(1, 0.3 * cm))
    add_plot('plot_08_bayesian_posteriors.png',
             'Fig 3: Posterior Pace Distributions by Driver')
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════
    # PAGE 5 — MODEL 2: TYRE DEGRADATION
    # ═══════════════════════════════════════════════════════════
    story.append(Paragraph("MODEL 2: TYRE DEGRADATION ENGINE", S_HEADING))
    story.append(Paragraph("Calibrated from 5 years of historical Suzuka data + 2026 FP runs", S_SUBTITLE))
    hr()

    story.append(Paragraph("<b>The Concept</b>", S_SUBHEAD))
    story.append(Paragraph(
        "Tyre behaviour is the hidden variable in every F1 race. We extract per-compound "
        "degradation rates using linear + quadratic regression on fuel-corrected stint lap "
        "times from Suzuka races 2021-2024. Safety car laps are filtered via a +15s median "
        "filter, pit-in/out laps are removed, and IQR-based outlier removal cleans the data.", S_BODY))

    tyre_data = [
        ['Compound', 'Degradation Rate', 'Cliff Lap', 'Notes'],
        ['Soft', '88 ms/lap', 'Lap 12', '+35% graining adj. for 2026 resurface'],
        ['Medium', '20 ms/lap', '—', 'Optimal race window: 18-24 laps'],
        ['Hard', '5 ms/lap', '—', 'Minimal deg, Suzuka-suited'],
    ]
    tt = Table(tyre_data, colWidths=[3*cm, 4*cm, 2.5*cm, 7*cm])
    tt.setStyle(TABLE_BASE)
    story.append(tt)
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("<b>The 2026 Graining Factor</b>", S_SUBHEAD))
    story.append(Paragraph(
        "Suzuka's full resurfacing for 2026 (Sectors 2 and 3) means fresh, low-grip asphalt — "
        "the exact conditions that promote front-tyre graining. A <b>1.35× multiplier</b> on the "
        "Soft slope captures the expected early-stint degradation burst before the surface rubbers "
        "in around Lap 12-15. This compresses the theoretical Soft pit window from Laps 20-23 "
        "down to Laps 12-16 — a 7-lap shift with massive strategic implications for anyone "
        "starting on Softs.", S_BODY))
    story.append(Spacer(1, 0.3 * cm))

    add_plot('plot_04_tyre_degradation_curves.png',
             'Fig 4: Tyre Degradation Curves (Soft / Medium / Hard) with Graining Cliff')
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════
    # PAGE 6 — MODEL 3: MONTE CARLO
    # ═══════════════════════════════════════════════════════════
    story.append(Paragraph("MODEL 3: MONTE CARLO RACE SIMULATOR", S_HEADING))
    story.append(Paragraph("50,000 full-race simulations  |  Weight: 30%", S_SUBTITLE))
    hr()

    story.append(Paragraph("<b>The Concept</b>", S_SUBHEAD))
    story.append(Paragraph(
        "The Monte Carlo simulator is the ultimate arbiter. Each of 50,000 simulations runs "
        "a complete 53-lap race, drawing random events from calibrated probability distributions "
        "every single lap. The output is not a single prediction — it is a full probability "
        "distribution over every possible race outcome.", S_BODY))

    story.append(Paragraph("<b>What It Models Per Lap</b>", S_SUBHEAD))
    mc_items = [
        "<b>DNF probability:</b> Per-driver, per-lap retirement risk. McLaren carries a 2.2× "
        "multiplier (3 non-starters/retirements in 4 car-race starts in 2026). Red Bull carries "
        "1.6× (Verstappen's unresolved ERS cooling fault from China).",
        "<b>Tyre degradation:</b> Compound-specific pace loss applied every lap, matching the "
        "historical degradation curves with per-lap noise injection.",
        "<b>Fuel correction:</b> 0.03s/lap removed as fuel burns off over 53 laps.",
        "<b>Overtaking:</b> 6% probability per DRS-range encounter — deliberately conservative "
        "for the 2026 active aero regulations which reduce overtaking windows.",
        "<b>Ferrari launch advantage:</b> Explicitly modelled. Leclerc gains 1-2 positions at "
        "start with 85% probability; Hamilton gains 1-2 positions with 75% probability. Each "
        "position gained subtracts 0.6s from cumulative race time.",
        "<b>Safety car:</b> 57.7% occurrence probability, with early (50%), mid-race (40%), "
        "and late (10%) deployment windows. The SC bunches the field and eliminates gap advantages.",
    ]
    for item in mc_items:
        story.append(Paragraph(f"• {item}", S_BODY_SM))
    story.append(Spacer(1, 0.3 * cm))

    add_plot('plot_05_strategy_window_chart.png',
             'Fig 5: Predicted Race Strategies — Pit Windows & Compound Sequences')
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════
    # PAGE 7 — MODEL 4 (XGBOOST) + MODEL 5 (SC)
    # ═══════════════════════════════════════════════════════════
    story.append(Paragraph("MODEL 4: XGBOOST QUALIFYING → RACE TRANSFER", S_HEADING))
    story.append(Paragraph("Weight: 10%  |  reg:squarederror, 400 trees", S_SUBTITLE))
    hr()

    story.append(Paragraph(
        "Qualifying order predicts race results — but imperfectly. XGBoost learns the transfer "
        "function between qualifying performance and race finishing position, trained on all "
        "historical Suzuka data plus the current 2026 season features. The model ingests 13 "
        "features including grid position, qualifying gap, FP2 race simulation pace, FP1 long-run "
        "pace, recent form, championship points, historical Suzuka averages, DNF rates, and data "
        "quality scores.", S_BODY))
    story.append(Paragraph(
        "Temporal weighting ensures the model prioritizes current-season signal: 2026 data gets "
        "3× weight, 2024 gets 1×, 2023 gets 0.6×, and older data fades. This is critical "
        "because the 2026 regulation revolution has reshuffled the competitive order so dramatically "
        "that pre-2025 Suzuka results are of limited predictive value.", S_BODY))
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph("MODEL 5: SAFETY CAR PROBABILITY ENGINE", S_HEADING))
    story.append(Paragraph("Weight: 5%  |  Logistic regression on 14 years of Suzuka data", S_SUBTITLE))
    hr()

    story.append(Paragraph(
        "Suzuka's tight run-offs and high-speed corners produce a historically elevated safety car "
        "rate. Our Poisson process model trained on 2010-2024 data computes <b>P(SC) = 57.7%</b>. "
        "The model then calculates who <i>benefits</i> most: frontrunners always lose expected "
        "value from a safety car (their hard-earned gaps evaporate), while midfield runners "
        "gain a free tyre change and field compression.", S_BODY))
    story.append(Spacer(1, 0.3 * cm))

    add_plot('plot_06_safety_car_impact.png',
             'Fig 6: Safety Car Expected Position Delta by Driver')
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════
    # PAGE 8 — MODEL AGREEMENT + PODIUM HEATMAP
    # ═══════════════════════════════════════════════════════════
    story.append(Paragraph("MODEL AGREEMENT & PODIUM PROBABILITIES", S_HEADING))
    hr()

    story.append(Paragraph(
        "Where all five models agree, our confidence is high. Where they disagree, the prediction "
        "carries genuine uncertainty. The agreement table below shows which models place each "
        "driver in the top 5 — and the podium heatmap visualizes the probability of each "
        "driver reaching P1, P2, or P3.", S_BODY))
    story.append(Spacer(1, 0.3 * cm))

    add_plot('plot_07_model_agreement.png',
             'Fig 7: Model Agreement — Which Models Agree on Each Driver\'s Predicted Position')
    story.append(Spacer(1, 0.3 * cm))
    add_plot('plot_02_podium_heatmap.png',
             'Fig 8: Podium Probability Heatmap (P1 / P2 / P3 for Top 10 Drivers)')
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════
    # PAGE 9 — VERSTAPPEN RECOVERY + FINAL TABLE
    # ═══════════════════════════════════════════════════════════
    story.append(Paragraph("VERSTAPPEN RECOVERY ANALYSIS", S_HEADING))
    hr()

    story.append(Paragraph(
        "Max Verstappen has never finished below P5 at Suzuka (P5 2019, P2 2021, P2 2022, "
        "P3 2023, P4 2024). But he starts this race from P11 — his worst Suzuka grid position "
        "in the turbo-hybrid era. The model runs every safety car scenario against his "
        "overtaking probability profile to compute his full finish distribution.", S_BODY))
    story.append(Paragraph(
        "With a strict 6% per-lap overtaking probability modelled for the 2026 active aero "
        "regulations, the simulation peaks his most likely finish around P5-P6. Even with an "
        "early safety car (his best scenario), the model computes his win probability at "
        "effectively 0%. His realistic ceiling is a podium dependent on multiple DNFs ahead. "
        "The Red Bull's unresolved ERS cooling fault adds a 1.6× DNF multiplier that further "
        "dampens his outlook.", S_BODY))
    story.append(Spacer(1, 0.3 * cm))

    add_plot('plot_09_verstappen_recovery.png',
             'Fig 9: Verstappen Finish Distribution from P11')
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════
    # PAGE 10 — FINAL ENSEMBLE PREDICTIONS
    # ═══════════════════════════════════════════════════════════
    story.append(Paragraph("FINAL ENSEMBLE PREDICTIONS", S_HEADING))
    hr()

    story.append(Paragraph(
        "The final blended output from all five models, weighted by theoretical grounding "
        "and real-time pace calibration quality:", S_BODY))
    story.append(Spacer(1, 0.3 * cm))

    ens_data = [['Pos', 'Driver', 'Team', 'Win %', 'Key Factor']]
    key_factors = {
        'Kimi Antonelli': 'Pole + fastest race pace + Mercedes reliability',
        'George Russell': 'P2 start, undercut is the only path to P1',
        'Oscar Piastri': 'Genuine pace, tempered by McLaren 2.2× DNF risk',
        'Charles Leclerc': 'Ferrari launch advantage from P4, dark horse',
        'Lando Norris': 'Fast car but McLaren reliability and P5 traffic',
        'Lewis Hamilton': 'Ferrari launch helps, pace limited from P6',
        'Max Verstappen': 'SC-dependent, P11 grid penalty is devastating',
    }
    for rank, (d, team, pct) in enumerate(ENSEMBLE_RESULTS, 1):
        factor = key_factors.get(d, '—')
        ens_data.append([f"P{rank}", d, team, f"{pct:.1f}%", factor])

    et = Table(ens_data, colWidths=[1.2*cm, 4.5*cm, 3.2*cm, 1.8*cm, 6.5*cm])
    et.setStyle(TABLE_BASE)
    story.append(et)
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph("THE RACE IN PLAIN ENGLISH", S_SUBHEAD))
    story.append(Paragraph(
        "Antonelli converts pole cleanly. The Soft starters behind him push hard in the opening "
        "laps to build a gap before the graining cliff at Lap 12. If the top four cover their "
        "tyres through Lap 12, the first pit cycle begins at Lap 14-17. Antonelli emerges on "
        "Mediums, still ahead. Piastri and Russell cover each other with the undercut window.", S_BODY))
    story.append(Paragraph(
        "The wild card is the safety car. There's a 58% chance one arrives. If it comes early "
        "(before Lap 10), Verstappen and other Medium starters who delayed their stop gain 2-3 "
        "positions and could potentially enter the top 5. If it comes mid-race (Lap 20-35), it "
        "could eliminate the strategic gap Antonelli has built and bunch everyone.", S_BODY))
    story.append(Paragraph(
        "Suzuka rewards qualifying. <b>The model gives 89.6% collective win probability to "
        "the top-3 qualifiers.</b> The 0.298s gap between P1 and P2 in qualifying is relatively "
        "large — that buffer, plus pit-stop timing, is likely to keep them in that order.",
        S_BODY))

    story.append(Spacer(1, 0.8 * cm))
    hr()
    story.append(Paragraph(
        "Data: FastF1 v3.x  |  Jolpica/Ergast API  |  2019-2024 Suzuka historical  |  "
        "2026 FP1-FP3 + Qualifying  |  Report generated March 28, 2026", S_CAP))

    # ── Build ──
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"\n✅ PDF saved: {PDF_PATH}")
    print(f"   Size: {os.path.getsize(PDF_PATH) / 1024:.1f} KB")


if __name__ == '__main__':
    build_pdf()
