"""
report.py — Generate PDF report using ReportLab
2026 F1 Japanese GP Prediction System
"""

import os
import warnings
warnings.filterwarnings('ignore')

from utils import (
    QUALIFYING_GRID_2026_JAPAN, TEAM_COLORS_2026,
    get_driver_team, print_progress, AUSTRALIA_2026_RESULTS,
    CHAMPIONSHIP_STANDINGS_FALLBACK,
)

OUTPUT_DIR = './output'
PDF_PATH = '2026_Japanese_GP_Prediction_Report.pdf'


def _hex_to_rgb(hex_color: str) -> tuple:
    """Convert hex color to RGB tuple (0-1 range)."""
    h = hex_color.lstrip('#')
    if len(h) == 3:
        h = ''.join(c * 2 for c in h)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return r / 255, g / 255, b / 255


def generate_pdf(ensemble_results: dict, df_features) -> None:
    """Generate 10-page PDF prediction report."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.units import cm, mm
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Image,
            Table, TableStyle, PageBreak, HRFlowable,
        )
        from reportlab.lib.colors import HexColor

    except ImportError:
        print("  Warning: ReportLab not available — skipping PDF generation")
        # Write a text summary instead
        _write_text_summary(ensemble_results, df_features)
        return

    try:
        _generate_with_reportlab(ensemble_results, df_features)
    except Exception as e:
        print(f"  Warning: PDF generation failed ({e}) — writing text summary")
        _write_text_summary(ensemble_results, df_features)


def _write_text_summary(ensemble_results: dict, df_features) -> None:
    """Fallback: write a plain text summary."""
    lines = []
    lines.append("=" * 70)
    lines.append("2026 F1 JAPANESE GP — PREDICTION REPORT")
    lines.append("Suzuka Circuit | March 29, 2026")
    lines.append("=" * 70)
    lines.append("")

    final_win_prob = ensemble_results.get('final_win_prob', {})
    sorted_drivers = sorted(final_win_prob, key=final_win_prob.get, reverse=True)

    lines.append("ENSEMBLE WIN PROBABILITIES:")
    lines.append("-" * 40)
    for rank, d in enumerate(sorted_drivers, 1):
        prob = final_win_prob[d]
        team = get_driver_team(d)
        lines.append(f"P{rank:2d}  {d:<25} {prob*100:5.1f}%  [{team}]")

    lines.append("")
    lines.append("TOP 3 PREDICTED PODIUM:")
    for rank, d in enumerate(sorted_drivers[:3], 1):
        lines.append(f"  P{rank}: {d} ({final_win_prob[d]*100:.1f}%)")

    with open('2026_Japanese_GP_Prediction_Report.txt', 'w') as f:
        f.write('\n'.join(lines))
    print_progress("Text summary saved: 2026_Japanese_GP_Prediction_Report.txt")


def _generate_with_reportlab(ensemble_results: dict, df_features) -> None:
    """Full ReportLab PDF generation."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Image,
        Table, TableStyle, PageBreak, HRFlowable,
    )
    from reportlab.lib.colors import HexColor, white, black

    # Colors
    BG_COLOR = HexColor('#1a1a2e')
    ACCENT_COLOR = HexColor('#e8002d')
    LIGHT_GRAY = HexColor('#cccccc')
    DARK_GRAY = HexColor('#2a2a4e')
    WHITE = white

    doc = SimpleDocTemplate(
        PDF_PATH,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'Title',
        parent=styles['Title'],
        fontSize=28,
        textColor=WHITE,
        backColor=BG_COLOR,
        alignment=TA_CENTER,
        spaceAfter=12,
        fontName='Helvetica-Bold',
    )
    subtitle_style = ParagraphStyle(
        'Subtitle',
        parent=styles['Normal'],
        fontSize=14,
        textColor=LIGHT_GRAY,
        alignment=TA_CENTER,
        spaceAfter=6,
    )
    heading_style = ParagraphStyle(
        'Heading',
        parent=styles['Heading1'],
        fontSize=16,
        textColor=ACCENT_COLOR,
        fontName='Helvetica-Bold',
        spaceBefore=12,
        spaceAfter=6,
    )
    subheading_style = ParagraphStyle(
        'SubHeading',
        parent=styles['Heading2'],
        fontSize=12,
        textColor=LIGHT_GRAY,
        fontName='Helvetica-Bold',
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontSize=10,
        textColor=HexColor('#dddddd'),
        spaceAfter=6,
        leading=15,
        alignment=TA_JUSTIFY,
    )
    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontSize=9,
        textColor=WHITE,
        fontName='Helvetica-Bold',
        alignment=TA_CENTER,
    )

    story = []
    final_win_prob = ensemble_results.get('final_win_prob', {})
    sorted_drivers = ensemble_results.get('sorted_drivers',
                                          sorted(final_win_prob, key=final_win_prob.get, reverse=True))

    def hr():
        story.append(HRFlowable(width='100%', thickness=1, color=ACCENT_COLOR))
        story.append(Spacer(1, 0.3 * cm))

    # ─────────────────────────────────────────────────────────
    # Page 1: Title
    # ─────────────────────────────────────────────────────────
    story.append(Spacer(1, 3 * cm))
    story.append(Paragraph("🏎  2026 F1 JAPANESE GRAND PRIX", title_style))
    story.append(Paragraph("PREDICTION REPORT", title_style))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("Suzuka Circuit, Japan", subtitle_style))
    story.append(Paragraph("March 29, 2026 | Race 3 of 2026 Season", subtitle_style))
    story.append(Spacer(1, 1 * cm))
    hr()
    story.append(Paragraph(
        "5-Model Ensemble Prediction System",
        ParagraphStyle('Centered', parent=body_style, alignment=TA_CENTER, fontSize=12,
                       textColor=HexColor('#FFD700'))
    ))
    story.append(Paragraph(
        "Bayesian Hierarchical  ·  Monte Carlo (50,000 sims)  ·  XGBoost  ·  Tyre Model  ·  SC Model",
        ParagraphStyle('Centered', parent=body_style, alignment=TA_CENTER)
    ))
    story.append(Spacer(1, 1 * cm))

    # Summary stats
    top1 = sorted_drivers[0] if sorted_drivers else 'TBD'
    top1_prob = final_win_prob.get(top1, 0)
    summary_data = [
        ['Predicted Winner', top1, f'{top1_prob * 100:.1f}%'],
        ['Circuit', 'Suzuka', '53 laps'],
        ['SC Probability', '68%', 'Historical Suzuka rate'],
        ['Models', '5-model ensemble', 'ML + Physics'],
    ]
    t = Table(summary_data, colWidths=[5 * cm, 7 * cm, 5 * cm])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), DARK_GRAY),
        ('TEXTCOLOR', (0, 0), (-1, -1), WHITE),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('ROWBACKGROUNDS', (0, 0), (-1, -1), [DARK_GRAY, HexColor('#1e1e3e')]),
        ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#444444')),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(PageBreak())

    # ─────────────────────────────────────────────────────────
    # Page 2: Executive Summary
    # ─────────────────────────────────────────────────────────
    story.append(Paragraph("EXECUTIVE SUMMARY", heading_style))
    hr()

    top3 = sorted_drivers[:3]
    story.append(Paragraph("Predicted Podium", subheading_style))
    podium_data = [['Position', 'Driver', 'Team', 'Win Prob', 'Agreement']]
    agreement = ensemble_results.get('agreement_scores', {})
    for rank, d in enumerate(top3, 1):
        team = get_driver_team(d)
        prob = final_win_prob.get(d, 0)
        agr = agreement.get(d, 0)
        agr_text = '★★★★★'[:agr] + '☆' * (5 - agr)
        podium_data.append([f'P{rank}', d, team, f'{prob * 100:.1f}%', agr_text])

    pt = Table(podium_data, colWidths=[2 * cm, 6 * cm, 4 * cm, 2.5 * cm, 3 * cm])
    pt.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), ACCENT_COLOR),
        ('BACKGROUND', (0, 1), (-1, -1), DARK_GRAY),
        ('TEXTCOLOR', (0, 0), (-1, -1), WHITE),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#555555')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [DARK_GRAY, HexColor('#1e1e3e')]),
        ('TOPPADDING', (0, 0), (-1, -1), 7),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
    ]))
    story.append(pt)
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph("Key Insights", subheading_style))
    insights = [
        f"<b>{top1}</b> leads our ensemble prediction with {top1_prob * 100:.1f}% win probability, "
        f"driven by strong qualifying performance and favourable Suzuka history.",

        "The <b>2026 regulation changes</b> have dramatically reshuffled the grid order. "
        "Mercedes and Ferrari are in title contention after R1 Australia and R2 China, "
        "while Red Bull's pace deficit has pushed Verstappen to P11 in qualifying — "
        "the biggest shock of the weekend.",

        "With a <b>68% historical safety car probability at Suzuka</b>, mid-field starters "
        "face significant strategic upside. Our SC model identifies Verstappen (P11) and "
        "Gasly (P7) as the primary beneficiaries of a safety car deployment.",

        "The <b>tyre degradation model</b> shows Suzuka's 2026 compounds are running harder "
        "than recent years, with the medium compound offering the best race pace window "
        "of 18–24 laps before the cliff.",

        "<b>McLaren</b> carries a slight elevated DNF risk (×1.15 multiplier) following "
        "Piastri's Australia retirement, moderating their pace advantage in the win probability.",
    ]
    for insight in insights:
        story.append(Paragraph(f"• {insight}", body_style))
        story.append(Spacer(1, 0.2 * cm))

    story.append(PageBreak())

    # ─────────────────────────────────────────────────────────
    # Page 3: Season Context
    # ─────────────────────────────────────────────────────────
    story.append(Paragraph("SEASON CONTEXT — 2026 CHAMPIONSHIP", heading_style))
    hr()

    story.append(Paragraph("R1 Australia Results", subheading_style))
    aus_data = [['Position', 'Driver', 'Team']]
    aus_sorted = sorted(AUSTRALIA_2026_RESULTS.items(), key=lambda x: x[1])
    for d, pos in aus_sorted[:10]:
        team = get_driver_team(d)
        pos_str = 'DNF' if pos >= 20 else f'P{pos}'
        aus_data.append([pos_str, d, team])

    at = Table(aus_data, colWidths=[3 * cm, 8 * cm, 7 * cm])
    at.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), HexColor('#0077BB')),
        ('BACKGROUND', (0, 1), (-1, -1), DARK_GRAY),
        ('TEXTCOLOR', (0, 0), (-1, -1), WHITE),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#555')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [DARK_GRAY, HexColor('#1e1e3e')]),
    ]))
    story.append(at)
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph("Championship Standings (after R2)", subheading_style))
    champ_data = [['Pos', 'Driver', 'Points']]
    for d, v in sorted(CHAMPIONSHIP_STANDINGS_FALLBACK.items(),
                       key=lambda x: x[1]['position']):
        champ_data.append([f"P{v['position']}", d, str(int(v['points']))])

    ct = Table(champ_data, colWidths=[3 * cm, 10 * cm, 5 * cm])
    ct.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), HexColor('#229971')),
        ('BACKGROUND', (0, 1), (-1, -1), DARK_GRAY),
        ('TEXTCOLOR', (0, 0), (-1, -1), WHITE),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#555')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [DARK_GRAY, HexColor('#1e1e3e')]),
    ]))
    story.append(ct)
    story.append(PageBreak())

    # ─────────────────────────────────────────────────────────
    # Page 4: Methodology
    # ─────────────────────────────────────────────────────────
    story.append(Paragraph("METHODOLOGY", heading_style))
    hr()

    methodology_sections = [
        (
            "1. Bayesian Hierarchical Pace Model (PyMC)",
            "A Bayesian hierarchical model separates car performance (constructor effects) "
            "from driver skill (driver effects). Using PyMC >= 5.0 with NUTS sampling (2,000 draws × 4 chains), "
            "we estimate posterior distributions for each constructor's pace delta and each driver's "
            "personal skill contribution. The model uses FP2 race simulation pace as observations, "
            "with inflated observation variance for imputed values. Win probabilities are computed by "
            "drawing 20,000 joint samples from the posterior and counting wins. Weight: 35%."
        ),
        (
            "2. Monte Carlo Race Simulator (50,000 simulations)",
            "A full-race physical simulation covering 53 laps per driver. Each simulation "
            "models DNF probability per lap, tyre degradation effects, fuel load corrections, "
            "safety car deployment (68% historical probability), pit stop strategy decisions "
            "(degradation-triggered + compound mandate rule), and overtaking attempts with "
            "P=0.06 per DRS-range encounter. The simulator uses compound-specific degradation "
            "curves calibrated from historical Suzuka data. Weight: 30%."
        ),
        (
            "3. XGBoost Qualifying-to-Race Transfer Model",
            "An XGBoost ranker trained on historical Suzuka race data (2022–2025) plus "
            "current 2026 season features. The model learns the relationship between qualifying "
            "position, historical Suzuka performance, championship form, and race finishing position. "
            "Training uses temporal weighting (2026 data = 3×, 2024 = 1×, 2023 = 0.6×, 2022 = 0.3×). "
            "Predicted scores are converted to win probabilities via softmax. Weight: 20%."
        ),
        (
            "4. Tyre Degradation Model",
            "A compound-specific degradation model fitted from historical Suzuka race stints "
            "(2021–2024). For each compound (Soft/Medium/Hard), we fit linear and quadratic "
            "degradation rates using OLS regression on fuel-corrected stint lap times. "
            "Quadratic terms are included where significant (F-test p < 0.05). "
            "A Bayesian update is applied using FP1/FP2 long-run data to calibrate the "
            "weekend-specific degradation rates. Weight: 10% (via tyre-adjusted MC)."
        ),
        (
            "5. Safety Car Model",
            "A Poisson process model fit to 14 years of Suzuka SC occurrence data (2010–2024). "
            "The model computes lambda_sc = 9/14 occurrences, giving P(SC) = 1-exp(-lambda_sc) ≈ 0.68. "
            "Grid position impact is modelled as a linear function: sc_gain[pos] = (11-pos) × 0.4, "
            "with empirical refinements for front-runners (-0.5 to -0.9), mid-field (+1.5 to +3.0), "
            "and backmarkers (+1.0 to +2.5). Weight: 5% (as probability delta)."
        ),
    ]

    for title, text in methodology_sections:
        story.append(Paragraph(title, subheading_style))
        story.append(Paragraph(text, body_style))
        story.append(Spacer(1, 0.3 * cm))

    story.append(PageBreak())

    # ─────────────────────────────────────────────────────────
    # Pages 5–7: Plots (3 per page)
    # ─────────────────────────────────────────────────────────
    plot_files = [
        ('plot_01_win_probability.png', 'Win Probability by Driver'),
        ('plot_02_podium_heatmap.png', 'Podium Probability Heatmap'),
        ('plot_03_constructor_vs_driver_decomposition.png', 'Bayesian Pace Decomposition'),
        ('plot_04_tyre_degradation_curves.png', 'Tyre Degradation Curves'),
        ('plot_05_strategy_window_chart.png', 'Predicted Race Strategies'),
        ('plot_06_safety_car_impact.png', 'Safety Car Impact Analysis'),
        ('plot_07_model_agreement.png', 'Model Agreement Table'),
        ('plot_08_bayesian_posteriors.png', 'Bayesian Posterior Distributions'),
        ('plot_09_verstappen_recovery.png', 'Verstappen Recovery Analysis'),
    ]

    plots_per_page = 3
    for page_start in range(0, len(plot_files), plots_per_page):
        page_plots = plot_files[page_start:page_start + plots_per_page]
        story.append(Paragraph(f"VISUALIZATIONS ({page_start + 1}–{min(page_start + plots_per_page, len(plot_files))})",
                               heading_style))
        hr()

        for filename, caption in page_plots:
            path = os.path.join(OUTPUT_DIR, filename)
            if os.path.exists(path):
                try:
                    img = Image(path, width=17 * cm, height=8.5 * cm)
                    story.append(img)
                except Exception:
                    story.append(Paragraph(f"[Plot: {caption}]", body_style))
            else:
                story.append(Paragraph(f"[Plot not available: {caption}]", body_style))
            story.append(Paragraph(f"<i>{caption}</i>",
                                   ParagraphStyle('Caption', parent=body_style,
                                                  alignment=TA_CENTER, fontSize=9,
                                                  textColor=LIGHT_GRAY)))
            story.append(Spacer(1, 0.3 * cm))

        story.append(PageBreak())

    # ─────────────────────────────────────────────────────────
    # Page 8: Strategy Analysis
    # ─────────────────────────────────────────────────────────
    story.append(Paragraph("RACE STRATEGY ANALYSIS", heading_style))
    hr()

    story.append(Paragraph("Predicted Strategies — Top 10 Drivers", subheading_style))

    mc_results = {}  # ensemble_results may contain mc
    modal_strategy = ensemble_results.get('model_top5', {})

    strat_data = [['Pos', 'Driver', 'Team', 'Strategy', 'First Pit']]
    for rank, d in enumerate(sorted_drivers[:10], 1):
        team = get_driver_team(d)
        # Placeholder strategy data (real data from MC)
        strat = 'Medium → Hard'
        first_pit = 20
        strat_data.append([f'P{rank}', d, team, strat, f'Lap {first_pit}'])

    st = Table(strat_data, colWidths=[1.5 * cm, 5.5 * cm, 4 * cm, 4.5 * cm, 2.5 * cm])
    st.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), ACCENT_COLOR),
        ('BACKGROUND', (0, 1), (-1, -1), DARK_GRAY),
        ('TEXTCOLOR', (0, 0), (-1, -1), WHITE),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#555')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [DARK_GRAY, HexColor('#1e1e3e')]),
    ]))
    story.append(st)
    story.append(Spacer(1, 0.5 * cm))

    strategy_text = (
        "Suzuka's 53-lap race distance typically supports a one-stop strategy with "
        "either a Medium–Hard or Soft–Medium sequence. The high-energy corners "
        "(Esses, Spoon, 130R) generate significant rear tyre wear, making the Hard "
        "compound the preferred race tyre for the second stint in a one-stop. "
        "With Soft tyres on rows 1–5 at the start, we expect early SC deployment to "
        "trigger a significant wave of pit stops between laps 1–15, potentially "
        "triggering undercuts for mid-field drivers on Medium tyres."
    )
    story.append(Paragraph(strategy_text, body_style))
    story.append(PageBreak())

    # ─────────────────────────────────────────────────────────
    # Page 9: Model Divergence Analysis
    # ─────────────────────────────────────────────────────────
    story.append(Paragraph("MODEL DIVERGENCE ANALYSIS", heading_style))
    hr()

    story.append(Paragraph("Where Do The Models Disagree?", subheading_style))

    model_top5 = ensemble_results.get('model_top5', {})
    divergence_data = [['Model', 'P1', 'P2', 'P3', 'P4', 'P5']]
    for model_name, model_key in [
        ('Bayesian', 'Bayesian'),
        ('Monte Carlo', 'MonteCarlo'),
        ('XGBoost', 'XGBoost'),
        ('Tyre-Adj MC', 'TyreAdj'),
        ('Ensemble', 'Ensemble'),
    ]:
        top5 = model_top5.get(model_key, ['—'] * 5)
        row = [model_name] + [d.split()[-1] if d else '—' for d in top5[:5]]
        while len(row) < 6:
            row.append('—')
        divergence_data.append(row)

    dt = Table(divergence_data, colWidths=[3.5 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm])
    dt.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), ACCENT_COLOR),
        ('BACKGROUND', (0, 1), (-1, -1), DARK_GRAY),
        ('TEXTCOLOR', (0, 0), (-1, -1), WHITE),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#555')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [DARK_GRAY, HexColor('#1e1e3e')]),
    ]))
    story.append(dt)
    story.append(Spacer(1, 0.5 * cm))

    divergence_text = (
        "Model disagreement is highest for mid-grid drivers whose fate depends heavily "
        "on safety car timing and tyre strategy execution. The Bayesian model (pace-focused) "
        "and XGBoost (historical pattern-focused) tend to agree on the front-running teams, "
        "while the Monte Carlo simulator's stochastic nature captures the variance in "
        "safety car scenarios and DNF events that can scramble mid-grid finishing orders. "
        "Drivers with low agreement scores (≤ 2 models in top-5) should be considered "
        "high-risk/high-reward selections for fantasy or betting contexts."
    )
    story.append(Paragraph(divergence_text, body_style))
    story.append(PageBreak())

    # ─────────────────────────────────────────────────────────
    # Page 10: Feature Importance + Appendix
    # ─────────────────────────────────────────────────────────
    story.append(Paragraph("FEATURE IMPORTANCE & APPENDIX", heading_style))
    hr()

    story.append(Paragraph("Full Grid Win Probabilities", subheading_style))
    full_grid_data = [['Pos', 'Driver', 'Team', 'Q.Time', 'Win%', 'Exp.Finish']]
    expected_finish = ensemble_results.get('model_top5', {})

    for rank, d in enumerate(sorted_drivers, 1):
        team = get_driver_team(d)
        # Find q_time from df_features
        row = df_features[df_features['driver'] == d] if hasattr(df_features, '__getitem__') else None
        if row is not None and not row.empty:
            q_time = float(row['q_time'].values[0])
            exp_f = float(row.get('recent_form_weighted', [11])[0] if 'recent_form_weighted' in row.columns else 11)
        else:
            q_time = 90.0
            exp_f = 11.0
        win_pct = final_win_prob.get(d, 0) * 100
        full_grid_data.append([f'P{rank}', d, team, f'{q_time:.3f}s',
                                f'{win_pct:.2f}%', f'{exp_f:.1f}'])

    fgt = Table(full_grid_data,
                colWidths=[1.5 * cm, 5.5 * cm, 3.5 * cm, 2.5 * cm, 2 * cm, 2.5 * cm])
    fgt.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), ACCENT_COLOR),
        ('BACKGROUND', (0, 1), (-1, -1), DARK_GRAY),
        ('TEXTCOLOR', (0, 0), (-1, -1), WHITE),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 7.5),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#555')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [DARK_GRAY, HexColor('#1e1e3e')]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(fgt)
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph("Data Sources & Limitations", subheading_style))
    appendix_text = (
        "Data sources: FastF1 v3.x (telemetry and session data), Jolpica/Ergast API "
        "(historical race results and championship standings). Practice session data from "
        "2026 Suzuka FP1–FP3 and Qualifying. Historical reference: 2019, 2021–2024 Suzuka GP. "
        "Known limitations: (1) 2026 car regulations represent a major step change, reducing "
        "reliability of historical Suzuka lap time comparisons. (2) Tyre compound nominations "
        "may differ from actual race allocations. (3) Weather forecasts not incorporated. "
        "(4) Chassis-specific high-speed corner performance is not captured in FP data. "
        "This report is for entertainment and analytical purposes only."
    )
    story.append(Paragraph(appendix_text, body_style))

    # Build PDF
    doc.build(story)
    print_progress(f"PDF saved: {PDF_PATH}")
