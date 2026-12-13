from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

BASE = Path(__file__).parent
TB_FILE = BASE / "TB_Population_Merged_Audited_2016_2025.csv"
RISK_FILE = BASE / "TB_Prescriptive_Risk_Alerts_2022_2024.csv"
HH_FILE = BASE / "hh_lq_state.csv"

st.set_page_config(
    page_title="TB Early Warning | Malaysia",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Restrained blue / white / purple palette
C = {
    "navy": "#172554",
    "blue": "#2563EB",
    "purple": "#7C3AED",
    "lavender": "#EDE9FE",
    "pale_blue": "#EFF6FF",
    "background": "#F5F7FC",
    "white": "#FFFFFF",
    "ink": "#1E293B",
    "muted": "#64748B",
    "line": "#E2E8F0",
    "green": "#16A34A",
    "amber": "#D97706",
    "red": "#DC2626",
}

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {{ font-family: Inter, sans-serif; color: {C['ink']}; font-size:16px; }}
    .stMarkdown p, .stMarkdown li, label, [data-testid="stCaptionContainer"] p {{ font-size:.94rem; line-height:1.55; }}
    [data-testid="stSidebar"] label {{ font-size:.9rem !important; font-weight:600; }}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{ font-size:.86rem; line-height:1.5; }}
    .stApp, [data-testid="stAppViewContainer"] > .main {{ background: {C['background']}; }}
    .block-container {{ max-width: 1500px; padding: 1.35rem 2rem 2.2rem; }}
    [data-testid="stSidebar"] {{ background: {C['navy']}; border-right: 1px solid #26396A; }}
    [data-testid="stSidebar"] > div:first-child {{ padding-top: 1.2rem; }}
    [data-testid="stSidebar"] * {{ color: #F8FAFC; }}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{ color: #CBD5E1; }}
    [data-testid="stSidebar"] [data-baseweb="select"] * {{ color: #1E293B !important; }}
    [data-testid="stSidebar"] [data-testid="stMultiSelect"] span {{ color: #1E293B !important; }}
    [data-testid="stSidebar"] hr {{ border-color: #34446D; }}
    [data-testid="stSidebar"] [data-testid="stSlider"] {{ padding-top: .35rem; }}
    .brand-mark {{ display:flex; align-items:center; gap:10px; margin: 0 0 4px; }}
    .brand-icon {{ width:38px; height:38px; display:flex; align-items:center; justify-content:center;
      border-radius:11px; background:linear-gradient(135deg,{C['blue']},{C['purple']});
      color:#fff; font-weight:800; font-size:1rem; letter-spacing:-.5px; }}
    .brand-title {{ color:#fff; font-size:1rem; font-weight:800; letter-spacing:.2px; }}
    .brand-sub {{ color:#AFC0E4; font-size:.74rem; letter-spacing:.8px; font-weight:700; }}
    .hero {{ background:linear-gradient(105deg,{C['navy']} 0%,#263A78 58%,{C['purple']} 100%);
      padding:25px 29px 23px; border-radius:16px; color:#fff; margin-bottom:18px;
      box-shadow:0 8px 24px rgba(23,37,84,.12); position:relative; overflow:hidden; }}
    .hero:after {{ content:''; position:absolute; right:-55px; top:-120px; width:270px; height:270px;
      border:1px solid rgba(255,255,255,.13); border-radius:50%;
      box-shadow:0 0 0 24px rgba(255,255,255,.035),0 0 0 52px rgba(255,255,255,.025); }}
    .eyebrow {{ color:#C7D2FE; font-size:.78rem; font-weight:800; letter-spacing:1.2px; text-transform:uppercase; }}
    .hero h1 {{ color:#fff; font-size:2.05rem; font-weight:800; letter-spacing:-.6px; line-height:1.22; margin:9px 0 8px; }}
    .hero p {{ color:#E0E7FF; font-size:1rem; line-height:1.5; margin:0; max-width:900px; }}
    .hero-tags {{ display:flex; flex-wrap:wrap; gap:7px; margin-top:14px; }}
    .hero-tag {{ border:1px solid rgba(255,255,255,.2); background:rgba(255,255,255,.09);
      color:#F8FAFC; border-radius:6px; padding:6px 10px; font-size:.76rem; font-weight:700; letter-spacing:.25px; }}
    .section {{ display:flex; align-items:center; gap:9px; margin:20px 0 4px; }}
    .section-bar {{ width:4px; height:20px; border-radius:4px; background:{C['purple']}; }}
    .section-title {{ color:{C['navy']}; font-size:1.16rem; font-weight:800; letter-spacing:-.2px; }}
    .section-note {{ color:{C['muted']}; font-size:.9rem; margin:4px 0 13px 13px; line-height:1.55; }}
    .kpi-card {{ background:#fff; border:1px solid {C['line']}; border-top:3px solid {C['blue']};
      border-radius:12px; padding:14px 16px 13px; min-height:106px;
      box-shadow:0 2px 9px rgba(15,23,42,.035); }}
    .kpi-label {{ color:{C['muted']}; font-size:.78rem; font-weight:800; letter-spacing:.55px; text-transform:uppercase; line-height:1.35; }}
    .kpi-value {{ color:{C['navy']}; font-size:1.78rem; font-weight:800; letter-spacing:-.6px; margin-top:8px; line-height:1.22; }}
    .kpi-hint {{ color:#64748B; font-size:.78rem; margin-top:6px; line-height:1.45; }}
    .panel {{ background:#fff; border:1px solid {C['line']}; border-radius:13px; padding:14px 16px;
      box-shadow:0 2px 9px rgba(15,23,42,.03); }}
    .alert-card {{ border-radius:11px; padding:15px 17px; border:1px solid; line-height:1.55; }}
    .alert-green {{ background:#F0FDF4; color:#166534; border-color:#BBF7D0; }}
    .alert-amber {{ background:#FFFBEB; color:#92400E; border-color:#FDE68A; }}
    .alert-red {{ background:#FEF2F2; color:#991B1B; border-color:#FECACA; }}
    .note {{ background:{C['pale_blue']}; border:1px solid #DBEAFE; color:#1E40AF; border-radius:9px;
      padding:12px 14px; font-size:.88rem; line-height:1.55; margin:9px 0 13px; }}
    .muted-note {{ color:{C['muted']}; font-size:.82rem; line-height:1.55; }}
    div[data-testid="stMetric"] {{ background:#fff; border:1px solid {C['line']}; border-radius:10px; padding:11px 13px; }}
    div[data-testid="stMetricLabel"] p {{ color:{C['muted']}; font-size:.82rem; font-weight:700; }}
    div[data-testid="stMetricValue"] {{ color:{C['navy']}; font-weight:800; font-size:1.35rem; }}
    div.stButton > button, div.stDownloadButton > button {{ background:{C['blue']}; color:#fff;
      border:1px solid {C['blue']}; border-radius:8px; font-weight:700; }}
    div.stButton > button:hover, div.stDownloadButton > button:hover {{ background:{C['navy']}; border-color:{C['navy']}; color:#fff; }}
    [data-testid="stDataFrame"] {{ border:1px solid {C['line']}; border-radius:9px; overflow:hidden; }}
    hr {{ border-color:{C['line']}; margin:1.15rem 0; }}
    footer, #MainMenu {{ visibility:hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading the project datasets...")
def load_data():
    tb = pd.read_csv(TB_FILE)
    risk = pd.read_csv(RISK_FILE)
    hh = pd.read_csv(HH_FILE)

    tb["Year"] = pd.to_numeric(tb["Year"], errors="coerce")
    for col in [
        "TB_incidence_per_100k",
        "TB_new_cases",
        "Population_thousand",
        "Population_density_persons_per_km2",
    ]:
        if col in tb.columns:
            tb[col] = pd.to_numeric(tb[col], errors="coerce")

    risk["Year"] = pd.to_numeric(risk["Year"], errors="coerce")
    for col in ["Risk_Probability", "Risk_Probability_Percent", "TB_incidence_per_100k"]:
        if col in risk.columns:
            risk[col] = pd.to_numeric(risk[col], errors="coerce")
    for col in ["Actual_Risk", "Predicted_Risk"]:
        if col in risk.columns:
            risk[col] = pd.to_numeric(risk[col], errors="coerce").fillna(0).astype(int)

    hh["year"] = pd.to_datetime(hh["date"], errors="coerce").dt.year
    hh["households"] = pd.to_numeric(hh["households"], errors="coerce")
    hh["living_quarters"] = pd.to_numeric(hh["living_quarters"], errors="coerce")

    population = tb[["State", "Year", "Population_thousand"]].drop_duplicates()
    population = population.rename(columns={"State": "state", "Year": "year"})
    hh_joined = hh.merge(population, on=["state", "year"], how="inner")
    hh_joined["Average_Household_Size"] = (
        hh_joined["Population_thousand"] * 1000 / hh_joined["households"]
    )
    tb = tb.merge(
        hh_joined[["state", "year", "Average_Household_Size"]],
        left_on=["State", "Year"],
        right_on=["state", "year"],
        how="left",
        validate="one_to_one",
    ).drop(columns=["state", "year"])
    return tb, risk, hh_joined


try:
    tb, risk, hh_joined = load_data()
except Exception as exc:
    st.error(f"The dashboard could not load its included datasets: {exc}")
    st.stop()

# Sidebar: the two required live filters
with st.sidebar:
    st.markdown(
        """
        <div class="brand-mark">
          <div class="brand-icon">TB</div>
          <div><div class="brand-title">PUBLIC HEALTH</div><div class="brand-sub">MALAYSIA · SDG 3</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### Dashboard filters")
    all_states = sorted(tb["State"].dropna().unique().tolist())
    selected_states = st.multiselect(
        "Geographical area",
        options=all_states,
        default=all_states,
        help="Select one or more Malaysian states / federal territories.",
    )
    min_year = int(tb["Year"].min())
    max_year = int(tb["Year"].max())
    selected_years = st.slider(
        "Analysis period",
        min_value=min_year,
        max_value=max_year,
        value=(min_year, max_year),
        step=1,
    )
    st.markdown("---")
    st.caption("Filters update the historical charts, diagnostic plots and retrospective risk records.")

filtered = tb[
    tb["State"].isin(selected_states)
    & tb["Year"].between(selected_years[0], selected_years[1])
].copy()
risk_filtered = risk[
    risk["State"].isin(selected_states)
    & risk["Year"].between(max(2022, selected_years[0]), min(2024, selected_years[1]))
].copy()

# Header
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">BIT34503 DATA SCIENCE PROJECT &nbsp;·&nbsp; UN SUSTAINABLE DEVELOPMENT GOAL 3</div>
      <h1>Tuberculosis Early Warning &amp; Predictive Analytics</h1>
      <p>Malaysia state-level surveillance analysis, environmental context and retrospective high-incidence risk assessment.</p>
      <div class="hero-tags">
        <span class="hero-tag">GOOD HEALTH &amp; WELL-BEING</span>
        <span class="hero-tag">HISTORICAL DATA · 2016–2025</span>
        <span class="hero-tag">DECISION-SUPPORT DASHBOARD</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def section(title: str, note: str | None = None):
    st.markdown(
        f'<div class="section"><span class="section-bar"></span><span class="section-title">{title}</span></div>',
        unsafe_allow_html=True,
    )
    if note:
        st.markdown(f'<div class="section-note">{note}</div>', unsafe_allow_html=True)


def kpi(col, label: str, value: str, hint: str, accent: str):
    with col:
        st.markdown(
            f'<div class="kpi-card" style="border-top-color:{accent}">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-hint">{hint}</div></div>',
            unsafe_allow_html=True,
        )


def style_chart(fig, height=330):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=18, t=38, b=12),
        paper_bgcolor=C["white"],
        plot_bgcolor=C["white"],
        font=dict(family="Inter, sans-serif", color=C["ink"], size=13),
        title_font=dict(family="Inter, sans-serif", color=C["navy"], size=16),
        legend_title_font=dict(color=C["navy"], size=12),
        hoverlabel=dict(bgcolor=C["navy"], font_color="white"),
    )
    fig.update_xaxes(gridcolor="#EEF2F7", zerolinecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#EEF2F7", zerolinecolor="#E2E8F0")
    return fig


# -----------------------------------------------------------------------------
# SINGLE-PAGE DASHBOARD: all four required analytics tiers
# -----------------------------------------------------------------------------
section("01 · DESCRIPTIVE ANALYTICS | What happened?", "Historical TB baselines, five-number summary, central tendency, dispersion and longitudinal incidence against a project-defined warning reference.")
latest_year = int(filtered["Year"].max()) if not filtered.empty else max_year
latest = filtered[filtered["Year"] == latest_year] if not filtered.empty else filtered

if not filtered.empty:
    historical_baseline = filtered.groupby("Year")["TB_incidence_per_100k"].mean().mean()
    latest_mean_incidence = latest["TB_incidence_per_100k"].mean()
else:
    historical_baseline = np.nan
    latest_mean_incidence = np.nan

# Reported case counts are only supplied for 2025 in this source file.
if not latest.empty and latest_year == 2025 and latest["TB_new_cases"].notna().any():
    latest_case_total = latest["TB_new_cases"].sum(min_count=1)
    cases_value = f"{latest_case_total:,.0f}"
    cases_hint = "Reported 2025 cases for selected areas"
else:
    cases_value = "N/A"
    cases_hint = "Case counts are supplied for 2025 only"

if not risk_filtered.empty:
    high_risk_share = risk_filtered["Predicted_Risk"].eq(1).mean() * 100
    high_risk_value = f"{high_risk_share:.1f}%"
    high_risk_hint = f"{int(risk_filtered['Predicted_Risk'].sum())} high-class predictions / {len(risk_filtered)} test records"
else:
    high_risk_value = "N/A"
    high_risk_hint = "No 2022–2024 test records in selected filters"

k1, k2, k3, k4 = st.columns(4, gap="medium")
kpi(k1, "Selected geographies", f"{len(selected_states)} / {len(all_states)}", "States and federal territories", C["blue"])
kpi(k2, f"Reported TB cases · {latest_year}", cases_value, cases_hint, C["purple"])
kpi(k3, "Historical incidence baseline", f"{historical_baseline:.1f}" if pd.notna(historical_baseline) else "N/A", "Mean state incidence · per 100,000", C["blue"])
kpi(k4, "Retrospective high-risk share", high_risk_value, high_risk_hint, C["purple"])

# Five-number summary + central tendency + dispersion
st.markdown("#### TB incidence distribution summary")
incidence = pd.to_numeric(filtered["TB_incidence_per_100k"], errors="coerce").dropna()
if not incidence.empty:
    q1, median, q3 = incidence.quantile([0.25, 0.50, 0.75])
    summary = pd.DataFrame({
        "Measure": ["Minimum", "Q1 (25th percentile)", "Median", "Q3 (75th percentile)", "Maximum", "Mean", "Standard deviation", "Interquartile range (IQR)"],
        "TB incidence per 100,000": [
            incidence.min(), q1, median, q3, incidence.max(), incidence.mean(),
            incidence.std(ddof=1), q3 - q1
        ],
    })
    s1, s2, s3, s4 = st.columns(4, gap="small")
    s1.metric("Minimum", f"{incidence.min():.1f}")
    s2.metric("Q1", f"{q1:.1f}")
    s3.metric("Median", f"{median:.1f}")
    s4.metric("Q3", f"{q3:.1f}")
    s5, s6, s7, s8 = st.columns(4, gap="small")
    s5.metric("Maximum", f"{incidence.max():.1f}")
    s6.metric("Mean", f"{incidence.mean():.1f}")
    s7.metric("Std. deviation", f"{incidence.std(ddof=1):.1f}" if len(incidence) > 1 else "N/A")
    s8.metric("IQR", f"{q3 - q1:.1f}")
    with st.expander("View complete descriptive statistics"):
        st.dataframe(summary.round(2), use_container_width=True, hide_index=True)
else:
    st.info("No TB incidence observations are available for the selected filters.")

# Longitudinal fever chart + state comparison
st.markdown("#### Longitudinal fever chart – TB incidence over time")
st.caption("Observed annual mean state incidence is compared with the historical mean and a project-defined warning reference (mean + 2 standard deviations). This is an analytical reference, not an official KKM outbreak threshold.")
trend_col, state_col = st.columns([1.55, 1], gap="large")
with trend_col:
    if not filtered.empty:
        annual = filtered.groupby("Year", as_index=False)["TB_incidence_per_100k"].mean()
        baseline = annual["TB_incidence_per_100k"].mean()
        sd = annual["TB_incidence_per_100k"].std(ddof=1)
        warning_line = baseline + (2 * sd if pd.notna(sd) else 0)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=annual["Year"], y=annual["TB_incidence_per_100k"],
            mode="lines+markers", name="Observed mean incidence",
            line=dict(color=C["blue"], width=3), marker=dict(size=7, color=C["purple"]),
            hovertemplate="Year %{x}<br>Mean incidence %{y:.1f}<extra></extra>",
        ))
        fig.add_hline(y=baseline, line_dash="dot", line_color=C["purple"],
                      annotation_text=f"Historical mean {baseline:.1f}", annotation_position="bottom right")
        fig.add_hline(y=warning_line, line_dash="dash", line_color=C["red"],
                      annotation_text=f"Warning reference {warning_line:.1f}", annotation_position="top left")
        fig.update_layout(title="Annual mean TB incidence · selected areas", xaxis_title="Year",
                          yaxis_title="Incidence per 100,000", showlegend=False)
        fig.update_xaxes(dtick=1)
        st.plotly_chart(style_chart(fig, 350), use_container_width=True)
    else:
        st.info("Select at least one geographical area to display the trend.")
with state_col:
    if not latest.empty:
        ranked = latest.sort_values("TB_incidence_per_100k", ascending=True)
        fig = px.bar(
            ranked, x="TB_incidence_per_100k", y="State", orientation="h",
            text="TB_incidence_per_100k", color_discrete_sequence=[C["purple"]],
            labels={"TB_incidence_per_100k": "Incidence per 100,000", "State": ""},
        )
        fig.update_traces(texttemplate="%{text:.1f}", textposition="outside", cliponaxis=False)
        fig.update_layout(title=f"State comparison · {latest_year}", yaxis_title="", xaxis_title="Incidence per 100,000")
        st.plotly_chart(style_chart(fig, 350), use_container_width=True)
    else:
        st.info("No records are available for the selected filters.")

# -----------------------------------------------------------------------------
# Diagnostic analytics: heatmap, scatter matrix, OLS and lagged correlation
# -----------------------------------------------------------------------------
section("02 · DIAGNOSTIC ANALYTICS | Why did it happen?", "Bivariate and multivariate exploration using correlation, OLS trendlines, scatter-matrix patterns and historical TB lags. Associations are exploratory and do not establish causation.")

# Calculate lags on the complete historical table first, then apply dashboard filters.
lag_source = tb[["State", "Year", "TB_incidence_per_100k"]].copy().sort_values(["State", "Year"])
lag_group = lag_source.groupby("State", sort=False)
lag_source["TB_lag1"] = lag_group["TB_incidence_per_100k"].shift(1)
lag_source["TB_lag2"] = lag_group["TB_incidence_per_100k"].shift(2)
lag_source["Year_lag1"] = lag_group["Year"].shift(1)
lag_source["Year_lag2"] = lag_group["Year"].shift(2)
lag_source.loc[(lag_source["Year"] - lag_source["Year_lag1"]) != 1, "TB_lag1"] = np.nan
lag_source.loc[(lag_source["Year"] - lag_source["Year_lag2"]) != 2, "TB_lag2"] = np.nan
lag_features = lag_source[["State", "Year", "TB_lag1", "TB_lag2"]]
diag_base = filtered.merge(lag_features, on=["State", "Year"], how="left", validate="one_to_one")

diag_columns = [
    "TB_incidence_per_100k",
    "Population_density_persons_per_km2",
    "Average_Household_Size",
    "TB_lag1",
    "TB_lag2",
]
diag = diag_base[diag_columns].apply(pd.to_numeric, errors="coerce")
pretty_names = {
    "TB_incidence_per_100k": "TB incidence",
    "Population_density_persons_per_km2": "Population density",
    "Average_Household_Size": "Average household size",
    "TB_lag1": "TB incidence · lag 1 year",
    "TB_lag2": "TB incidence · lag 2 years",
}
diag_named = diag.rename(columns=pretty_names)
if len(diag_named.dropna(how="all")) >= 3:
    corr = diag_named.corr(method="pearson", min_periods=3)
    heat_col, matrix_col = st.columns([0.9, 1.5], gap="medium")
    with heat_col:
        fig = px.imshow(
            corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1, labels=dict(color="Pearson r"),
        )
        fig.update_layout(title="Multivariate correlation heatmap", height=450,
                          margin=dict(l=8, r=8, t=48, b=8), paper_bgcolor="white",
                          font=dict(color=C["ink"], size=12))
        st.plotly_chart(fig, use_container_width=True)
    with matrix_col:
        matrix_data = diag_base.dropna(subset=[
            "TB_incidence_per_100k", "Population_density_persons_per_km2", "Average_Household_Size"
        ]).copy()
        if len(matrix_data) >= 3:
            matrix_data["Year label"] = matrix_data["Year"].astype(str)
            fig = px.scatter_matrix(
                matrix_data,
                dimensions=["TB_incidence_per_100k", "Population_density_persons_per_km2", "Average_Household_Size"],
                color="Year label", hover_name="State", color_discrete_sequence=px.colors.sequential.Purples,
                labels={
                    "TB_incidence_per_100k": "TB incidence / 100k",
                    "Population_density_persons_per_km2": "Population density / km²",
                    "Average_Household_Size": "Estimated persons / household",
                },
            )
            fig.update_traces(diagonal_visible=False, marker=dict(size=6, opacity=.72))
            fig.update_layout(title="Diagnostic scatter matrix", height=450, margin=dict(l=12, r=12, t=48, b=12),
                              paper_bgcolor="white", font=dict(color=C["ink"], size=12))
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### OLS scatter plots with regression trendlines")
    density_col, household_col = st.columns(2, gap="large")
    with density_col:
        density_data = diag_base.dropna(subset=["Population_density_persons_per_km2", "TB_incidence_per_100k"])
        if len(density_data) >= 3:
            fig = px.scatter(
                density_data, x="Population_density_persons_per_km2", y="TB_incidence_per_100k",
                color="Year", hover_name="State", trendline="ols", color_continuous_scale="Purples",
                labels={"Population_density_persons_per_km2": "Persons per km²", "TB_incidence_per_100k": "TB incidence per 100,000"},
            )
            fig.update_layout(title="TB incidence vs population density")
            st.plotly_chart(style_chart(fig, 330), use_container_width=True)
    with household_col:
        household_data = diag_base.dropna(subset=["Average_Household_Size", "TB_incidence_per_100k"])
        if len(household_data) >= 3:
            fig = px.scatter(
                household_data, x="Average_Household_Size", y="TB_incidence_per_100k",
                color="Year", hover_name="State", trendline="ols", color_continuous_scale="Purples",
                labels={"Average_Household_Size": "Estimated persons per household", "TB_incidence_per_100k": "TB incidence per 100,000"},
            )
            fig.update_layout(title="TB incidence vs average household size")
            st.plotly_chart(style_chart(fig, 330), use_container_width=True)

    st.markdown("#### Lagged feature correlation")
    lag_corr_rows = []
    for lag_col, label in [("TB_lag1", "Previous-year TB incidence"), ("TB_lag2", "TB incidence two years earlier")]:
        pair = diag_base[["TB_incidence_per_100k", lag_col]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pair) >= 3 and pair[lag_col].nunique() > 1:
            lag_corr_rows.append({
                "Lag feature": label,
                "Pearson correlation": pair["TB_incidence_per_100k"].corr(pair[lag_col]),
                "Matched observations": len(pair),
            })
    if lag_corr_rows:
        st.dataframe(pd.DataFrame(lag_corr_rows).round(3), use_container_width=True, hide_index=True)
    else:
        st.info("Insufficient consecutive-year records for the selected filters to calculate lag correlations.")
    st.markdown(
        f'<div class="note"><b>Selected-data Pearson correlations:</b> TB incidence × population density: '
        f'{corr.loc["TB incidence", "Population density"]:.3f} &nbsp;|&nbsp; '
        f'TB incidence × average household size: {corr.loc["TB incidence", "Average household size"]:.3f}. '
        'Household size is an indirect context measure, not a direct overcrowding or shared-bedroom measure.</div>',
        unsafe_allow_html=True,
    )
else:
    st.info("At least three complete observations are needed for the selected diagnostic plots.")

# -----------------------------------------------------------------------------
# Predictive analytics: held-out model evaluation
# -----------------------------------------------------------------------------
section("03 · PREDICTIVE ANALYTICS | What will happen next?", "Supervised Logistic Regression evaluation using the supplied retrospective held-out test records for 2022–2024.")
risk_eval = risk_filtered.copy()
if not risk_eval.empty:
    y_true = risk_eval["Actual_Risk"].astype(int)
    y_pred = risk_eval["Predicted_Risk"].astype(int)
    y_prob = risk_eval["Risk_Probability"].astype(float)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    auc = roc_auc_score(y_true, y_prob) if y_true.nunique() == 2 else np.nan
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    m1, m2, m3, m4, m5 = st.columns(5, gap="small")
    m1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    m2.metric("Precision · high class", f"{precision:.2f}")
    m3.metric("Recall · high class", f"{recall:.2f}")
    m4.metric("F1-score · high class", f"{f1:.2f}")
    m5.metric("ROC-AUC", f"{auc:.4f}" if pd.notna(auc) else "N/A")

    cm_col, roc_col = st.columns(2, gap="large")
    with cm_col:
        cm_fig = go.Figure(go.Heatmap(
            z=cm,
            x=["Predicted normal", "Predicted high"],
            y=["Actual normal", "Actual high"],
            text=cm, texttemplate="%{text}",
            colorscale=[[0, "#EEF2FF"], [0.5, "#A5B4FC"], [1, C["navy"]]],
            showscale=False,
        ))
        cm_fig.update_layout(title="Confusion matrix", height=310, margin=dict(l=10, r=10, t=42, b=10),
                             paper_bgcolor="white", font=dict(color=C["ink"], size=12))
        st.plotly_chart(cm_fig, use_container_width=True)
    with roc_col:
        if y_true.nunique() == 2:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_fig = go.Figure()
            roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Logistic Regression · AUC {auc:.4f}",
                                         line=dict(color=C["purple"], width=3), fill="tozeroy", fillcolor="rgba(124,58,237,.08)"))
            roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline",
                                         line=dict(color="#94A3B8", width=1.5, dash="dash")))
            roc_fig.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate",
                                  height=310, margin=dict(l=10, r=10, t=42, b=10), paper_bgcolor="white", plot_bgcolor="white",
                                  font=dict(color=C["ink"], size=12), xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))
            st.plotly_chart(roc_fig, use_container_width=True)
        else:
            st.info("ROC-AUC is unavailable for the selected filters because only one actual class is present.")
    st.markdown(
        f'<div class="note"><b>Evaluation sample:</b> {len(risk_eval)} retrospective state-year test records; '
        f'{int((y_true == 0).sum())} normal and {int((y_true == 1).sum())} high-incidence cases. '
        'The test sample is small; metrics are preliminary and do not establish operational outbreak-prediction reliability.</div>',
        unsafe_allow_html=True,
    )
else:
    st.info("No retrospective 2022–2024 test records match the selected state and year filters. Adjust the filters to view model evaluation.")

# -----------------------------------------------------------------------------
# Prescriptive analytics: probability gauge + alert banner + response protocol
# -----------------------------------------------------------------------------
section("04 · PRESCRIPTIVE ANALYTICS | What should we do about it?", "Convert retrospective model probabilities into transparent project-defined alert bands and practical public-health monitoring actions.")
if not risk_filtered.empty:
    selected_risk = risk_filtered.sort_values("Risk_Probability", ascending=False).iloc[0]
    probability = float(selected_risk["Risk_Probability"]) * 100
    level = str(selected_risk["Risk_Level"])
    if "High" in level:
        band_color, alert_class = C["red"], "alert-red"
        response_title = "Priority surveillance review"
        actions = [
            "Verify case-data accuracy and reporting completeness with the relevant state or district surveillance team.",
            "Review recent TB incidence patterns and contact-investigation follow-up under current KKM protocols.",
            "Assess local diagnostic, treatment and follow-up capacity; escalate findings to authorised public-health officers.",
        ]
    elif "Moderate" in level:
        band_color, alert_class = C["amber"], "alert-amber"
        response_title = "Enhanced monitoring"
        actions = [
            "Increase the frequency of routine surveillance review for the selected area.",
            "Verify whether the observed incidence pattern is sustained and check reporting completeness.",
            "Reassess the area when updated surveillance records become available.",
        ]
    else:
        band_color, alert_class = C["green"], "alert-green"
        response_title = "Routine surveillance"
        actions = [
            "Continue routine TB surveillance and treatment follow-up under existing KKM guidance.",
            "Monitor changes in annual incidence and reporting completeness.",
            "Reassess if a subsequent update shows a sustained increase in incidence or model probability.",
        ]

    gauge_col, action_col = st.columns([0.9, 1.35], gap="large")
    with gauge_col:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=probability,
            number={"suffix": "%", "font": {"size": 34, "color": C["navy"]}},
            title={"text": f"{selected_risk['State']} · {int(selected_risk['Year'])}<br><span style='font-size:12px'>{level}</span>",
                   "font": {"size": 14, "color": C["navy"]}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": C["muted"]},
                "bar": {"color": band_color, "thickness": .28}, "bgcolor": "white", "bordercolor": C["line"],
                "steps": [
                    {"range": [0, 50], "color": "#DCFCE7"},
                    {"range": [50, 75], "color": "#FEF3C7"},
                    {"range": [75, 100], "color": "#FEE2E2"},
                ],
                "threshold": {"line": {"color": C["navy"], "width": 3}, "thickness": .8, "value": probability},
            },
        ))
        gauge.update_layout(height=290, margin=dict(l=15, r=15, t=55, b=8), paper_bgcolor="white",
                            font=dict(family="Inter, sans-serif", color=C["ink"]))
        st.plotly_chart(gauge, use_container_width=True)
        st.markdown('<div class="muted-note">Project-defined bands: Green &lt;50%; Amber 50–&lt;75%; Red ≥75%. These are not official KKM thresholds.</div>', unsafe_allow_html=True)
    with action_col:
        st.markdown(
            f'<div class="alert-card {alert_class}"><b>{response_title}</b><br>'
            f'<b>{selected_risk["State"]} · {int(selected_risk["Year"])} · {probability:.2f}% model probability</b><br>'
            f'<span style="font-size:.82rem">{selected_risk["Recommended_Action"]}</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown("**Recommended response protocol**")
        for i, action in enumerate(actions, start=1):
            st.markdown(f"**{i}.** {action}")
        st.markdown('<div class="muted-note">Academic decision-support examples only. These do not replace official KKM surveillance classifications or decisions by authorised public-health professionals.</div>', unsafe_allow_html=True)

    risk_counts = risk_filtered["Risk_Level"].value_counts().reindex(
        ["Green - Low", "Amber - Moderate", "Red - High"], fill_value=0
    ).rename_axis("Risk level").reset_index(name="Records")
    risk_counts_col, risk_table_col = st.columns([0.8, 1.4], gap="large")
    with risk_counts_col:
        fig = px.bar(
            risk_counts, x="Risk level", y="Records", color="Risk level",
            color_discrete_map={"Green - Low": C["green"], "Amber - Moderate": C["amber"], "Red - High": C["red"]},
            text="Records",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(title="Retrospective risk distribution", showlegend=False, xaxis_title="", yaxis_title="Records")
        st.plotly_chart(style_chart(fig, 290), use_container_width=True)
    with risk_table_col:
        table = risk_filtered.sort_values("Risk_Probability", ascending=False).copy()
        table["Model probability"] = table["Risk_Probability_Percent"].map(lambda x: f"{x:.2f}%")
        st.dataframe(
            table[["State", "Year", "TB_incidence_per_100k", "Risk_Level", "Model probability"]].rename(
                columns={"TB_incidence_per_100k": "TB incidence / 100k", "Risk_Level": "Risk band"}
            ),
            use_container_width=True, hide_index=True,
        )
else:
    st.info("No retrospective risk records match the selected filters. Select years overlapping 2022–2024 to view risk assessment and prescriptive actions.")

# Compact interpretation note; this remains one continuous dashboard page.
with st.expander("Data coverage and interpretation notes"):
    st.markdown(
        """
        - Historical dataset: 143 state-year records across 15 geographical units from 2016–2025; coverage is unbalanced. W.P. Kuala Lumpur is available from 2023.
        - TB new-case counts are supplied for 2025 only in the included historical file. Earlier years therefore show incidence rates, not case totals.
        - Population-density values for 2016–2020 are calculated estimates using 2025 land area; 2021–2025 values use published DOSM density.
        - Average household size is estimated as population divided by households for matched state-years. It is not a direct measure of overcrowding or shared-bedroom exposure.
        - Risk predictions are retrospective held-out test results for 2022–2024, not live forecasts. Relative high-incidence labels and Green / Amber / Red probability bands are project-defined, not official KKM thresholds.
        - Annual state-level data does not support weekly outbreak forecasting. Correlation and regression results are exploratory and do not establish causation.
        - This is a single-page academic decision-support prototype, not a clinical tool or official KKM surveillance system.
        """
    )

st.markdown("---")
st.markdown(
    '<div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:#64748B;font-size:.68rem">'
    '<span>BIT34503 Data Science Project · SDG 3 · Malaysia</span>'
    '<span>Single-page dashboard · Academic decision-support prototype · Not an official KKM system</span></div>',
    unsafe_allow_html=True,
)
