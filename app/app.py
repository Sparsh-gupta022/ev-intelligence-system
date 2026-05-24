"""
app.py
------
Streamlit dashboard for the EV Intelligence System.
Single input form → one button → all predictions rendered in sequence.

Run:
    streamlit run app/app.py
"""

import sys
import json
import warnings
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

# ── Page config (must be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="EV Intelligence System",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stButton>button {
        background: linear-gradient(135deg, #00d2ff, #0072ff);
        color: white; font-size: 18px; font-weight: 700;
        border: none; border-radius: 12px;
        padding: 14px 40px; width: 100%; cursor: pointer;
        transition: transform 0.2s;
    }
    .stButton>button:hover { transform: scale(1.02); }
    .metric-card {
        background: linear-gradient(135deg, #1a1f2e, #252d3d);
        border: 1px solid #2d3748; border-radius: 16px;
        padding: 20px 24px; text-align: center; margin-bottom: 16px;
    }
    .metric-label { color: #a0aec0; font-size: 13px; font-weight: 600;
        text-transform: uppercase; letter-spacing: 1px; margin-bottom: 6px; }
    .metric-value { color: #e2e8f0; font-size: 28px; font-weight: 800; }
    .metric-sub   { color: #68d391; font-size: 13px; margin-top: 4px; }
    .section-header {
        color: #63b3ed; font-size: 20px; font-weight: 700;
        border-left: 4px solid #63b3ed; padding-left: 12px;
        margin: 28px 0 16px;
    }
    .rec-card {
        background: #1a1f2e; border: 1px solid #2d3748;
        border-radius: 12px; padding: 16px 20px; margin-bottom: 12px;
    }
    .rec-rank { color: #f6ad55; font-size: 22px; font-weight: 800; }
    .rec-name { color: #e2e8f0; font-size: 18px; font-weight: 700; }
    .rec-detail { color: #a0aec0; font-size: 13px; }
    .badge-bev  { background:#276749; color:#9ae6b4; border-radius:6px;
        padding:2px 10px; font-size:12px; font-weight:700; }
    .badge-phev { background:#2a4365; color:#90cdf4; border-radius:6px;
        padding:2px 10px; font-size:12px; font-weight:700; }
    .badge-elig { background:#1a365d; color:#90cdf4; border-radius:6px;
        padding:2px 10px; font-size:12px; font-weight:700; }
    .badge-no   { background:#63171b; color:#feb2b2; border-radius:6px;
        padding:2px 10px; font-size:12px; font-weight:700; }
    .badge-unk  { background:#2d3748; color:#a0aec0; border-radius:6px;
        padding:2px 10px; font-size:12px; font-weight:700; }
</style>
""", unsafe_allow_html=True)


# ── Helper: load UI options (cached) ──────────────────────────────────────────

@st.cache_resource(show_spinner="Loading models …")
def load_options():
    from predict import get_ui_options
    return get_ui_options()


@st.cache_resource(show_spinner=False)
def load_predict_fn():
    from predict import predict_all
    return predict_all


# ── Header ────────────────────────────────────────────────────────────────────

st.markdown("""
<div style='text-align:center; padding: 20px 0 10px'>
  <h1 style='color:#63b3ed; font-size:42px; font-weight:900; margin:0'>
    ⚡ EV Intelligence System
  </h1>
  <p style='color:#a0aec0; font-size:16px; margin-top:8px'>
    Range prediction · EV classification · CAFV eligibility · Recommendations · Market insights
  </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── Load options ───────────────────────────────────────────────────────────────
try:
    options = load_options()
    predict_all = load_predict_fn()
    models_ready = True
except FileNotFoundError as e:
    st.error(f"⚠️  {e}")
    st.info("Run `python src/train.py` from the project root to train the models first.")
    models_ready = False
    st.stop()


# ── Input form ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🔧 Vehicle Configuration</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    selected_make = st.selectbox(
        "🏭 Manufacturer",
        options=options["makes"],
        index=options["makes"].index("TESLA") if "TESLA" in options["makes"] else 0,
    )

with col2:
    selected_year = st.slider(
        "📅 Model Year",
        min_value=options["year_min"],
        max_value=options["year_max"],
        value=2023,
        step=1,
    )

with col3:
    selected_ev_type = st.selectbox(
        "🔋 EV Type",
        options=["BEV", "PHEV"],
        index=0,
    )

with col4:
    selected_cafv = st.selectbox(
        "🏛️ CAFV Status",
        options=["Eligible", "Not Eligible", "Unknown"],
        index=0,
    )

col5, col6, col7 = st.columns([2, 2, 3])

with col5:
    selected_city = st.selectbox(
        "🏙️ City",
        options=options["cities"],
        index=options["cities"].index("Seattle") if "Seattle" in options["cities"] else 0,
    )

with col6:
    entered_model = st.text_input(
        "🚗 Model Name",
        value="MODEL 3",
        placeholder="e.g. MODEL 3, BOLT EV",
    )

with col7:
    entered_range = st.slider(
        "⚡ Known / Estimated Electric Range (miles)",
        min_value=0,
        max_value=400,
        value=250,
        step=5,
    )

st.markdown("<br>", unsafe_allow_html=True)
analyze_clicked = st.button("🔍  Analyze EV Insights", use_container_width=True)

# ── Results ───────────────────────────────────────────────────────────────────
if analyze_clicked:
    with st.spinner("Running all models …"):
        try:
            results = predict_all(
                make=selected_make.upper(),
                model=entered_model.upper(),
                year=selected_year,
                city=selected_city,
                ev_type=selected_ev_type,
                cafv=selected_cafv,
                electric_range=float(entered_range),
            )
        except Exception as exc:
            st.error(f"Prediction error: {exc}")
            st.stop()

    # ── Section 1: Core Predictions ───────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Core Predictions</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    predicted_range = results["range"]
    ev_type_res     = results["ev_type"]
    cafv_res        = results["cafv"]

    with c1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Predicted Electric Range</div>
          <div class="metric-value">{predicted_range} mi</div>
          <div class="metric-sub">± model uncertainty applies</div>
        </div>""", unsafe_allow_html=True)

    with c2:
        ev_badge = "badge-bev" if ev_type_res["label"] == "BEV" else "badge-phev"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Predicted EV Type</div>
          <div class="metric-value">
            <span class="{ev_badge}">{ev_type_res["label"]}</span>
          </div>
          <div class="metric-sub">Confidence: {ev_type_res["confidence"]}%</div>
        </div>""", unsafe_allow_html=True)

    with c3:
        # Range comparison gauge
        range_pct = min(predicted_range / 400 * 100, 100)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=predicted_range,
            title={"text": "Range vs Max (400 mi)", "font": {"color": "#a0aec0", "size": 13}},
            gauge={
                "axis": {"range": [0, 400], "tickcolor": "#4a5568"},
                "bar":  {"color": "#00d2ff"},
                "steps": [
                    {"range": [0, 100],   "color": "#2d3748"},
                    {"range": [100, 250], "color": "#2a4365"},
                    {"range": [250, 400], "color": "#1a365d"},
                ],
            },
            number={"suffix": " mi", "font": {"color": "#e2e8f0", "size": 22}},
        ))
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=200, margin=dict(t=30, b=10, l=20, r=20),
            font={"color": "#e2e8f0"},
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    # EV type probability bar
    probs = ev_type_res["probabilities"]
    fig_prob = go.Figure(go.Bar(
        x=list(probs.values()),
        y=list(probs.keys()),
        orientation="h",
        marker_color=["#00d2ff" if k == "BEV" else "#f6ad55" for k in probs],
        text=[f"{v:.1f}%" for v in probs.values()],
        textposition="auto",
    ))
    fig_prob.update_layout(
        title={"text": "EV Type Probability", "font": {"color": "#a0aec0", "size": 13}},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"range": [0, 100], "ticksuffix": "%", "gridcolor": "#2d3748", "color": "#a0aec0"},
        yaxis={"color": "#e2e8f0"},
        height=160, margin=dict(t=30, b=20, l=60, r=20),
        font={"color": "#e2e8f0"},
    )
    st.plotly_chart(fig_prob, use_container_width=True)

    # ── Section 2: Government Eligibility ─────────────────────────────────────
    st.markdown('<div class="section-header">🏛️ Government CAFV Eligibility</div>', unsafe_allow_html=True)

    label     = cafv_res["label"]
    conf      = cafv_res["confidence"]
    badge_cls = {"Eligible": "badge-elig", "Not Eligible": "badge-no"}.get(label, "badge-unk")
    icon      = {"Eligible": "✅", "Not Eligible": "❌"}.get(label, "❓")

    ec1, ec2 = st.columns([1, 2])

    with ec1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">CAFV Eligibility</div>
          <div class="metric-value">{icon}</div>
          <div style="margin-top:8px"><span class="{badge_cls}">{label}</span></div>
          <div class="metric-sub">Confidence: {conf}%</div>
        </div>""", unsafe_allow_html=True)

    with ec2:
        cafv_probs = cafv_res["probabilities"]
        colours    = {"Eligible": "#68d391", "Not Eligible": "#fc8181", "Unknown": "#a0aec0"}
        fig_cafv = go.Figure(go.Bar(
            x=list(cafv_probs.keys()),
            y=list(cafv_probs.values()),
            marker_color=[colours.get(k, "#a0aec0") for k in cafv_probs],
            text=[f"{v:.1f}%" for v in cafv_probs.values()],
            textposition="outside",
        ))
        fig_cafv.update_layout(
            title={"text": "Eligibility Probability Distribution",
                   "font": {"color": "#a0aec0", "size": 13}},
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            yaxis={"range": [0, 110], "ticksuffix": "%", "gridcolor": "#2d3748", "color": "#a0aec0"},
            xaxis={"color": "#e2e8f0"},
            height=220, margin=dict(t=40, b=20, l=50, r=20),
            font={"color": "#e2e8f0"},
        )
        st.plotly_chart(fig_cafv, use_container_width=True)

    # ── Section 3: Recommendations ────────────────────────────────────────────
    st.markdown('<div class="section-header">🤖 Top 3 EV Recommendations</div>', unsafe_allow_html=True)

    recs = results["recommendations"]
    if not recs:
        st.warning("No recommendations found for the given filters.")
    else:
        rc_cols = st.columns(len(recs))
        ranks   = ["🥇", "🥈", "🥉"]
        for i, (rec, col) in enumerate(zip(recs, rc_cols)):
            ev_badge2 = "badge-bev" if rec["ev_type"] == "BEV" else "badge-phev"
            with col:
                st.markdown(f"""
                <div class="rec-card">
                  <div class="rec-rank">{ranks[i]}</div>
                  <div class="rec-name">{rec["make"]} {rec["model"]}</div>
                  <div class="rec-detail" style="margin-top:6px">
                    📅 {rec["year"]} &nbsp;|&nbsp;
                    <span class="{ev_badge2}">{rec["ev_type"]}</span>
                  </div>
                  <div class="rec-detail" style="margin-top:6px">
                    ⚡ {int(rec["median_range"])} mi median range
                  </div>
                  <div class="rec-detail" style="margin-top:4px">
                    Match score: {rec["score"]:.2f}
                  </div>
                </div>""", unsafe_allow_html=True)

        # Recommendation range comparison chart
        rec_df = pd.DataFrame(recs)
        rec_df["label"] = rec_df["make"] + " " + rec_df["model"] + " (" + rec_df["year"].astype(str) + ")"
        fig_rec = px.bar(
            rec_df, x="label", y="median_range",
            color="ev_type",
            color_discrete_map={"BEV": "#00d2ff", "PHEV": "#f6ad55"},
            text="median_range",
            labels={"median_range": "Median Range (mi)", "label": "Vehicle", "ev_type": "Type"},
            title="Recommended Vehicles – Median Electric Range",
        )
        fig_rec.update_traces(texttemplate="%{text:.0f} mi", textposition="outside")
        fig_rec.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            yaxis={"gridcolor": "#2d3748", "color": "#a0aec0"},
            xaxis={"color": "#e2e8f0"},
            height=300, margin=dict(t=50, b=20, l=60, r=20),
            font={"color": "#e2e8f0"},
            legend={"bgcolor": "rgba(0,0,0,0)"},
            title_font={"color": "#a0aec0", "size": 14},
        )
        st.plotly_chart(fig_rec, use_container_width=True)

    # ── Section 4: Market Insights ────────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Market Insights</div>', unsafe_allow_html=True)

    market = results["market"]
    score  = market["demand_score"]
    tier   = market["demand_tier"]
    growth = market["growth_vs_avg"]

    tier_colors = {
        "Very High": "#68d391", "High": "#90cdf4",
        "Moderate":  "#f6e05e", "Low": "#f6ad55", "Very Low": "#fc8181",
    }
    tier_color = tier_colors.get(tier, "#a0aec0")
    growth_label = f"+{growth}%" if growth >= 0 else f"{growth}%"
    growth_color = "#68d391" if growth >= 0 else "#fc8181"

    mc1, mc2, mc3 = st.columns(3)

    with mc1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">EV Demand Score</div>
          <div class="metric-value">{score:.2f}</div>
          <div class="metric-sub">log-scale adoption index</div>
        </div>""", unsafe_allow_html=True)

    with mc2:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Demand Tier</div>
          <div class="metric-value" style="color:{tier_color}">{tier}</div>
          <div class="metric-sub">for {selected_city}</div>
        </div>""", unsafe_allow_html=True)

    with mc3:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Growth vs. Average</div>
          <div class="metric-value" style="color:{growth_color}">{growth_label}</div>
          <div class="metric-sub">relative to dataset baseline</div>
        </div>""", unsafe_allow_html=True)

    # ── Section 5: Visualisations ─────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Data Visualisations</div>', unsafe_allow_html=True)

    # Load lightweight aggregates for charts from the catalogue
    try:
        cat_path  = ROOT / "models" / "recommendation_catalogue.csv"
        cat_df    = pd.read_csv(cat_path)

        v1, v2 = st.columns(2)

        with v1:
            # EV type distribution (donut)
            type_counts = cat_df.groupby("ev_type")["count"].sum().reset_index()
            fig_donut = px.pie(
                type_counts, names="ev_type", values="count",
                hole=0.55,
                color="ev_type",
                color_discrete_map={"BEV": "#00d2ff", "PHEV": "#f6ad55"},
                title="Fleet Distribution: BEV vs PHEV",
            )
            fig_donut.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", font={"color": "#e2e8f0"},
                title_font={"color": "#a0aec0", "size": 14},
                legend={"bgcolor": "rgba(0,0,0,0)"},
                height=320,
            )
            st.plotly_chart(fig_donut, use_container_width=True)

        with v2:
            # Registrations per year (line)
            yearly = cat_df.groupby("year")["count"].sum().reset_index()
            yearly = yearly[yearly["year"] >= 2015]
            fig_yr = px.line(
                yearly, x="year", y="count",
                markers=True,
                title="EV Registrations by Year",
                labels={"count": "Registrations", "year": "Model Year"},
                color_discrete_sequence=["#00d2ff"],
            )
            fig_yr.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis={"gridcolor": "#2d3748", "color": "#a0aec0"},
                yaxis={"gridcolor": "#2d3748", "color": "#a0aec0"},
                title_font={"color": "#a0aec0", "size": 14},
                font={"color": "#e2e8f0"},
                height=320,
            )
            st.plotly_chart(fig_yr, use_container_width=True)

        v3, v4 = st.columns(2)

        with v3:
            # Top 10 makes by count (horizontal bar)
            top_makes = (
                cat_df.groupby("make")["count"]
                      .sum()
                      .nlargest(10)
                      .reset_index()
                      .sort_values("count")
            )
            fig_makes = px.bar(
                top_makes, x="count", y="make",
                orientation="h",
                title="Top 10 Manufacturers by Fleet Size",
                color="count",
                color_continuous_scale="Blues",
                labels={"count": "Registrations", "make": "Make"},
            )
            fig_makes.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis={"gridcolor": "#2d3748", "color": "#a0aec0"},
                yaxis={"color": "#e2e8f0"},
                title_font={"color": "#a0aec0", "size": 14},
                coloraxis_showscale=False,
                font={"color": "#e2e8f0"},
                height=340,
            )
            st.plotly_chart(fig_makes, use_container_width=True)

        with v4:
            # Median range by make (top 10)
            range_by_make = (
                cat_df[cat_df["median_range"] > 0]
                      .groupby("make")["median_range"]
                      .median()
                      .nlargest(10)
                      .reset_index()
                      .sort_values("median_range")
            )
            fig_range = px.bar(
                range_by_make, x="median_range", y="make",
                orientation="h",
                title="Top 10 Manufacturers by Median Range",
                color="median_range",
                color_continuous_scale="Teal",
                labels={"median_range": "Median Range (mi)", "make": "Make"},
            )
            fig_range.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis={"gridcolor": "#2d3748", "color": "#a0aec0", "ticksuffix": " mi"},
                yaxis={"color": "#e2e8f0"},
                title_font={"color": "#a0aec0", "size": 14},
                coloraxis_showscale=False,
                font={"color": "#e2e8f0"},
                height=340,
            )
            st.plotly_chart(fig_range, use_container_width=True)

    except Exception as e:
        st.warning(f"Could not load visualisation data: {e}")

    # ── Footer ──────────────────────────────────────────────────────────────────
    st.divider()
    st.markdown("""
    <div style='text-align:center; color:#4a5568; font-size:12px; padding: 10px 0'>
      EV Intelligence System · Models: RandomForest · GradientBoosting ·
      Data: WA EV Population Dataset
    </div>
    """, unsafe_allow_html=True)
