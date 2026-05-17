"""
sentinel/dashboard/app.py
--------------------------
Sentinel Dashboard — Streamlit UI

Three screens:
  1. Company Lookup    — type any ticker, get risk score + explainability
  2. Leaderboard       — most anomalous companies in the current dataset
  3. Fraud Gallery     — historical fraud cases with pre-computed scores

Run with:
    streamlit run dashboard/app.py
"""

import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.edgar_pipeline import EdgarPipeline
from features.engineer import FeatureEngineer
from models.anomaly import SentinelModel
from models.explainer import SentinelExplainer

log = logging.getLogger(__name__)

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentinel — Financial Anomaly Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@300;400;500;600&display=swap');

    .stApp { background-color: #0a0e1a; }

    .sentinel-header {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.4rem;
        font-weight: 600;
        color: #60a5fa;
        letter-spacing: -0.02em;
        margin-bottom: 0;
    }
    .sentinel-sub {
        font-family: 'Inter', sans-serif;
        font-size: 0.95rem;
        color: #6b7280;
        margin-top: 0.2rem;
        margin-bottom: 2rem;
    }

    .metric-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.2rem;
        font-weight: 600;
        line-height: 1;
    }
    .metric-label {
        font-family: 'Inter', sans-serif;
        font-size: 0.75rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 0.3rem;
    }

    .risk-red   { color: #ef4444; }
    .risk-amber { color: #f59e0b; }
    .risk-green { color: #22c55e; }

    .badge {
        display: inline-block;
        padding: 0.2rem 0.8rem;
        border-radius: 99px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-red   { background: #7f1d1d; color: #fca5a5; }
    .badge-amber { background: #78350f; color: #fcd34d; }
    .badge-green { background: #14532d; color: #86efac; }

    .feature-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.5rem 0;
        border-bottom: 1px solid #1f2937;
        font-family: 'Inter', sans-serif;
        font-size: 0.85rem;
    }
    .feature-name { color: #d1d5db; }
    .feature-val  { font-family: 'JetBrains Mono', monospace; color: #9ca3af; }

    .summary-box {
        background: #111827;
        border-left: 3px solid #60a5fa;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        font-family: 'Inter', sans-serif;
        font-size: 0.9rem;
        color: #d1d5db;
        line-height: 1.6;
    }

    .fraud-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .fraud-title {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.1rem;
        color: #f87171;
        font-weight: 600;
    }
    .fraud-meta {
        font-family: 'Inter', sans-serif;
        font-size: 0.8rem;
        color: #6b7280;
        margin-top: 0.2rem;
    }

    div[data-testid="stSidebar"] {
        background-color: #0d1117;
        border-right: 1px solid #1f2937;
    }

    .stSelectbox label, .stTextInput label {
        font-family: 'Inter', sans-serif;
        color: #9ca3af !important;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
</style>
""", unsafe_allow_html=True)

# ── Session State & Caching ───────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading Sentinel model...")
def load_model_and_data():
    """
    Loads or trains the full pipeline.
    Cached by Streamlit — runs once per session.
    """
    pipeline = EdgarPipeline()
    engineer = FeatureEngineer()

    weights_path = Path("models/weights")

    # Try to load pre-trained model
    if weights_path.exists() and (weights_path / "config.pkl").exists():
        log.info("Loading pre-trained model from disk...")
        model = SentinelModel().load(str(weights_path))
        financials = pd.read_parquet("data/processed/financials.parquet")
        features, meta = engineer.build_features(financials)

    else:
        # First run: pull data and train
        log.info("First run: pulling S&P 500 data and training model...")
        financials = pipeline.get_sp500_financials()
        features, meta = engineer.build_features(financials)
        model = SentinelModel()
        model.fit(features)
        model.save(str(weights_path))

    # Score the full dataset
    scores = model.score(features, meta)

    # SHAP explainer
    explainer = SentinelExplainer(model, engineer.feature_names)
    explainer.fit(features)

    return pipeline, engineer, model, explainer, financials, features, meta, scores


@st.cache_data(show_spinner="Scoring company...")
def score_company(ticker: str, _pipeline, _engineer, _model, _explainer):
    """Pulls, engineers, and scores a single company. Cached per ticker."""
    df = _pipeline.get_company_financials(ticker)
    if df.empty:
        return None, None, None

    features, meta = _engineer.build_features(df)
    if features.empty:
        return None, None, None

    scores   = _model.score(features, meta)
    # Explain most recent year
    latest_idx = scores.index[-1]
    explanation = _explainer.explain(
        features.iloc[[latest_idx]],
        ticker=ticker.upper(),
        year=int(meta["fiscal_year"].iloc[latest_idx])
        if "fiscal_year" in meta.columns else 0,
    )
    return scores, features, explanation


# ── Sidebar ───────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style='font-family: JetBrains Mono, monospace; color: #60a5fa;
                    font-size: 1.1rem; font-weight: 600; margin-bottom: 0.2rem;'>
            🛡️ SENTINEL
        </div>
        <div style='font-size: 0.7rem; color: #4b5563; margin-bottom: 1.5rem;'>
            Financial Anomaly Detection Engine
        </div>
        """, unsafe_allow_html=True)

        page = st.radio(
            "Navigation",
            ["Company Lookup", "Risk Leaderboard", "Fraud Gallery"],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("""
        <div style='font-size: 0.7rem; color: #4b5563; line-height: 1.6;'>
        <b style='color: #6b7280;'>How it works</b><br>
        Sentinel uses an ensemble of Isolation Forest + Autoencoder
        to detect anomalies in SEC financial filings.
        Scores are peer-normalised within industry groups.<br><br>
        <b style='color: #6b7280;'>Data source</b><br>
        SEC EDGAR XBRL API — free, no API key required.<br><br>
        <b style='color: #ef4444;'>⚠ Not investment advice.</b>
        </div>
        """, unsafe_allow_html=True)

    return page


# ── Page 1: Company Lookup ────────────────────────────────────────────────────
def page_company_lookup(pipeline, engineer, model, explainer, all_scores):
    st.markdown("""
    <div class='sentinel-header'>Company Risk Lookup</div>
    <div class='sentinel-sub'>Enter any publicly traded ticker to analyse its financial statements</div>
    """, unsafe_allow_html=True)

    col_input, col_btn = st.columns([3, 1])
    with col_input:
        ticker = st.text_input(
            "Ticker", placeholder="e.g. TSLA, AAPL, META", label_visibility="collapsed"
        ).strip().upper()
    with col_btn:
        search = st.button("Analyse →", use_container_width=True, type="primary")

    if not ticker:
        # Show instructions
        st.markdown("""
        <div style='margin-top: 3rem; text-align: center; color: #374151;
                    font-family: JetBrains Mono, monospace; font-size: 0.85rem;'>
            Enter a ticker above to run the anomaly detection pipeline.
        </div>
        """, unsafe_allow_html=True)
        return

    scores, features, explanation = score_company(
        ticker, pipeline, engineer, model, explainer
    )

    if scores is None:
        st.error(f"Could not retrieve data for '{ticker}'. Check the ticker and try again.")
        return

    latest = scores.iloc[-1]
    score  = float(latest["sentinel_score"])
    tier   = str(latest["risk_tier"])
    year   = int(latest.get("fiscal_year", 0))

    tier_class = {"RED": "risk-red", "AMBER": "risk-amber", "GREEN": "risk-green"}.get(tier,  "risk-amber")
    badge_class = {"RED": "badge-red", "AMBER": "badge-amber", "GREEN": "badge-green"}.get(tier, "badge-amber")

    # ── Score Header ──────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value {tier_class}'>{score:.0f}</div>
            <div class='metric-label'>Sentinel Score</div>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value' style='font-size:1.4rem; padding-top: 0.4rem;'>
                <span class='badge {badge_class}'>{tier}</span>
            </div>
            <div class='metric-label'>Risk Tier</div>
        </div>""", unsafe_allow_html=True)

    with c3:
        iso_score = float(latest.get("iso_score", 0))
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value' style='color:#818cf8'>{iso_score:.0f}</div>
            <div class='metric-label'>Isolation Forest</div>
        </div>""", unsafe_allow_html=True)

    with c4:
        ae_score = float(latest.get("ae_score", 0))
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value' style='color:#34d399'>{ae_score:.0f}</div>
            <div class='metric-label'>Autoencoder</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Two-column layout: history + explanation ───────────────────────────────
    left, right = st.columns([1.2, 1])

    with left:
        st.markdown("**Score History**")
        # Build history chart
        from models.explainer import SentinelExplainer as SE
        

        # Simple fallback history chart
        fig = go.Figure()
        fig.add_hrect(y0=66, y1=100, fillcolor="#ef4444", opacity=0.07, line_width=0)
        fig.add_hrect(y0=33, y1=66,  fillcolor="#f59e0b", opacity=0.07, line_width=0)
        fig.add_hrect(y0=0,  y1=33,  fillcolor="#22c55e", opacity=0.07, line_width=0)
        fig.add_trace(go.Scatter(
            x=scores.get("fiscal_year", range(len(scores))),
            y=scores["sentinel_score"],
            mode="lines+markers",
            line={"color": "#60a5fa", "width": 2.5},
            marker={"size": 7},
            name="Sentinel Score"
        ))
        fig.update_layout(
            height=300, margin=dict(l=10, r=10, t=10, b=40),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "#9ca3af"},
            xaxis={"gridcolor": "#1f2937", "title": "Fiscal Year"},
            yaxis={"gridcolor": "#1f2937", "range": [0, 105], "title": "Score"},
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Summary box
        if explanation:
            st.markdown(f"""
            <div class='summary-box'>{explanation['summary']}</div>
            """, unsafe_allow_html=True)

    with right:
        st.markdown("**Top Risk Drivers (SHAP)**")
        if explanation and explanation.get("top_features"):
            top = explanation["top_features"][:8]

            bars = go.Figure(go.Bar(
                x=[f["shap_value"] for f in top],
                y=[f["display"].split("(")[0].strip()[:35] for f in top],
                orientation="h",
                marker_color=["#ef4444" if f["risk_raising"] else "#22c55e" for f in top],
                text=[f"{f['shap_value']:+.3f}" for f in top],
                textposition="outside",
            ))
            bars.update_layout(
                height=340, margin=dict(l=10, r=60, t=10, b=30),
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font={"color": "#9ca3af", "size": 11},
                xaxis={"gridcolor": "#1f2937", "zerolinecolor": "#374151",
                       "zerolinewidth": 2},
                yaxis={"gridcolor": "rgba(0,0,0,0)"},
                showlegend=False,
            )
            st.plotly_chart(bars, use_container_width=True)


# ── Page 2: Risk Leaderboard ──────────────────────────────────────────────────
def page_leaderboard(all_scores):
    st.markdown("""
    <div class='sentinel-header'>Risk Leaderboard</div>
    <div class='sentinel-sub'>Most anomalous companies in the current dataset, ranked by Sentinel score</div>
    """, unsafe_allow_html=True)

    if all_scores is None or all_scores.empty:
        st.info("Run the pipeline first to generate scores.")
        return

    # Latest year per company
    if "fiscal_year" in all_scores.columns:
        latest = all_scores.sort_values("fiscal_year").groupby("ticker").last().reset_index()
    else:
        latest = all_scores.copy()

    latest = latest.sort_values("sentinel_score", ascending=False)

    # Filter controls
    col_tier, col_n = st.columns([2, 1])
    with col_tier:
        tier_filter = st.multiselect(
            "Risk Tier", ["RED", "AMBER", "GREEN"],
            default=["RED", "AMBER"]
        )
    with col_n:
        top_n = st.slider("Show top N", 10, 100, 25)

    filtered = latest[latest["risk_tier"].isin(tier_filter)].head(top_n)

    if filtered.empty:
        st.info("No companies match the filter.")
        return

    # Scatter: score distribution
    fig = px.scatter(
        filtered,
        x="iso_score", y="ae_score",
        color="risk_tier",
        size="sentinel_score",
        hover_name="ticker" if "ticker" in filtered.columns else None,
        color_discrete_map={"RED": "#ef4444", "AMBER": "#f59e0b", "GREEN": "#22c55e"},
        title="Isolation Forest vs Autoencoder Score (size = Sentinel score)",
        labels={"iso_score": "Isolation Forest Score", "ae_score": "Autoencoder Score"},
    )
    fig.update_layout(
        height=420,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#9ca3af"},
        xaxis={"gridcolor": "#1f2937"},
        yaxis={"gridcolor": "#1f2937"},
    )
    st.plotly_chart(fig, use_container_width=True)

    # Table
    display_cols = ["ticker", "fiscal_year", "sentinel_score", "iso_score",
                    "ae_score", "risk_tier"]
    display_cols = [c for c in display_cols if c in filtered.columns]

    st.dataframe(
        filtered[display_cols].style.background_gradient(
            subset=["sentinel_score"], cmap="RdYlGn_r"
        ),
        use_container_width=True,
        height=400,
    )


# ── Page 3: Fraud Gallery ─────────────────────────────────────────────────────
def page_fraud_gallery(pipeline, engineer, model, explainer):
    st.markdown("""
    <div class='sentinel-header'>Fraud Gallery</div>
    <div class='sentinel-sub'>
        Historical fraud cases — did Sentinel flag them before the fraud became public?
    </div>
    """, unsafe_allow_html=True)

    from data.edgar_pipeline import KNOWN_FRAUDS

    FRAUD_DESCRIPTIONS = {
        "ENE":   ("Enron Corporation",    2001, "Hid billions in debt via SPVs. One of the largest bankruptcies in US history."),
        "WCOEQ": ("WorldCom",             2002, "Capitalised $3.8B in operating expenses to inflate assets. Largest accounting fraud at the time."),
        "TYCO":  ("Tyco International",   2002, "Executives looted $600M via unauthorised bonuses and forgiven loans."),
        "HLTH":  ("HealthSouth",          2003, "Inflated earnings by $2.7B to meet Wall Street targets. 15 executives pled guilty."),
        "LK":    ("Luckin Coffee",        2020, "Fabricated $310M in sales. Went from IPO darling to delisted in 18 months."),
    }

    selected = st.selectbox(
        "Select a fraud case",
        list(KNOWN_FRAUDS.keys()),
        format_func=lambda t: f"{t} — {FRAUD_DESCRIPTIONS.get(t, ('', 0, ''))[0]}"
    )

    fraud_year = KNOWN_FRAUDS[selected]
    name, _, description = FRAUD_DESCRIPTIONS.get(selected, (selected, fraud_year, ""))

    st.markdown(f"""
    <div class='fraud-card'>
        <div class='fraud-title'>{name} ({selected})</div>
        <div class='fraud-meta'>Fraud became public: {fraud_year}</div>
        <div style='margin-top: 0.8rem; font-family: Inter, sans-serif;
                    font-size: 0.85rem; color: #9ca3af; line-height: 1.6;'>
            {description}
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner(f"Pulling {selected} data from SEC EDGAR..."):
        scores, features, explanation = score_company(
            selected, pipeline, engineer, model, explainer
        )

    if scores is None:
        st.warning(f"Could not retrieve data for {selected} — the company may be "
                   f"delisted and not available via EDGAR's XBRL API.")
        st.info("This is common for older fraud cases. "
                "In a production system, historical XBRL data would be pre-loaded.")
        return

    # Score history
    st.markdown("**Sentinel Score History**")
    fig = go.Figure()
    fig.add_hrect(y0=66, y1=100, fillcolor="#ef4444", opacity=0.08, line_width=0)
    fig.add_hrect(y0=33, y1=66,  fillcolor="#f59e0b", opacity=0.08, line_width=0)
    fig.add_hrect(y0=0,  y1=33,  fillcolor="#22c55e", opacity=0.08, line_width=0)

    if "fiscal_year" in scores.columns:
        x_vals = scores["fiscal_year"]
    else:
        x_vals = list(range(len(scores)))

    fig.add_trace(go.Scatter(
        x=x_vals, y=scores["sentinel_score"],
        mode="lines+markers",
        line={"color": "#60a5fa", "width": 2.5},
        marker={"size": 8},
    ))
    fig.add_vline(
        x=fraud_year, line_dash="dash", line_color="#ef4444",
        annotation_text=f"Fraud public ({fraud_year})",
        annotation_position="top right",
        annotation_font_color="#ef4444",
    )
    fig.update_layout(
        height=340,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#9ca3af"},
        xaxis={"gridcolor": "#1f2937", "title": "Fiscal Year"},
        yaxis={"gridcolor": "#1f2937", "range": [0, 105], "title": "Sentinel Score"},
        showlegend=False,
        margin=dict(l=10, r=10, t=20, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)

    if explanation:
        st.markdown(f"""
        <div class='summary-box'>{explanation['summary']}</div>
        """, unsafe_allow_html=True)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # Header
    st.markdown("""
    <div style='display: flex; align-items: baseline; gap: 0.8rem; margin-bottom: 0;'>
        <span class='sentinel-header'>🛡️ SENTINEL</span>
        <span style='font-family: JetBrains Mono, monospace; font-size: 0.8rem;
                     color: #374151; margin-bottom: 0.3rem;'>v1.0</span>
    </div>
    <div class='sentinel-sub'>
        ML-powered financial statement anomaly detection &nbsp;·&nbsp;
        SEC EDGAR &nbsp;·&nbsp; Isolation Forest + Autoencoder ensemble
    </div>
    """, unsafe_allow_html=True)

    page = render_sidebar()

    # Load everything
    with st.spinner("Initialising Sentinel..."):
        try:
            (pipeline, engineer, model, explainer,
             financials, features, meta, all_scores) = load_model_and_data()
        except Exception as e:
            st.error(f"Failed to initialise: {e}")
            st.info("Make sure you've installed requirements: `pip install -r requirements.txt`")
            return

    # Route pages
    if page == "Company Lookup":
        page_company_lookup(pipeline, engineer, model, explainer, all_scores)
    elif page == "Risk Leaderboard":
        page_leaderboard(all_scores)
    elif page == "Fraud Gallery":
        page_fraud_gallery(pipeline, engineer, model, explainer)


if __name__ == "__main__":
    main()
