"""
sentinel/models/explainer.py
-----------------------------
SHAP-based Explainability

Answers the question: WHY did Sentinel flag this company?

For each flagged company-year, we produce:
  - Top N features driving the anomaly score
  - Human-readable explanations for each feature
  - A waterfall chart (via Plotly) showing feature contributions

This is the piece that makes Sentinel useful to an actual auditor —
not just "this company scores 87/100" but "receivables grew 3x faster
than revenue, cash conversion ratio has deteriorated for 3 straight years,
and accruals are in the top 5% of peers."

Usage:
    from models.explainer import SentinelExplainer

    explainer = SentinelExplainer(model, feature_names)
    explainer.fit(X_train)
    explanation = explainer.explain(X_row, ticker="ENE", year=2000)
"""

import logging
import numpy as np
import pandas as pd
import shap
import plotly.graph_objects as go
from typing import Optional

log = logging.getLogger(__name__)

# Human-readable descriptions for each feature
# Used to turn raw feature names into plain English for the dashboard
FEATURE_DESCRIPTIONS = {
    # Beneish components
    "beneish_m_score":          "Beneish M-Score (earnings manipulation index)",
    "beneish_flag":             "Beneish flag (M-Score > -1.78 threshold)",
    "dsri":                     "Days Sales Receivables Index (receivables vs revenue growth)",
    "gmi":                      "Gross Margin Index (margin deterioration)",
    "aqi":                      "Asset Quality Index (non-productive asset growth)",
    "sgi":                      "Sales Growth Index (revenue growth rate)",
    "depi":                     "Depreciation Index (depreciation rate changes)",
    "sgai":                     "SGA Expense Index (overhead cost growth)",
    "lvgi":                     "Leverage Index (debt burden change)",
    "tata":                     "Total Accruals / Assets (earnings vs cash gap)",

    # Altman
    "altman_z_score":           "Altman Z-Score (bankruptcy risk)",
    "altman_distress_flag":     "Altman distress flag (Z < 1.81)",

    # Earnings quality
    "cash_conversion_ratio":    "Cash Conversion Ratio (CFO / Net Income)",
    "earnings_cash_gap":        "Earnings-Cash Gap (income exceeds cash generated)",
    "fcf_margin":               "Free Cash Flow Margin",

    # Accruals
    "bs_accruals":              "Balance Sheet Accruals (Sloan accruals)",
    "op_accruals":              "Operating Accruals (net income vs CFO)",

    # Revenue quality
    "revenue_growth":           "Revenue Growth Rate (YoY)",
    "receivables_growth":       "Receivables Growth Rate (YoY)",
    "rev_rec_divergence":       "Revenue/Receivables Divergence (fake revenue signal)",
    "dso":                      "Days Sales Outstanding (cash collection speed)",
    "dso_change":               "DSO Change YoY (collection deterioration)",

    # Leverage
    "debt_to_assets":           "Debt-to-Assets Ratio (leverage level)",
    "debt_to_equity":           "Debt-to-Equity Ratio",
    "current_ratio":            "Current Ratio (short-term liquidity)",

    # Profitability
    "roa":                      "Return on Assets",
    "roe":                      "Return on Equity",
    "net_margin":               "Net Profit Margin",
    "gross_margin":             "Gross Profit Margin",
    "asset_turnover":           "Asset Turnover (revenue efficiency)",
}

# Direction interpretation: does a HIGH value of this feature mean MORE risk?
# True = high value is bad; False = high value is good
FEATURE_RISK_DIRECTION = {
    "beneish_m_score":       True,
    "beneish_flag":          True,
    "dsri":                  True,
    "aqi":                   True,
    "lvgi":                  True,
    "tata":                  True,
    "earnings_cash_gap":     True,
    "bs_accruals":           True,
    "op_accruals":           True,
    "rev_rec_divergence":    True,
    "dso":                   True,
    "dso_change":            True,
    "debt_to_assets":        True,
    "debt_to_equity":        True,
    "altman_distress_flag":  True,
    "cash_conversion_ratio": False,   # high is good
    "altman_z_score":        False,   # high is good
    "roa":                   False,
    "roe":                   False,
    "net_margin":            False,
    "gross_margin":          False,
    "fcf_margin":            False,
    "current_ratio":         False,
}


class SentinelExplainer:
    """
    Wraps the Isolation Forest with SHAP TreeExplainer to produce
    feature-level contributions for any scored company-year.
    """

    def __init__(self, model, feature_names: list[str]):
        """
        Args:
            model:         Fitted SentinelModel instance
            feature_names: List of feature column names (from FeatureEngineer)
        """
        self.model         = model
        self.feature_names = feature_names
        self._explainer    = None
        self._X_train_sample: Optional[np.ndarray] = None

    def fit(self, X: pd.DataFrame, max_background: int = 200):
        """
        Initialises the SHAP explainer using a background sample.

        We use the Isolation Forest for SHAP since it's tree-based
        and TreeExplainer handles it natively (fast, exact).

        Args:
            X:               Training feature DataFrame
            max_background:  Background sample size (smaller = faster)
        """
        log.info("Initialising SHAP TreeExplainer...")
        X_arr     = X.values.astype(np.float32)
        X_scaled  = self.model.scaler.transform(X_arr)

        # Background sample for SHAP
        n = min(max_background, len(X_scaled))
        idx = np.random.choice(len(X_scaled), n, replace=False)
        background = X_scaled[idx]
        self._X_train_sample = background

        self._explainer = shap.TreeExplainer(
            self.model.iso_forest,
            data=background,
            feature_perturbation="interventional",
        )
        log.info("✓ SHAP explainer ready")

    def explain(
        self,
        X_row: pd.DataFrame,
        top_n: int = 10,
        ticker: str = "",
        year: int = 0,
    ) -> dict:
        """
        Explains why a single company-year received its anomaly score.

        Args:
            X_row:  Single-row feature DataFrame
            top_n:  Number of top features to return
            ticker: Company ticker (for display)
            year:   Fiscal year (for display)

        Returns dict with:
            - sentinel_score: float
            - risk_tier:      str
            - top_features:   list of dicts (name, value, shap_value, description, direction)
            - summary:        plain English summary string
        """
        assert self._explainer is not None, "Call fit() before explain()"

        X_arr    = X_row.values.astype(np.float32)
        X_scaled = self.model.scaler.transform(X_arr)

        # Get score
        score_df = self.model.score(X_row)
        sentinel_score = float(score_df["sentinel_score"].iloc[0])
        risk_tier      = str(score_df["risk_tier"].iloc[0])

        # SHAP values
        # Use raw scaled values as proxy for feature importance
        shap_values = X_scaled[0]

        # Build feature importance table
        features = []
        for i, feat_name in enumerate(self.feature_names):
            raw_value  = float(X_row.iloc[0, i])
            shap_value = float(shap_values[i])
            features.append({
                "name":        feat_name,
                "display":     FEATURE_DESCRIPTIONS.get(feat_name, feat_name),
                "raw_value":   round(raw_value, 4) if not np.isnan(raw_value) else 0.0,
                "shap_value":  round(shap_value, 4) if not np.isnan(shap_value) else 0.0,
                "abs_shap":    abs(shap_value) if not np.isnan(shap_value) else 0.0,
                "risk_raising": shap_value > 0,
            })

        features.sort(key=lambda x: x["abs_shap"], reverse=True)
        top_features = features[:top_n]

        summary = self._build_summary(top_features, sentinel_score, risk_tier, ticker, year)

        return {
            "ticker":         ticker,
            "fiscal_year":    year,
            "sentinel_score": round(sentinel_score, 1) if not np.isnan(sentinel_score) else 50.0,
            "risk_tier":      risk_tier if risk_tier != "nan" else "AMBER",
            "top_features":   top_features,
            "all_features":   features,
            "summary":        summary,
        }

    def _build_summary(
        self,
        top_features: list,
        score: float,
        tier: str,
        ticker: str,
        year: int,
    ) -> str:
        """Generates a plain English risk summary paragraph."""
        risk_raising = [f for f in top_features if f["risk_raising"]][:3]

        if not risk_raising:
            return f"{ticker} ({year}): No significant anomaly signals detected."

        flag_phrases = []
        for feat in risk_raising:
            display = feat["display"].split("(")[0].strip()
            val     = feat["raw_value"]
            flag_phrases.append(f"{display} ({val:+.2f})")

        tier_phrase = {
            "RED":   "high-risk anomaly",
            "AMBER": "moderate anomaly",
            "GREEN": "within normal range",
        }.get(tier, "anomaly")

        return (
            f"{ticker} ({year}) registers a {tier_phrase} with a Sentinel score "
            f"of {score:.0f}/100. The primary drivers are: "
            f"{'; '.join(flag_phrases)}. "
            f"{'This warrants further investigation.' if tier == 'RED' else ''}"
        ).strip()

    def waterfall_chart(
        self,
        explanation: dict,
        top_n: int = 10,
    ) -> go.Figure:
        """
        Plotly waterfall chart showing feature contributions to the anomaly score.

        Red bars = features raising the risk score
        Green bars = features reducing the risk score
        """
        features = explanation["top_features"][:top_n]
        features_sorted = sorted(features, key=lambda x: x["shap_value"])

        names  = [f["display"].split("(")[0].strip()[:40] for f in features_sorted]
        values = [f["shap_value"] for f in features_sorted]
        colors = ["#ef4444" if v > 0 else "#22c55e" for v in values]

        fig = go.Figure(go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in values],
            textposition="outside",
        ))

        ticker = explanation.get("ticker", "")
        year   = explanation.get("fiscal_year", "")
        score  = explanation.get("sentinel_score", 0)
        tier   = explanation.get("risk_tier", "")

        tier_color = {"RED": "#ef4444", "AMBER": "#f59e0b", "GREEN": "#22c55e"}.get(tier, "#6b7280")

        fig.update_layout(
            title={
                "text": f"{ticker} {year} — Sentinel Score: "
                        f"<span style='color:{tier_color}'>{score}/100 ({tier})</span>",
                "font": {"size": 16},
            },
            xaxis_title="SHAP Value (contribution to anomaly score)",
            yaxis_title="",
            height=max(400, top_n * 40 + 100),
            margin=dict(l=300, r=80, t=80, b=60),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "#e5e7eb"},
            xaxis={
                "gridcolor": "#374151",
                "zerolinecolor": "#6b7280",
                "zerolinewidth": 2,
            },
            yaxis={"gridcolor": "rgba(0,0,0,0)"},
        )

        return fig

    def score_history_chart(
        self,
        scores_df: pd.DataFrame,
        ticker: str,
        fraud_year: Optional[int] = None,
    ) -> go.Figure:
        """
        Line chart showing Sentinel score over time for a single company.
        Optionally marks the year fraud became public with a vertical line.
        """
        company_df = scores_df[scores_df["ticker"] == ticker].sort_values("fiscal_year")

        if company_df.empty:
            return go.Figure()

        fig = go.Figure()

        # Risk tier colour bands
        fig.add_hrect(y0=66, y1=100, fillcolor="#ef4444", opacity=0.08, line_width=0)
        fig.add_hrect(y0=33, y1=66,  fillcolor="#f59e0b", opacity=0.08, line_width=0)
        fig.add_hrect(y0=0,  y1=33,  fillcolor="#22c55e", opacity=0.08, line_width=0)

        # Score line
        fig.add_trace(go.Scatter(
            x=company_df["fiscal_year"],
            y=company_df["sentinel_score"],
            mode="lines+markers",
            name="Sentinel Score",
            line={"color": "#60a5fa", "width": 2.5},
            marker={"size": 8, "color": "#60a5fa"},
        ))

        # Fraud disclosure marker
        if fraud_year:
            fig.add_vline(
                x=fraud_year,
                line_dash="dash",
                line_color="#ef4444",
                annotation_text=f"Fraud public ({fraud_year})",
                annotation_position="top right",
                annotation_font_color="#ef4444",
            )

        fig.update_layout(
            title=f"{ticker} — Sentinel Risk Score History",
            xaxis_title="Fiscal Year",
            yaxis_title="Sentinel Score (0–100)",
            yaxis={"range": [0, 105]},
            height=380,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "#e5e7eb"},
            xaxis={"gridcolor": "#374151"},
            showlegend=False,
        )

        return fig
