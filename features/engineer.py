"""
sentinel/features/engineer.py
-------------------------------
Feature Engineering Pipeline

Three tiers of features:
  Tier 1 — Classic academic fraud models (Beneish M-Score, Altman Z-Score)
  Tier 2 — Custom engineered signals (earnings quality, accruals, divergence)
  Tier 3 — Temporal features (trends, peer-normalised deviations)

The output is a single feature matrix X ready for anomaly model training.

Usage:
    from features.engineer import FeatureEngineer

    fe = FeatureEngineer()
    X, meta = fe.build_features(financials_df)
"""

import logging
import numpy as np
import pandas as pd
from typing import Tuple

log = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Transforms raw annual financial data into a rich feature matrix.

    Input:  DataFrame from EdgarPipeline (one row per company-year)
    Output: Feature matrix X (numpy array) + metadata DataFrame
    """

    def __init__(self, min_years: int = 3):
        """
        Args:
            min_years: Minimum years of history required to compute
                       temporal features. Companies with fewer years
                       are dropped.
        """
        self.min_years   = min_years
        self.feature_names: list[str] = []

    # ── Entry Point ───────────────────────────────────────────────────────────
    def build_features(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Full feature engineering pipeline.

        Returns:
            features_df: DataFrame of all engineered features (one row per
                         company-year, aligned with meta_df)
            meta_df:     Metadata columns (ticker, fiscal_year, labels, etc.)
                         kept separate so they don't pollute the feature matrix
        """
        log.info(f"Engineering features for {len(df):,} company-years...")
        df = df.copy()

        # Sort so temporal calculations are correct
        df = df.sort_values(["ticker", "fiscal_year"]).reset_index(drop=True)

        # ── Tier 1: Classic Models ────────────────────────────────────────────
        df = self._beneish_m_score(df)
        df = self._altman_z_score(df)

        # ── Tier 2: Custom Signals ────────────────────────────────────────────
        df = self._earnings_quality_features(df)
        df = self._accruals_features(df)
        df = self._revenue_quality_features(df)
        df = self._leverage_liquidity_features(df)
        df = self._profitability_features(df)

        # ── Tier 3: Temporal Features ─────────────────────────────────────────
        df = self._temporal_features(df)
        df = self._peer_normalisation(df)

        # ── Assemble Output ───────────────────────────────────────────────────
        meta_cols = [
            "ticker", "fiscal_year",
            "fraud_label", "fraud_case", "fraud_year",  # present in fraud set
            "revenue", "net_income", "total_assets",    # keep raw for display
        ]
        meta_cols = [c for c in meta_cols if c in df.columns]

        feature_cols = [
            c for c in df.columns
            if c not in meta_cols
            and df[c].dtype in [np.float64, np.int64, float, int]
            and not c.startswith("_")
        ]

        self.feature_names = feature_cols

        # Drop rows with too many NaN features (< 70% coverage)
        features_df = df[feature_cols].copy()
        coverage    = features_df.notna().mean(axis=1)
        mask        = coverage >= 0.70
        features_df = features_df[mask]
        meta_df     = df[meta_cols][mask].reset_index(drop=True)
        features_df = features_df.reset_index(drop=True)

        # Fill remaining NaNs with column median (safer than mean for skewed data)
        features_df = features_df.fillna(features_df.median())

        log.info(
            f"Feature matrix: {features_df.shape[0]} rows × "
            f"{features_df.shape[1]} features"
        )
        return features_df, meta_df

    # ── Tier 1: Beneish M-Score ───────────────────────────────────────────────
    def _beneish_m_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Beneish (1999) M-Score: 8-variable model for earnings manipulation.
        M-Score > -1.78 suggests possible manipulation.

        Each ratio measures a different distortion channel.
        """
        g = df.groupby("ticker")

        # DSRI: Days Sales Receivables Index
        # Rising receivables relative to sales = possible fake revenue
        df["dsri"] = (
            (df["accounts_receivable"] / df["revenue"]) /
            g["accounts_receivable"].shift(1).div(g["revenue"].shift(1))
        ).replace([np.inf, -np.inf], np.nan)

        # GMI: Gross Margin Index
        # Deteriorating gross margin = pressure to manipulate
        df["gmi"] = (
            g["gross_profit"].shift(1).div(g["revenue"].shift(1)) /
            (df["gross_profit"] / df["revenue"])
        ).replace([np.inf, -np.inf], np.nan)

        # AQI: Asset Quality Index
        # Non-current assets excluding PPE relative to total assets
        # High = more opportunity to capitalise costs
        df["_non_current_non_ppe"] = (
            df["total_assets"]
            - df.get("current_assets", df["total_assets"] * 0.4)
            - df.get("ppe_net", df["total_assets"] * 0.2)
        ).clip(lower=0)
        df["aqi"] = (
            (df["_non_current_non_ppe"] / df["total_assets"]) /
            (g["_non_current_non_ppe"].shift(1) / g["total_assets"].shift(1))
        ).replace([np.inf, -np.inf], np.nan)

        # SGI: Sales Growth Index
        # High growth creates incentive to meet expectations
        df["sgi"] = (df["revenue"] / g["revenue"].shift(1)).replace(
            [np.inf, -np.inf], np.nan
        )

        # DEPI: Depreciation Index
        # Falling depreciation rate = extending asset lives to boost earnings
        df["_depr_rate"] = df["depreciation"] / (
            df["depreciation"] + df.get("ppe_net", df["total_assets"] * 0.2)
        )
        df["depi"] = (
            g["_depr_rate"].shift(1) / df["_depr_rate"]
        ).replace([np.inf, -np.inf], np.nan)

        # SGAI: SGA Expense Index
        # Disproportionate SGA growth = operational deterioration
        df["sgai"] = (
            (df["sga_expense"] / df["revenue"]) /
            (g["sga_expense"].shift(1) / g["revenue"].shift(1))
        ).replace([np.inf, -np.inf], np.nan)

        # LVGI: Leverage Index
        # Rising leverage = debt covenant pressure → manipulation incentive
        df["_total_debt_proxy"] = df.get(
            "long_term_debt",
            df["total_liabilities"] * 0.5
        )
        df["lvgi"] = (
            (df["_total_debt_proxy"] / df["total_assets"]) /
            (g["_total_debt_proxy"].shift(1) / g["total_assets"].shift(1))
        ).replace([np.inf, -np.inf], np.nan)

        # TATA: Total Accruals to Total Assets
        # High accruals = earnings not backed by cash (core manipulation signal)
        df["tata"] = (
            (df["net_income"] - df["cfo"]) / df["total_assets"]
        ).replace([np.inf, -np.inf], np.nan)

        # Beneish M-Score (original coefficients)
        df["beneish_m_score"] = (
            -4.840
            + 0.920  * df["dsri"].fillna(1)
            + 0.528  * df["gmi"].fillna(1)
            + 0.404  * df["aqi"].fillna(1)
            + 0.892  * df["sgi"].fillna(1)
            + 0.115  * df["depi"].fillna(1)
            - 0.172  * df["sgai"].fillna(1)
            + 4.679  * df["tata"].fillna(0)
            - 0.327  * df["lvgi"].fillna(1)
        )

        # Binary flag at the canonical -1.78 threshold
        df["beneish_flag"] = (df["beneish_m_score"] > -1.78).astype(int)

        log.info("✓ Beneish M-Score computed")
        return df

    # ── Tier 1: Altman Z-Score ────────────────────────────────────────────────
    def _altman_z_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Altman (1968) Z-Score: bankruptcy predictor.
        Z < 1.81 = distress zone; 1.81–2.99 = grey zone; >2.99 = safe.

        Distress creates incentive to manipulate — so low Z-Scores are
        a correlated fraud risk factor even beyond bankruptcy prediction.
        """
        working_capital = (
            df.get("current_assets", df["total_assets"] * 0.4)
            - df.get("current_liabilities", df["total_liabilities"] * 0.4)
        )

        df["z_x1"] = working_capital / df["total_assets"]
        df["z_x2"] = df["retained_earnings"] / df["total_assets"]
        df["z_x3"] = df["operating_income"] / df["total_assets"]
        # X4: market value of equity / book value of debt
        # We use book equity as proxy (no market data in this module)
        df["z_x4"] = df["stockholders_equity"] / df["total_liabilities"].replace(0, np.nan)
        df["z_x5"] = df["revenue"] / df["total_assets"]

        df["altman_z_score"] = (
            1.2 * df["z_x1"].fillna(0)
            + 1.4 * df["z_x2"].fillna(0)
            + 3.3 * df["z_x3"].fillna(0)
            + 0.6 * df["z_x4"].fillna(1)
            + 1.0 * df["z_x5"].fillna(0)
        )

        df["altman_distress_flag"] = (df["altman_z_score"] < 1.81).astype(int)

        log.info("✓ Altman Z-Score computed")
        return df

    # ── Tier 2: Earnings Quality ──────────────────────────────────────────────
    def _earnings_quality_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cash conversion quality: is net income backed by real cash?

        The most reliable fraud signal — you can inflate accounting earnings
        but you can't fake cash. A persistent gap between net income and
        operating cash flow is a major red flag.
        """
        # Cash conversion ratio: CFO / Net Income
        # < 1 means earnings exceed cash generated (accruals-heavy)
        df["cash_conversion_ratio"] = (
            df["cfo"] / df["net_income"].replace(0, np.nan)
        ).replace([np.inf, -np.inf], np.nan).clip(-5, 5)

        # Earnings-to-cash gap (normalised by assets)
        df["earnings_cash_gap"] = (
            (df["net_income"] - df["cfo"]) / df["total_assets"]
        ).replace([np.inf, -np.inf], np.nan)

        # Free cash flow margin
        capex = df.get("capex", df["total_assets"] * 0.03)
        df["fcf"] = df["cfo"] - capex.abs()
        df["fcf_margin"] = (df["fcf"] / df["revenue"].replace(0, np.nan)
                            ).replace([np.inf, -np.inf], np.nan)

        log.info("✓ Earnings quality features computed")
        return df

    # ── Tier 2: Accruals ──────────────────────────────────────────────────────
    def _accruals_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Sloan (1996) accruals anomaly: high accruals predict lower future returns
        and are associated with earnings manipulation.
        """
        # Balance-sheet accruals (Sloan 1996)
        g = df.groupby("ticker")
        df["_delta_assets"]  = df["total_assets"] - g["total_assets"].shift(1)
        df["_delta_liab"]    = df["total_liabilities"] - g["total_liabilities"].shift(1)
        df["_delta_cash"]    = df["cash"] - g["cash"].shift(1)
        df["_delta_debt"]    = df.get("long_term_debt", pd.Series(0, index=df.index))
        df["_delta_debt"]    = df["_delta_debt"] - g["_delta_debt"].shift(1)

        df["bs_accruals"] = (
            (df["_delta_assets"] - df["_delta_cash"])
            - (df["_delta_liab"] - df["_delta_debt"])
        ) / df["total_assets"].replace(0, np.nan)

        df["bs_accruals"] = df["bs_accruals"].replace(
            [np.inf, -np.inf], np.nan
        ).clip(-1, 1)

        # Operating accruals: net income minus CFO, scaled
        df["op_accruals"] = (
            (df["net_income"] - df["cfo"]) / df["total_assets"].replace(0, np.nan)
        ).clip(-1, 1)

        log.info("✓ Accruals features computed")
        return df

    # ── Tier 2: Revenue Quality ───────────────────────────────────────────────
    def _revenue_quality_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Receivables divergence: if revenue is growing but receivables are
        growing even faster, the company may be booking revenue before
        cash is actually collected — a classic top-line manipulation signal.
        """
        g = df.groupby("ticker")

        df["revenue_growth"] = (
            df["revenue"] / g["revenue"].shift(1) - 1
        ).replace([np.inf, -np.inf], np.nan).clip(-1, 3)

        df["receivables_growth"] = (
            df["accounts_receivable"] / g["accounts_receivable"].shift(1) - 1
        ).replace([np.inf, -np.inf], np.nan).clip(-1, 3)

        # Divergence: positive = receivables growing faster than revenue (bad)
        df["rev_rec_divergence"] = (
            df["receivables_growth"] - df["revenue_growth"]
        )

        # Days Sales Outstanding (DSO): how long to collect cash
        # Rising DSO = revenue recognition issues
        df["dso"] = (
            df["accounts_receivable"] / df["revenue"] * 365
        ).replace([np.inf, -np.inf], np.nan).clip(0, 365)

        df["dso_change"] = (
            df["dso"] - g["dso"].shift(1)
        ).replace([np.inf, -np.inf], np.nan)

        log.info("✓ Revenue quality features computed")
        return df

    # ── Tier 2: Leverage & Liquidity ──────────────────────────────────────────
    def _leverage_liquidity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Financial stability ratios."""
        df["debt_to_assets"] = (
            df["total_liabilities"] / df["total_assets"].replace(0, np.nan)
        ).clip(0, 5)

        df["debt_to_equity"] = (
            df["total_liabilities"] /
            df["stockholders_equity"].replace(0, np.nan)
        ).replace([np.inf, -np.inf], np.nan).clip(-20, 20)

        df["current_ratio"] = (
            df.get("current_assets", df["total_assets"] * 0.4) /
            df.get("current_liabilities", df["total_liabilities"] * 0.4).replace(0, np.nan)
        ).clip(0, 20)

        df["interest_coverage"] = (
            df["operating_income"] /
            (df["total_liabilities"] * 0.05).replace(0, np.nan)  # rough interest proxy
        ).replace([np.inf, -np.inf], np.nan).clip(-20, 20)

        log.info("✓ Leverage & liquidity features computed")
        return df

    # ── Tier 2: Profitability ─────────────────────────────────────────────────
    def _profitability_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return ratios and margin metrics."""
        df["roa"] = (df["net_income"] / df["total_assets"]).clip(-1, 1)
        df["roe"] = (
            df["net_income"] /
            df["stockholders_equity"].replace(0, np.nan)
        ).replace([np.inf, -np.inf], np.nan).clip(-5, 5)

        df["net_margin"]   = (df["net_income"] / df["revenue"]).clip(-2, 2)
        df["gross_margin"] = (df["gross_profit"] / df["revenue"]).clip(-1, 2)

        df["asset_turnover"] = (
            df["revenue"] / df["total_assets"]
        ).replace([np.inf, -np.inf], np.nan).clip(0, 10)

        log.info("✓ Profitability features computed")
        return df

    # ── Tier 3: Temporal Features ─────────────────────────────────────────────
    def _temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        3-year rolling trends and year-over-year changes.

        A company whose ratios are *consistently deteriorating* over 3 years
        is more suspicious than one that had a single bad year.
        """
        g = df.groupby("ticker")

        trend_features = [
            "beneish_m_score", "cash_conversion_ratio", "roa",
            "gross_margin", "net_margin", "debt_to_assets",
            "op_accruals", "dso"
        ]

        for feat in trend_features:
            if feat not in df.columns:
                continue

            # Year-over-year change
            df[f"{feat}_yoy"] = df[feat] - g[feat].shift(1)

            # 3-year rolling mean (trend level)
            df[f"{feat}_3yr_mean"] = (
                g[feat].transform(lambda x: x.rolling(3, min_periods=2).mean())
            )

            # 3-year rolling slope (is it getting worse?)
            df[f"{feat}_3yr_trend"] = (
                g[feat].transform(
                    lambda x: x.rolling(3, min_periods=3).apply(
                        lambda v: np.polyfit(range(len(v)), v, 1)[0]
                        if len(v) == 3 else np.nan,
                        raw=True
                    )
                )
            )

        log.info("✓ Temporal features computed")
        return df

    # ── Tier 3: Peer Normalisation ────────────────────────────────────────────
    def _peer_normalisation(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Industry peer normalisation.

        A 5% net margin is terrible for software but excellent for grocery.
        We assign each company a rough sector proxy based on SIC-like revenue
        quartiles, then compute z-scores within each sector-year peer group.

        In a production system you'd use actual GICS codes. Here we proxy
        with asset-turnover quartiles (capital-light vs capital-heavy).
        """
        # Proxy sector: asset turnover quartile within year
        # Q1 = capital-heavy (manufacturing, utilities)
        # Q4 = capital-light (software, financials)
        df["_sector_proxy"] = df.groupby("fiscal_year")["asset_turnover"].transform(
            lambda x: pd.qcut(x.rank(method="first"), 4,
                   labels=["Q1","Q2","Q3","Q4"],
                   duplicates="drop") if len(x) >= 4 else pd.Series(["Q1"]*len(x), index=x.index)
        )
        peer_normalise_cols = [
            "roa", "gross_margin", "net_margin",
            "debt_to_assets", "cash_conversion_ratio",
            "beneish_m_score", "altman_z_score", "op_accruals"
        ]

        for col in peer_normalise_cols:
            if col not in df.columns:
                continue
            # Z-score within sector-year peer group
            df[f"{col}_peer_z"] = df.groupby(
                ["fiscal_year", "_sector_proxy"]
            )[col].transform(
                lambda x: (x - x.mean()) / (x.std() + 1e-8)
            ).clip(-5, 5)

        log.info("✓ Peer normalisation computed")
        return df
