"""
sentinel/train.py
------------------
Full Pipeline Training Script

Runs the complete Sentinel pipeline:
  1. Pull S&P 500 financials from SEC EDGAR
  2. Engineer all features (Beneish, Altman, custom, temporal, peer-norm)
  3. Train Isolation Forest + Autoencoder ensemble
  4. Validate on known fraud cases
  5. Save model weights to models/weights/

Run with:
    python train.py                    # full S&P 500
    python train.py --sample 50        # quick test with 50 companies
    python train.py --tickers AAPL MSFT TSLA   # specific tickers
"""

import argparse
import logging
import sys
from pathlib import Path

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("sentinel_training.log"),
    ]
)
log = logging.getLogger(__name__)

from data.edgar_pipeline import EdgarPipeline, KNOWN_FRAUDS
from features.engineer import FeatureEngineer
from models.anomaly import SentinelModel
from models.explainer import SentinelExplainer


def main():
    parser = argparse.ArgumentParser(description="Train the Sentinel anomaly detection model")
    parser.add_argument("--sample",  type=int,   default=None, help="Use N random tickers (for quick testing)")
    parser.add_argument("--tickers", nargs="+",  default=None, help="Specific tickers to use")
    parser.add_argument("--epochs",  type=int,   default=80,   help="Autoencoder training epochs")
    parser.add_argument("--skip-validation", action="store_true", help="Skip fraud validation")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("  SENTINEL — Financial Anomaly Detection Engine")
    log.info("  Training Pipeline")
    log.info("=" * 60)

    # ── Step 1: Data ──────────────────────────────────────────────────────────
    log.info("\n[1/5] Pulling financial data from SEC EDGAR...")
    pipeline = EdgarPipeline()

    if args.tickers:
        log.info(f"Using specified tickers: {args.tickers}")
        financials = pipeline.get_multiple_companies(args.tickers)

    elif args.sample:
        log.info(f"Using random sample of {args.sample} S&P 500 tickers...")
        all_tickers = pipeline._get_sp500_tickers()
        import random; random.seed(42)
        tickers = random.sample(all_tickers, min(args.sample, len(all_tickers)))
        financials = pipeline.get_multiple_companies(tickers)

    else:
        log.info("Pulling full S&P 500 (this takes ~10-15 minutes on first run)...")
        financials = pipeline.get_sp500_financials()

    if financials.empty:
        log.error("No financial data retrieved. Check your internet connection.")
        sys.exit(1)

    log.info(f"Retrieved {len(financials):,} company-years across "
             f"{financials['ticker'].nunique()} companies")

    # ── Step 2: Feature Engineering ───────────────────────────────────────────
    log.info("\n[2/5] Engineering features...")
    engineer = FeatureEngineer()
    features, meta = engineer.build_features(financials)

    log.info(f"Feature matrix: {features.shape[0]:,} rows × {features.shape[1]} features")
    log.info(f"Features: {engineer.feature_names[:10]}... (and {len(engineer.feature_names)-10} more)")

    # ── Step 3: Train Model ───────────────────────────────────────────────────
    log.info("\n[3/5] Training anomaly detection models...")
    model = SentinelModel(ae_epochs=args.epochs)
    model.fit(features)

    # ── Step 4: Score & Sample Output ─────────────────────────────────────────
    log.info("\n[4/5] Scoring training data...")
    scores = model.score(features, meta)

    log.info("\nScore distribution:")
    for tier in ["RED", "AMBER", "GREEN"]:
        count = (scores["risk_tier"] == tier).sum()
        pct   = count / len(scores) * 100
        log.info(f"  {tier:6s}: {count:5d} ({pct:.1f}%)")

    log.info(f"\nTop 10 most anomalous company-years:")
    top10 = scores.nlargest(10, "sentinel_score")[
        ["ticker", "fiscal_year", "sentinel_score", "iso_score", "ae_score", "risk_tier"]
    ] if "ticker" in scores.columns else scores.nlargest(10, "sentinel_score")
    log.info(f"\n{top10.to_string(index=False)}")

    # ── Step 5: Validate on Fraud Cases ───────────────────────────────────────
    if not args.skip_validation:
        log.info("\n[5/5] Validating on known fraud cases...")
        fraud_df = pipeline.build_fraud_validation_set()

        if not fraud_df.empty:
            fraud_features, fraud_meta = engineer.build_features(fraud_df)
            if not fraud_features.empty:
                fraud_scores = model.score(fraud_features, fraud_meta)
                validation   = model.validate_on_frauds(fraud_scores)

                log.info("\nFraud Validation Results:")
                log.info(f"  Detection Rate:      {validation['detection_rate']}%")
                log.info(f"  False Positive Rate: {validation['false_positive_rate']}%")
                log.info(f"  Avg Fraud Score:     {validation['avg_score_fraud']}/100")
                log.info(f"  Avg Clean Score:     {validation['avg_score_clean']}/100")

                # Per-case breakdown
                if "fraud_case" in fraud_scores.columns:
                    log.info("\nPer-case scores (danger window years):")
                    danger = fraud_scores[fraud_scores.get("fraud_label", 0) == 1]
                    if not danger.empty:
                        case_summary = danger.groupby("fraud_case")["sentinel_score"].agg(
                            ["mean", "max", "count"]
                        ).round(1)
                        log.info(f"\n{case_summary.to_string()}")
        else:
            log.warning("Fraud validation data not available (delisted tickers)")

    # ── Save ──────────────────────────────────────────────────────────────────
    log.info("\nSaving model...")
    model.save("models/weights")

    log.info("\n" + "=" * 60)
    log.info("  Training complete.")
    log.info("  Run the dashboard: streamlit run dashboard/app.py")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
