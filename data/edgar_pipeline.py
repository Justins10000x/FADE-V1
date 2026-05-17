"""
sentinel/data/edgar_pipeline.py
--------------------------------
SEC EDGAR Data Pipeline

Pulls structured financial data for any public company directly from the
SEC's free EDGAR API. No API key required. No paid data vendor.

The SEC's XBRL API returns every reported financial fact a company has ever
filed — income statement, balance sheet, cash flow — all in one JSON blob.
We parse that into a clean, analysis-ready DataFrame.

Usage:
    from data.edgar_pipeline import EdgarPipeline

    pipeline = EdgarPipeline()
    df = pipeline.get_company_financials("AAPL")
    df = pipeline.get_sp500_financials()          # bulk pull, takes ~10 mins
"""

import time
import json
import logging
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import Optional

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
EDGAR_BASE        = "https://data.sec.gov"
COMPANY_FACTS_URL = EDGAR_BASE + "/api/xbrl/companyfacts/CIK{cik}.json"
COMPANY_TICKERS   = EDGAR_BASE + "/files/company_tickers.json"

# SEC rate limit: max 10 requests/second. We stay well under.
REQUEST_DELAY = 0.15  # seconds between requests

# The accounting line items we care about, mapped from XBRL tag → friendly name.
# We pull both US-GAAP and IFRS tags to handle foreign private issuers.
XBRL_CONCEPTS = {
    # Income Statement
    "Revenues":                                   "revenue",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "SalesRevenueNet":                            "revenue",
    "NetIncomeLoss":                              "net_income",
    "GrossProfit":                                "gross_profit",
    "OperatingIncomeLoss":                        "operating_income",
    "ResearchAndDevelopmentExpense":              "rd_expense",
    "SellingGeneralAndAdministrativeExpense":     "sga_expense",
    "DepreciationDepletionAndAmortization":       "depreciation",

    # Balance Sheet
    "Assets":                                     "total_assets",
    "AssetsCurrent":                              "current_assets",
    "Liabilities":                                "total_liabilities",
    "LiabilitiesCurrent":                         "current_liabilities",
    "StockholdersEquity":                         "stockholders_equity",
    "RetainedEarningsAccumulatedDeficit":         "retained_earnings",
    "AccountsReceivableNetCurrent":               "accounts_receivable",
    "InventoryNet":                               "inventory",
    "CashAndCashEquivalentsAtCarryingValue":      "cash",
    "LongTermDebt":                               "long_term_debt",
    "PropertyPlantAndEquipmentNet":               "ppe_net",

    # Cash Flow Statement
    "NetCashProvidedByUsedInOperatingActivities": "cfo",
    "NetCashProvidedByUsedInInvestingActivities": "cfi",
    "NetCashProvidedByUsedInFinancingActivities": "cff",
    "CapitalExpenditureDiscontinuedOperations":   "capex",
    "PaymentsToAcquirePropertyPlantAndEquipment": "capex",
}

# Known fraud cases for validation — (ticker, fraud_year)
# We flag filings from [fraud_year - 3 : fraud_year] as the "danger window"
KNOWN_FRAUDS = {
    "ENE":  2001,   # Enron
    "WCOEQ": 2002,  # WorldCom
    "TYCO": 2002,   # Tyco International
    "HLTH": 2004,   # HealthSouth
    "LK":   2020,   # Luckin Coffee
}


# ── Main Pipeline Class ───────────────────────────────────────────────────────
class EdgarPipeline:
    """
    Fetches, parses, and caches SEC EDGAR financial data.

    All raw JSON responses are cached to data/raw/ so repeated runs
    don't re-hit the API. Processed DataFrames are stored in data/processed/.
    """

    def __init__(self, data_dir: str = "data"):
        self.raw_dir       = Path(data_dir) / "raw"
        self.processed_dir = Path(data_dir) / "processed"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        # SEC requires a descriptive User-Agent: "Name Email"
        self.headers = {
            "User-Agent": "Sentinel-Research sentinel@research.com",
            "Accept-Encoding": "gzip, deflate",
        }

        self._ticker_to_cik: Optional[dict] = None

    # ── Ticker → CIK Lookup ───────────────────────────────────────────────────
    def _load_ticker_map(self) -> dict:
        """
        Downloads the master ticker → CIK mapping from SEC.
        CIK is the SEC's internal company ID (zero-padded to 10 digits).
        Cached locally after first download.
        """
        cache_path = self.raw_dir / "ticker_cik_map.json"

        if cache_path.exists():
            with open(cache_path) as f:
                return json.load(f)

        log.info("Downloading SEC ticker → CIK map...")
        resp = requests.get("https://www.sec.gov/files/company_tickers.json", headers=self.headers)

        resp.raise_for_status()
        raw = resp.json()

        # SEC returns {0: {cik_str, ticker, title}, 1: ...}
        # Invert to {ticker: cik_str}
        mapping = {
            v["ticker"].upper(): str(v["cik_str"]).zfill(10)
            for v in raw.values()
        }

        with open(cache_path, "w") as f:
            json.dump(mapping, f)

        log.info(f"Loaded {len(mapping):,} tickers")
        return mapping

    def ticker_to_cik(self, ticker: str) -> Optional[str]:
        if self._ticker_to_cik is None:
            self._ticker_to_cik = self._load_ticker_map()
        return self._ticker_to_cik.get(ticker.upper())

    # ── Raw EDGAR Fetch ───────────────────────────────────────────────────────
    def _fetch_company_facts(self, cik: str) -> Optional[dict]:
        """
        Fetches the full XBRL company facts JSON from EDGAR.
        Returns None on failure. Caches to disk.
        """
        cache_path = self.raw_dir / f"facts_{cik}.json"

        if cache_path.exists():
            with open(cache_path) as f:
                return json.load(f)

        url = COMPANY_FACTS_URL.format(cik=cik)
        try:
            time.sleep(REQUEST_DELAY)
            resp = requests.get(url, headers=self.headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            with open(cache_path, "w") as f:
                json.dump(data, f)

            return data

        except requests.HTTPError as e:
            log.warning(f"HTTP error for CIK {cik}: {e}")
            return None
        except Exception as e:
            log.warning(f"Failed to fetch CIK {cik}: {e}")
            return None

    # ── XBRL Parser ───────────────────────────────────────────────────────────
    def _parse_concept(self, facts: dict, concept: str) -> pd.Series:
        """
        Extracts annual (10-K) values for a single XBRL concept.
        Returns a Series indexed by fiscal year end date.

        EDGAR stores data under us-gaap or ifrs-full namespaces.
        We check both and prefer us-gaap.
        """
        for namespace in ["us-gaap", "ifrs-full"]:
            try:
                units = facts["facts"][namespace][concept]["units"]
                # Values are in USD or shares; we want USD
                entries = units.get("USD", units.get("shares", []))

                # Filter to annual 10-K filings only (form == "10-K")
                annual = [
                    e for e in entries
                    if e.get("form") in ("10-K", "10-K/A")
                    and e.get("fp") == "FY"         # full year
                    and e.get("val") is not None
                ]

                if not annual:
                    continue

                # One value per fiscal year — take the most recent filing
                # if there are amendments
                df = pd.DataFrame(annual)
                df["end"] = pd.to_datetime(df["end"])
                df = df.sort_values("filed", ascending=False)
                df = df.drop_duplicates(subset="end", keep="first")
                df = df.set_index("end")["val"].sort_index()

                return df

            except KeyError:
                continue

        return pd.Series(dtype=float)

    def _parse_company_facts(self, facts: dict, ticker: str) -> pd.DataFrame:
        """
        Parses raw EDGAR facts JSON into a tidy annual DataFrame.

        Each row = one fiscal year.
        Each column = one financial metric.
        """
        rows = {}

        for xbrl_tag, friendly_name in XBRL_CONCEPTS.items():
            series = self._parse_concept(facts, xbrl_tag)
            if series.empty:
                continue

            for date, value in series.items():
                year = date.year
                if year not in rows:
                    rows[year] = {"ticker": ticker, "fiscal_year": year}

                # If we already have a value for this field from a different
                # XBRL tag (e.g. two revenue tags), keep the first non-null
                if friendly_name not in rows[year]:
                    rows[year][friendly_name] = value

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame.from_dict(rows, orient="index")
        df = df.sort_values("fiscal_year").reset_index(drop=True)

        # Keep only years with reasonable data coverage (>= 5 fields populated)
        key_fields = ["revenue", "net_income", "total_assets", "cfo"]
        df = df.dropna(subset=key_fields, how="any")

        return df

    # ── Public API ────────────────────────────────────────────────────────────
    def get_company_financials(self, ticker: str) -> pd.DataFrame:
        """
        Returns a clean annual financials DataFrame for a single ticker.

        Example:
            df = pipeline.get_company_financials("AAPL")
            # Returns DataFrame with columns: ticker, fiscal_year, revenue,
            # net_income, total_assets, cfo, ... etc.
        """
        cik = self.ticker_to_cik(ticker)
        if cik is None:
            log.error(f"Ticker '{ticker}' not found in SEC database")
            return pd.DataFrame()

        facts = self._fetch_company_facts(cik)
        if facts is None:
            return pd.DataFrame()

        df = self._parse_company_facts(facts, ticker.upper())
        log.info(f"{ticker.upper()}: {len(df)} annual filings parsed")
        return df

    def get_multiple_companies(
        self,
        tickers: list[str],
        save: bool = True
    ) -> pd.DataFrame:
        """
        Bulk pulls financials for a list of tickers.
        Saves combined DataFrame to data/processed/financials.parquet

        Args:
            tickers: List of ticker symbols
            save:    Whether to cache the combined result to disk

        Returns:
            Combined DataFrame, all companies stacked vertically
        """
        all_dfs = []
        failed  = []

        for ticker in tqdm(tickers, desc="Pulling EDGAR data"):
            df = self.get_company_financials(ticker)
            if df.empty:
                failed.append(ticker)
            else:
                all_dfs.append(df)

        if not all_dfs:
            log.error("No data retrieved for any ticker")
            return pd.DataFrame()

        combined = pd.concat(all_dfs, ignore_index=True)

        if failed:
            log.warning(f"Failed tickers ({len(failed)}): {failed[:20]}...")

        log.info(
            f"Retrieved {len(combined):,} company-years "
            f"across {combined['ticker'].nunique()} companies"
        )

        if save:
            out_path = self.processed_dir / "financials.parquet"
            combined.to_parquet(out_path, index=False)
            log.info(f"Saved to {out_path}")

        return combined

    def get_sp500_financials(self) -> pd.DataFrame:
        """
        Pulls financials for the current S&P 500 constituents.
        Ticker list sourced from Wikipedia. Takes ~10-15 minutes.
        Cached to disk — subsequent runs load from parquet instantly.
        """
        cache_path = self.processed_dir / "financials.parquet"
        if cache_path.exists():
            log.info("Loading cached financials from disk...")
            return pd.read_parquet(cache_path)

        tickers = self._get_sp500_tickers()
        return self.get_multiple_companies(tickers, save=True)

    def _get_sp500_tickers(self) -> list[str]:
    	return [
            "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA",
            "JPM", "JNJ", "V", "PG", "UNH", "HD", "MA", "DIS",
            "BAC", "XOM", "CSCO", "PFE", "KO", "PEP", "NFLX", "ADBE",
            "WMT", "CRM", "TMO", "ABT", "COST", "AVGO", "NKE",
     	]

    # ── Fraud Validation Dataset ───────────────────────────────────────────────
    def build_fraud_validation_set(self) -> pd.DataFrame:
        """
        Pulls financials for known fraud cases.
        Adds a 'fraud_label' column: 1 in the 3 years before fraud became public.

        Used to validate that the anomaly model fires before the fraud is known.
        """
        log.info("Building fraud validation dataset...")
        dfs = []

        for ticker, fraud_year in KNOWN_FRAUDS.items():
            df = self.get_company_financials(ticker)
            if df.empty:
                continue

            # Label the danger window: [fraud_year-3, fraud_year-1]
            df["fraud_label"] = df["fiscal_year"].apply(
                lambda y: 1 if (fraud_year - 3) <= y <= (fraud_year - 1) else 0
            )
            df["fraud_case"] = ticker
            df["fraud_year"] = fraud_year
            dfs.append(df)

        if not dfs:
            log.warning("No fraud cases retrieved")
            return pd.DataFrame()

        fraud_df = pd.concat(dfs, ignore_index=True)
        log.info(
            f"Fraud validation set: {len(fraud_df)} company-years, "
            f"{fraud_df['fraud_label'].sum()} labelled danger-window rows"
        )
        return fraud_df


# ── Quick Test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pipeline = EdgarPipeline()

    # Test single company
    print("\n── Apple Inc ──")
    aapl = pipeline.get_company_financials("AAPL")
    print(aapl[["fiscal_year", "revenue", "net_income", "total_assets", "cfo"]].tail(5))

    # Test fraud validation
    print("\n── Fraud Cases ──")
    fraud_df = pipeline.build_fraud_validation_set()
    if not fraud_df.empty:
        print(fraud_df[["ticker", "fiscal_year", "revenue", "net_income", "fraud_label"]].head(10))
