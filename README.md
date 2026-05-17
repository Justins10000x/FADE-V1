# 🛡️ Sentinel
### ML-Powered Financial Statement Anomaly Detection Engine

Sentinel ingests SEC EDGAR financial filings, engineers institutional-grade accounting features, and runs an ensemble of unsupervised ML models to flag companies whose financial statements deviate anomalously from healthy peers — before fraud becomes public.

Built as a portfolio project demonstrating end-to-end ML system design across data engineering, feature engineering, model architecture, and interactive deployment.

---

## What it does

1. **Pulls data** from the SEC EDGAR XBRL API — free, no API key, full S&P 500 history
2. **Engineers 40+ features** across three tiers:
   - *Tier 1:* Beneish M-Score (8 components) + Altman Z-Score — classic academic fraud models
   - *Tier 2:* Earnings quality, accruals (Sloan 1996), revenue/receivables divergence, leverage ratios
   - *Tier 3:* 3-year rolling trends, peer-normalised z-scores within industry groups
3. **Runs an ensemble** of two complementary anomaly models:
   - **Isolation Forest** — tree-based, fast; anomalies are isolated in fewer splits
   - **Autoencoder** — reconstruction error; normal companies compress/reconstruct cleanly, anomalous ones don't
4. **Explains every score** with SHAP values — *why* was this company flagged, not just *that* it was
5. **Deploys as a Streamlit dashboard** with company lookup, risk leaderboard, and historical fraud gallery

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        SENTINEL                             │
│                                                             │
│  ┌─────────────┐    ┌──────────────┐    ┌───────────────┐  │
│  │ SEC EDGAR   │───▶│  Feature     │───▶│  Ensemble     │  │
│  │ XBRL API    │    │  Engineer    │    │  Anomaly      │  │
│  │             │    │              │    │  Model        │  │
│  │ 10-K filings│    │ • Beneish    │    │               │  │
│  │ Balance sh. │    │ • Altman     │    │ IsoForest 40% │  │
│  │ Income st.  │    │ • Accruals   │    │ Autoencoder   │  │
│  │ Cash flow   │    │ • Temporal   │    │           60% │  │
│  └─────────────┘    │ • Peer-norm  │    │               │  │
│                     └──────────────┘    │  → Score 0-100│  │
│                                         │  → RED/AMBER/ │  │
│                                         │    GREEN tier │  │
│                                         └───────┬───────┘  │
│                                                 │           │
│                                         ┌───────▼───────┐  │
│                                         │  SHAP         │  │
│                                         │  Explainer    │  │
│                                         │               │  │
│                                         │ "Why flagged?"│  │
│                                         └───────┬───────┘  │
│                                                 │           │
│                                         ┌───────▼───────┐  │
│                                         │  Streamlit    │  │
│                                         │  Dashboard    │  │
│                                         └───────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## Quickstart

```bash
# 1. Clone & install
git clone https://github.com/yourusername/sentinel.git
cd sentinel
pip install -r requirements.txt

# 2. Train on a quick sample (5-10 mins)
python train.py --sample 100

# OR train on full S&P 500 (~15 mins, cached after first run)
python train.py

# 3. Launch the dashboard
streamlit run dashboard/app.py
```

---

## Feature Engineering Details

### Tier 1 — Classic Academic Models

| Feature | Description | Source |
|---------|-------------|--------|
| Beneish M-Score | 8-variable earnings manipulation index | Beneish (1999) |
| DSRI | Days Sales Receivables Index | Beneish (1999) |
| GMI | Gross Margin Index | Beneish (1999) |
| TATA | Total Accruals to Total Assets | Beneish (1999) |
| Altman Z-Score | Bankruptcy prediction model | Altman (1968) |

### Tier 2 — Custom Signals

| Feature | Description | Why it matters |
|---------|-------------|----------------|
| Cash Conversion Ratio | CFO / Net Income | You can inflate earnings but not cash |
| Earnings-Cash Gap | (NI - CFO) / Assets | Core accruals manipulation signal |
| BS Accruals | Balance-sheet accruals | Sloan (1996) accruals anomaly |
| Rev/Rec Divergence | Receivables growth − Revenue growth | Fake revenue booking signal |
| DSO Change | Days Sales Outstanding YoY | Collection deterioration |

### Tier 3 — Temporal & Peer Features

| Feature | Description |
|---------|-------------|
| 3-year rolling trend | Is the ratio consistently deteriorating? |
| YoY change | Rate of change per metric |
| Peer Z-Score | Deviation from industry median within year |

---

## Model Architecture

### Isolation Forest
- 300 trees, `contamination=0.05`
- Score = negated `score_samples()` output (higher = more anomalous)
- Intuition: anomalies are isolated in fewer random splits

### Autoencoder
```
Input (N features)
  → Linear(64) → BatchNorm → ReLU → Dropout(0.1)
  → Linear(32) → BatchNorm → ReLU → Dropout(0.1)
  → Linear(16) → ReLU
  → Linear(8)                          ← bottleneck
  → Linear(16) → ReLU
  → Linear(32) → BatchNorm → ReLU
  → Linear(64) → BatchNorm → ReLU
  → Linear(N)                          ← reconstruction
```
- Score = mean squared reconstruction error per sample
- Training: Adam, ReduceLROnPlateau, gradient clipping, best-weights restore
- RobustScaler preprocessing (median/IQR — resistant to outlier distortion)

### Ensemble
```
sentinel_score = 0.40 × iso_score + 0.60 × ae_score
```
Both scores normalised to 0–100 using training calibration. Weighted toward autoencoder (captures non-linear patterns better on financial data).

---

## Fraud Validation

Sentinel is validated against known accounting fraud cases by checking whether anomaly scores elevated *before* fraud became public:

| Company | Fraud Public | Approach |
|---------|-------------|----------|
| Enron | 2001 | SPV off-balance-sheet debt concealment |
| WorldCom | 2002 | $3.8B capitalised operating expenses |
| Tyco | 2002 | Executive looting via unauthorised bonuses |
| HealthSouth | 2003 | $2.7B earnings inflation |
| Luckin Coffee | 2020 | $310M fabricated sales |

The model is trained on companies *excluding* fraud cases, then scored on the fraud validation set to check detection rates without data leakage.

---

## Dashboard

Three screens:

**Company Lookup** — Type any ticker, get:
- Sentinel score (0-100) with risk tier
- Historical score trend
- SHAP waterfall chart explaining top risk drivers
- Plain English risk summary

**Risk Leaderboard** — Most anomalous companies in the dataset, filterable by tier

**Fraud Gallery** — Pre-loaded historical fraud cases showing score history with fraud-disclosure markers

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Data | SEC EDGAR XBRL REST API |
| Processing | pandas, numpy |
| ML | scikit-learn (Isolation Forest), PyTorch (Autoencoder) |
| Explainability | SHAP (TreeExplainer) |
| Scaling | RobustScaler |
| Visualisation | Plotly |
| Dashboard | Streamlit |
| Persistence | pickle, PyTorch state_dict, parquet |

---

## Project Structure

```
sentinel/
├── data/
│   ├── edgar_pipeline.py    # SEC EDGAR API + parsing
│   ├── raw/                 # Cached JSON responses
│   └── processed/           # Parquet DataFrames
├── features/
│   └── engineer.py          # 3-tier feature engineering
├── models/
│   ├── anomaly.py           # IsoForest + Autoencoder + ensemble
│   ├── explainer.py         # SHAP explanations + charts
│   └── weights/             # Saved model files
├── dashboard/
│   └── app.py               # Streamlit UI
├── train.py                 # End-to-end training script
├── requirements.txt
└── README.md
```

---

## What this demonstrates

- **Data engineering:** REST API integration, JSON parsing, schema normalisation, disk caching
- **Financial domain knowledge:** Beneish M-Score, Altman Z-Score, accruals theory, earnings quality metrics
- **Unsupervised ML:** Isolation Forest, reconstruction autoencoders, ensemble design
- **Deep learning:** PyTorch, BatchNorm, Dropout, learning rate scheduling, gradient clipping
- **ML explainability:** SHAP TreeExplainer, feature attribution, human-readable summaries
- **Statistical rigour:** RobustScaler preprocessing, peer-group normalisation, calibrated score outputs
- **System design:** Modular architecture, caching strategy, separation of concerns
- **Deployment:** Interactive Streamlit dashboard with three distinct use cases

---

*Built by [Your Name] · Stats & Finance · [University]*
