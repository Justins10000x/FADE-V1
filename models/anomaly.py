"""
sentinel/models/anomaly.py
---------------------------
Anomaly Detection Engine

Two complementary unsupervised models:

  1. Isolation Forest  — tree-based, fast, interpretable intuition
  2. Autoencoder       — neural network, captures non-linear patterns
                         anomaly score = reconstruction error

Ensemble: weighted average of both scores → final Sentinel Risk Score (0-100)

When both models agree a company is anomalous, confidence is high.
This is how production fraud detection systems work.

Usage:
    from models.anomaly import SentinelModel

    model = SentinelModel()
    model.fit(X_train)
    scores = model.score(X_test)      # returns DataFrame with all scores
    model.save("models/weights/")
    model.load("models/weights/")
"""

import logging
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

log = logging.getLogger(__name__)


# ── Autoencoder Architecture ──────────────────────────────────────────────────
class FinancialAutoencoder(nn.Module):
    """
    Reconstruction autoencoder for financial feature vectors.

    Architecture:
        Encoder: input → 64 → 32 → 16 → bottleneck(8)
        Decoder: bottleneck → 16 → 32 → 64 → output

    Normal companies compress and reconstruct cleanly.
    Anomalous companies have high reconstruction error.

    Bottleneck of 8 forces the network to learn the core structure
    of healthy financial statements — anything that doesn't fit
    that structure gets penalised.
    """

    def __init__(self, input_dim: int, bottleneck: int = 8):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, bottleneck),
        )

        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 16),
            nn.ReLU(),

            nn.Linear(16, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Mean squared error per sample — this IS the anomaly score."""
        with torch.no_grad():
            recon = self.forward(x)
            return ((x - recon) ** 2).mean(dim=1)


# ── Main Model Class ──────────────────────────────────────────────────────────
class SentinelModel:
    """
    Ensemble anomaly detection model.

    Combines Isolation Forest and Autoencoder scores into a single
    Sentinel Risk Score scaled 0–100 (higher = more anomalous).
    """

    def __init__(
        self,
        iso_weight:    float = 0.40,
        ae_weight:     float = 0.60,
        contamination: float = 0.05,   # ~5% of filings expected anomalous
        bottleneck:    int   = 8,
        ae_epochs:     int   = 80,
        ae_lr:         float = 1e-3,
        ae_batch:      int   = 64,
        random_state:  int   = 42,
    ):
        """
        Args:
            iso_weight:    Weight for Isolation Forest score in ensemble
            ae_weight:     Weight for Autoencoder score in ensemble
            contamination: Expected fraction of anomalies (for IF threshold)
            bottleneck:    Autoencoder latent dimension
            ae_epochs:     Training epochs for autoencoder
            ae_lr:         Autoencoder learning rate
            ae_batch:      Autoencoder batch size
            random_state:  Reproducibility seed
        """
        assert abs(iso_weight + ae_weight - 1.0) < 1e-6, \
            "Weights must sum to 1.0"

        self.iso_weight    = iso_weight
        self.ae_weight     = ae_weight
        self.contamination = contamination
        self.bottleneck    = bottleneck
        self.ae_epochs     = ae_epochs
        self.ae_lr         = ae_lr
        self.ae_batch      = ae_batch
        self.random_state  = random_state

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log.info(f"Using device: {self.device}")

        # Components — initialised in fit()
        self.scaler:     Optional[RobustScaler]          = None
        self.iso_forest: Optional[IsolationForest]       = None
        self.autoencoder: Optional[FinancialAutoencoder] = None

        # Calibration stats for score normalisation
        self._iso_min:  float = 0.0
        self._iso_max:  float = 1.0
        self._ae_min:   float = 0.0
        self._ae_max:   float = 1.0

        self.is_fitted: bool = False
        self.input_dim: Optional[int] = None

    # ── Fit ───────────────────────────────────────────────────────────────────
    def fit(self, X: pd.DataFrame) -> "SentinelModel":
        """
        Trains both models on the feature matrix.

        Args:
            X: Feature DataFrame from FeatureEngineer.build_features()
               Shape: (n_samples, n_features)
        """
        log.info(f"Fitting SentinelModel on {X.shape[0]:,} samples × "
                 f"{X.shape[1]} features...")

        X_arr = X.values.astype(np.float32)
        self.input_dim = X_arr.shape[1]

        # ── Scale ─────────────────────────────────────────────────────────────
        # RobustScaler uses median/IQR — resistant to outliers, crucial here
        # since fraudulent companies ARE the outliers we want to detect
        self.scaler = RobustScaler()
        X_scaled = self.scaler.fit_transform(X_arr)

        # ── Isolation Forest ──────────────────────────────────────────────────
        log.info("Training Isolation Forest...")
        self.iso_forest = IsolationForest(
            n_estimators=300,
            contamination=self.contamination,
            max_samples="auto",
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.iso_forest.fit(X_scaled)

        # Raw IF scores are negative (more negative = more anomalous)
        # We negate them so higher = more anomalous
        iso_raw = -self.iso_forest.score_samples(X_scaled)
        self._iso_min = float(iso_raw.min())
        self._iso_max = float(iso_raw.max())
        log.info(f"  Isolation Forest: score range [{self._iso_min:.3f}, "
                 f"{self._iso_max:.3f}]")

        # ── Autoencoder ───────────────────────────────────────────────────────
        log.info("Training Autoencoder...")
        self.autoencoder = FinancialAutoencoder(
            input_dim=self.input_dim,
            bottleneck=self.bottleneck,
        ).to(self.device)

        self._train_autoencoder(X_scaled)

        # Calibrate AE score range on training data
        ae_raw = self._ae_scores(X_scaled)
        self._ae_min = float(ae_raw.min())
        self._ae_max = float(ae_raw.max())
        log.info(f"  Autoencoder: recon error range [{self._ae_min:.4f}, "
                 f"{self._ae_max:.4f}]")

        self.is_fitted = True
        log.info("✓ SentinelModel fitted")
        return self

    def _train_autoencoder(self, X_scaled: np.ndarray):
        """Adam training loop for the autoencoder."""
        tensor = torch.tensor(X_scaled, dtype=torch.float32)
        loader = DataLoader(
            TensorDataset(tensor),
            batch_size=self.ae_batch,
            shuffle=True,
        )

        optimizer = optim.Adam(self.autoencoder.parameters(), lr=self.ae_lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=10, factor=0.5, verbose=False
        )
        criterion = nn.MSELoss()

        self.autoencoder.train()
        best_loss  = float("inf")
        best_state = None

        for epoch in range(self.ae_epochs):
            epoch_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                recon = self.autoencoder(batch)
                loss  = criterion(recon, batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.autoencoder.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item() * len(batch)

            epoch_loss /= len(tensor)
            scheduler.step(epoch_loss)

            if epoch_loss < best_loss:
                best_loss  = epoch_loss
                best_state = {k: v.clone() for k, v in
                              self.autoencoder.state_dict().items()}

            if (epoch + 1) % 20 == 0:
                log.info(f"  Epoch {epoch+1:3d}/{self.ae_epochs} | "
                         f"Loss: {epoch_loss:.5f}")

        # Restore best weights
        if best_state:
            self.autoencoder.load_state_dict(best_state)
        self.autoencoder.eval()

    # ── Score ─────────────────────────────────────────────────────────────────
    def score(
        self,
        X: pd.DataFrame,
        meta: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Scores companies on anomaly risk.

        Returns a DataFrame with:
          - iso_score_raw, ae_score_raw   (model-specific scores)
          - iso_score, ae_score           (normalised 0-100)
          - sentinel_score                (ensemble, 0-100)
          - risk_tier                     (RED / AMBER / GREEN)
          + all meta columns if provided (ticker, fiscal_year, etc.)
        """
        assert self.is_fitted, "Model must be fitted before scoring"

        X_arr    = X.values.astype(np.float32)
        X_scaled = self.scaler.transform(X_arr)

        # Raw scores
        iso_raw = -self.iso_forest.score_samples(X_scaled)
        ae_raw  = self._ae_scores(X_scaled)

        # Normalise to 0-100 using training calibration
        iso_norm = self._normalise(iso_raw, self._iso_min, self._iso_max)
        ae_norm  = self._normalise(ae_raw,  self._ae_min,  self._ae_max)

        # Ensemble
        sentinel = self.iso_weight * iso_norm + self.ae_weight * ae_norm

        results = pd.DataFrame({
            "iso_score":      iso_norm.round(1),
            "ae_score":       ae_norm.round(1),
            "sentinel_score": sentinel.round(1),
            "risk_tier":      pd.cut(
                sentinel,
                bins=[-0.1, 33, 66, 100.1],
                labels=["GREEN", "AMBER", "RED"]
            ),
        })

        if meta is not None:
            results = pd.concat(
                [meta.reset_index(drop=True), results], axis=1
            )

        return results

    def score_single(
        self,
        X_row: pd.DataFrame,
        ticker: str = "",
        year: int = 0,
    ) -> dict:
        """Convenience wrapper to score a single company-year."""
        result = self.score(X_row)
        return {
            "ticker":          ticker,
            "fiscal_year":     year,
            "iso_score":       float(result["iso_score"].iloc[0]),
            "ae_score":        float(result["ae_score"].iloc[0]),
            "sentinel_score":  float(result["sentinel_score"].iloc[0]),
            "risk_tier":       str(result["risk_tier"].iloc[0]),
        }

    def _ae_scores(self, X_scaled: np.ndarray) -> np.ndarray:
        """Reconstruction error for each sample."""
        tensor = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)
        self.autoencoder.eval()
        with torch.no_grad():
            recon = self.autoencoder(tensor)
            errors = ((tensor - recon) ** 2).mean(dim=1).cpu().numpy()
        return errors

    @staticmethod
    def _normalise(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
        """Min-max normalise to 0-100, clipped at training range."""
        normed = (arr - lo) / (hi - lo + 1e-8)
        return np.clip(normed * 100, 0, 100)

    # ── Validation ────────────────────────────────────────────────────────────
    def validate_on_frauds(
        self,
        fraud_scores: pd.DataFrame,
        threshold: float = 60.0,
    ) -> dict:
        """
        Evaluates how well the model flagged known fraud cases.

        Args:
            fraud_scores: Output of score() on the fraud validation set
                          Must contain 'fraud_label' and 'sentinel_score'
            threshold:    Sentinel score above which we call it flagged

        Returns:
            Dict of precision, recall, detection_rate, avg_score_fraud,
            avg_score_clean, and lead_time stats
        """
        assert "fraud_label" in fraud_scores.columns, \
            "fraud_scores must contain 'fraud_label' column"

        fraud  = fraud_scores[fraud_scores["fraud_label"] == 1]
        clean  = fraud_scores[fraud_scores["fraud_label"] == 0]

        flagged_fraud = (fraud["sentinel_score"] >= threshold).sum()
        flagged_clean = (clean["sentinel_score"] >= threshold).sum()

        detection_rate = flagged_fraud / max(len(fraud), 1) * 100
        false_pos_rate = flagged_clean / max(len(clean), 1) * 100

        results = {
            "fraud_cases":       len(fraud),
            "clean_cases":       len(clean),
            "detection_rate":    round(detection_rate, 1),
            "false_positive_rate": round(false_pos_rate, 1),
            "avg_score_fraud":   round(float(fraud["sentinel_score"].mean()), 1),
            "avg_score_clean":   round(float(clean["sentinel_score"].mean()), 1),
            "threshold":         threshold,
        }

        log.info(
            f"Validation — Detection: {detection_rate:.1f}% | "
            f"False Positive Rate: {false_pos_rate:.1f}% | "
            f"Avg fraud score: {results['avg_score_fraud']} vs "
            f"clean: {results['avg_score_clean']}"
        )
        return results

    # ── Persistence ───────────────────────────────────────────────────────────
    def save(self, path: str = "models/weights"):
        """Saves all model components to disk."""
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Scaler + calibration stats
        with open(save_dir / "scaler.pkl", "wb") as f:
            pickle.dump(self.scaler, f)

        # Isolation Forest
        with open(save_dir / "iso_forest.pkl", "wb") as f:
            pickle.dump(self.iso_forest, f)

        # Autoencoder weights
        torch.save(
            self.autoencoder.state_dict(),
            save_dir / "autoencoder.pt"
        )

        # Config and calibration
        config = {
            "input_dim":    self.input_dim,
            "bottleneck":   self.bottleneck,
            "iso_weight":   self.iso_weight,
            "ae_weight":    self.ae_weight,
            "iso_min":      self._iso_min,
            "iso_max":      self._iso_max,
            "ae_min":       self._ae_min,
            "ae_max":       self._ae_max,
            "contamination": self.contamination,
        }
        with open(save_dir / "config.pkl", "wb") as f:
            pickle.dump(config, f)

        log.info(f"✓ Model saved to {save_dir}/")

    def load(self, path: str = "models/weights"):
        """Loads all model components from disk."""
        load_dir = Path(path)

        with open(load_dir / "scaler.pkl", "rb") as f:
            self.scaler = pickle.load(f)

        with open(load_dir / "iso_forest.pkl", "rb") as f:
            self.iso_forest = pickle.load(f)

        with open(load_dir / "config.pkl", "rb") as f:
            config = pickle.load(f)

        self.input_dim   = config["input_dim"]
        self.bottleneck  = config["bottleneck"]
        self.iso_weight  = config["iso_weight"]
        self.ae_weight   = config["ae_weight"]
        self._iso_min    = config["iso_min"]
        self._iso_max    = config["iso_max"]
        self._ae_min     = config["ae_min"]
        self._ae_max     = config["ae_max"]

        self.autoencoder = FinancialAutoencoder(
            input_dim=self.input_dim,
            bottleneck=self.bottleneck,
        ).to(self.device)
        self.autoencoder.load_state_dict(
            torch.load(load_dir / "autoencoder.pt", map_location=self.device)
        )
        self.autoencoder.eval()

        self.is_fitted = True
        log.info(f"✓ Model loaded from {load_dir}/")
        return self
