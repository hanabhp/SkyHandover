"""
skyhandover/pipeline.py

High-level end-to-end pipeline used by tests, scripts, and the CLI.

Convenience entry points:
    build_dataset(...)   -> (X, y, lead_time)
    train_model(...)     -> SkyGBM + LLMReranker pair
    evaluate(...)        -> dict of F1/precision/recall/FPR/lead-time-MAE
    predict(...)         -> (probabilities, hard decisions)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from feature_extractor import extract_features
from feature_extractor.synthetic import synth_dataset
from gbm_predictor import SkyGBM, DEFAULT_THRESHOLD
from llm_reranker import LLMReranker


@dataclass
class TrainedModel:
    """A trained SkyHandover predictor: GBM + reranker."""
    gbm: SkyGBM
    reranker: LLMReranker

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p_gbm = self.gbm.predict_proba(X)
        return self.reranker.rerank(p_gbm, X)

    def predict(self, X: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int32)

    def predict_lead_time(self, X: np.ndarray) -> np.ndarray:
        return self.gbm.predict_lead_time(X)


# ----------------------------------------------------------------------

def build_dataset(
    n_normal: int = 1000,
    n_preho: int = 400,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a synthetic train+test dataset matching the paper statistics.

    Returns:
        X:       (N, 31) feature matrix
        y:       (N,) labels  0=normal 1=pre-HO
        lead:    (N,) seconds until handover (NaN for normals)
    """
    windows, y = synth_dataset(
        n_normal=n_normal, n_preho=n_preho, seed=seed,
    )
    X = np.vstack([extract_features(w) for w in windows])
    # Lead time: for normals, use a sentinel high value; for pre-HO,
    # we know the seconds_until_ho from synthesis. The synthetic
    # generator doesn't directly expose it, so we approximate via the
    # DL/UL ratio inversion (the same monotonic curve).
    dl_ul = X[:, 0]
    # Invert: ratio falls linearly 0.89 -> 0.63 across 0..15s before HO
    # so seconds_until_HO ≈ 15 * (ratio - 0.63) / (0.89 - 0.63)
    lead = np.where(
        y == 1,
        np.clip(15.0 * (dl_ul - 0.63) / (0.89 - 0.63), 0.0, 15.0),
        15.0,
    )
    return X.astype(np.float64), y.astype(np.int32), lead.astype(np.float64)


# ----------------------------------------------------------------------

def train_model(
    X: np.ndarray,
    y: np.ndarray,
    lead_time: Optional[np.ndarray] = None,
    threshold: float = DEFAULT_THRESHOLD,
    random_state: int = 0,
) -> TrainedModel:
    """Fit the GBM and calibrate the reranker on the training data."""
    gbm = SkyGBM(threshold=threshold, random_state=random_state)
    gbm.fit(X, y, lead_time=lead_time)
    reranker = LLMReranker().calibrate(features_positive=X[y == 1])
    return TrainedModel(gbm=gbm, reranker=reranker)


# ----------------------------------------------------------------------

def evaluate(model: TrainedModel, X: np.ndarray, y: np.ndarray,
             lead_true: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Evaluate a trained model. Returns F1/precision/recall/FPR and
    optionally the lead-time MAE for pre-HO windows.
    """
    from sklearn.metrics import f1_score, precision_score, recall_score
    y_hat = model.predict(X)
    f1 = float(f1_score(y, y_hat, zero_division=0))
    prec = float(precision_score(y, y_hat, zero_division=0))
    rec = float(recall_score(y, y_hat, zero_division=0))
    neg = int((y == 0).sum())
    fp = int(((y_hat == 1) & (y == 0)).sum())
    fpr = fp / max(neg, 1)
    out: Dict[str, float] = {
        "f1": f1, "precision": prec, "recall": rec, "fpr": fpr,
        "n": int(X.shape[0]),
    }
    if lead_true is not None:
        lead_pred = model.predict_lead_time(X)
        mask = (y == 1) & np.isfinite(lead_pred) & np.isfinite(lead_true)
        if mask.sum() > 0:
            out["lead_time_mae_s"] = float(
                np.mean(np.abs(lead_pred[mask] - lead_true[mask]))
            )
    return out


# ----------------------------------------------------------------------

def predict(model: TrainedModel, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (probabilities, hard decisions) for X."""
    probs = model.predict_proba(X)
    decisions = (probs >= DEFAULT_THRESHOLD).astype(np.int32)
    return probs, decisions
