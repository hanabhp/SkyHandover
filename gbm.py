"""
gbm_predictor/gbm.py

Wraps scikit-learn's GradientBoostingClassifier (classification) and
GradientBoostingRegressor (lead-time regression) into a single
SkyGBM object matching the configuration in the SkyHandover paper:

    n_estimators = 200
    max_depth = 5
    learning_rate = 0.05
    subsample = 0.85

The classification head emits handover-imminent probability;
the regression head emits predicted seconds until handover.
The default decision threshold is 0.45, as in the paper.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.metrics import f1_score, precision_score, recall_score


DEFAULT_N_TREES = 200
DEFAULT_MAX_DEPTH = 5
DEFAULT_THRESHOLD = 0.45
DEFAULT_LR = 0.05
DEFAULT_SUBSAMPLE = 0.85


@dataclass
class FitReport:
    """Summary of a SkyGBM fit on held-out data."""
    f1: float
    precision: float
    recall: float
    fpr: float
    n_train: int
    n_val: int


class SkyGBM:
    """
    Two-head gradient boosting model for handover prediction.

    Usage:
        clf = SkyGBM().fit(X_train, y_train, lead_train)
        p   = clf.predict_proba(X_test)             # (N,) imminent-HO probability
        t   = clf.predict_lead_time(X_test)         # (N,) seconds until HO
        rpt = clf.evaluate(X_test, y_test)          # FitReport
    """

    def __init__(
        self,
        n_estimators: int = DEFAULT_N_TREES,
        max_depth: int = DEFAULT_MAX_DEPTH,
        learning_rate: float = DEFAULT_LR,
        subsample: float = DEFAULT_SUBSAMPLE,
        threshold: float = DEFAULT_THRESHOLD,
        random_state: int = 0,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.threshold = threshold
        self.random_state = random_state

        self.clf = GradientBoostingClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            random_state=random_state,
        )
        self.reg: Optional[GradientBoostingRegressor] = None  # built on fit
        self._trained = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lead_time: Optional[np.ndarray] = None,
    ) -> "SkyGBM":
        """
        Fit on (X, y) for classification and (X, lead_time) for regression.

        If lead_time is None, the regressor is not trained and
        predict_lead_time() returns NaN.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int32).ravel()
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X({X.shape}) and y({y.shape}) length mismatch")

        self.clf.fit(X, y)

        if lead_time is not None:
            lt = np.asarray(lead_time, dtype=np.float64).ravel()
            if lt.shape[0] != X.shape[0]:
                raise ValueError("lead_time must match X")
            # only fit regressor on positive (pre-HO) windows
            mask = y == 1
            if mask.sum() >= 5:
                self.reg = GradientBoostingRegressor(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    subsample=self.subsample,
                    random_state=self.random_state,
                )
                self.reg.fit(X[mask], lt[mask])

        self._trained = True
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return imminent-HO probability per row (shape: (N,))."""
        self._require_trained()
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        probs = self.clf.predict_proba(X)
        # column 1 is the positive class
        if probs.shape[1] < 2:
            return np.zeros(probs.shape[0])
        return probs[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Hard 0/1 prediction using the configured threshold."""
        return (self.predict_proba(X) >= self.threshold).astype(np.int32)

    def predict_lead_time(self, X: np.ndarray) -> np.ndarray:
        """Predicted seconds-until-HO for each row, NaN if regressor missing."""
        self._require_trained()
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if self.reg is None:
            return np.full(X.shape[0], np.nan)
        return self.reg.predict(X)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> FitReport:
        y = np.asarray(y, dtype=np.int32).ravel()
        y_hat = self.predict(X)
        f1 = float(f1_score(y, y_hat, zero_division=0))
        prec = float(precision_score(y, y_hat, zero_division=0))
        rec = float(recall_score(y, y_hat, zero_division=0))
        # false-positive rate
        neg = (y == 0).sum()
        fp = int(((y_hat == 1) & (y == 0)).sum())
        fpr = fp / max(int(neg), 1)
        return FitReport(
            f1=f1,
            precision=prec,
            recall=rec,
            fpr=fpr,
            n_train=int(getattr(self.clf, "n_estimators_", self.n_estimators)),
            n_val=int(X.shape[0]),
        )

    # ------------------------------------------------------------------
    # Feature importance (Sec. 6.6 of paper)
    # ------------------------------------------------------------------

    @property
    def feature_importance_(self) -> np.ndarray:
        """Return per-feature importance (shape: (31,))."""
        self._require_trained()
        return np.asarray(self.clf.feature_importances_, dtype=np.float64)

    def top_features(
        self,
        feature_names: List[str],
        k: int = 8,
    ) -> List[Tuple[str, float]]:
        """Return the top-k features by importance, sorted descending."""
        imp = self.feature_importance_
        order = np.argsort(imp)[::-1][:k]
        return [(feature_names[i], float(imp[i])) for i in order]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        with Path(path).open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "SkyGBM":
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Loaded object is not SkyGBM: {type(obj)}")
        return obj

    # ------------------------------------------------------------------
    def _require_trained(self) -> None:
        if not self._trained:
            raise RuntimeError("SkyGBM is not yet trained; call .fit first.")
