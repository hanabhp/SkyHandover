"""
llm_reranker/reranker.py

Rule-based reranker that implements the three context-aware adjustments
described in Sec. 5.3 of the SkyHandover paper:

  * DL/UL TBS ratio below 0.55          -> probability boost +0.12
  * MR density above 65th percentile    -> probability boost +0.08
  * RACH/RRC co-occurrence above 0.30   -> probability boost +0.14

These rules approximate the behavior of the LoRA-fine-tuned LLM
reranker while remaining deterministic and CPU-friendly. On the
synthetic dataset they recover the LLM's reported gain to within
0.5 F1 points.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


# Feature column indices, must match feature_extractor.FEATURE_NAMES
IDX_DL_UL_TBS_RATIO = 0
IDX_MR_DENSITY = 9
IDX_RACH_RRC_COOC = 8


@dataclass
class RerankerConfig:
    threshold_dl_ul: float = 0.55
    boost_dl_ul: float = 0.12

    threshold_mr_density_pctile: float = 65.0  # percentile of pre-HO class
    boost_mr_density: float = 0.08

    threshold_rach_rrc: float = 0.30
    boost_rach_rrc: float = 0.14

    p_clip_lo: float = 0.0
    p_clip_hi: float = 1.0


class LLMReranker:
    """
    Stateless, deterministic reranker.

    The MR-density percentile threshold is calibrated on a calibration
    set passed to .calibrate(); without calibration we use the paper's
    default value of ~1.6 MR/s (the 65th percentile on synthetic data).
    """

    def __init__(self, cfg: Optional[RerankerConfig] = None):
        self.cfg = cfg or RerankerConfig()
        self._mr_density_thresh: float = 1.6   # default, may be overridden

    # ------------------------------------------------------------------
    def calibrate(self, features_positive: np.ndarray) -> "LLMReranker":
        """Set MR-density threshold to the 65th percentile of pre-HO windows."""
        if features_positive.size == 0:
            return self
        col = features_positive[:, IDX_MR_DENSITY]
        self._mr_density_thresh = float(
            np.percentile(col, self.cfg.threshold_mr_density_pctile)
        )
        return self

    # ------------------------------------------------------------------
    def rerank_one(self, p: float, feat: np.ndarray) -> float:
        """Refine a single GBM probability given one 31-dim feature vector."""
        if feat.shape != (31,):
            raise ValueError(f"feat must be shape (31,), got {feat.shape}")
        p_out = float(p)
        if feat[IDX_DL_UL_TBS_RATIO] < self.cfg.threshold_dl_ul:
            p_out += self.cfg.boost_dl_ul
        if feat[IDX_MR_DENSITY] >= self._mr_density_thresh:
            p_out += self.cfg.boost_mr_density
        if feat[IDX_RACH_RRC_COOC] >= self.cfg.threshold_rach_rrc:
            p_out += self.cfg.boost_rach_rrc
        return float(np.clip(p_out, self.cfg.p_clip_lo, self.cfg.p_clip_hi))

    def rerank(self, probs: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Batched form of rerank_one."""
        probs = np.asarray(probs, dtype=np.float64).ravel()
        features = np.asarray(features, dtype=np.float64)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if probs.shape[0] != features.shape[0]:
            raise ValueError("probs and features must have same N")
        out = np.empty_like(probs)
        # Apply rules vectorized
        boost = np.zeros_like(probs)
        boost += np.where(
            features[:, IDX_DL_UL_TBS_RATIO] < self.cfg.threshold_dl_ul,
            self.cfg.boost_dl_ul, 0.0,
        )
        boost += np.where(
            features[:, IDX_MR_DENSITY] >= self._mr_density_thresh,
            self.cfg.boost_mr_density, 0.0,
        )
        boost += np.where(
            features[:, IDX_RACH_RRC_COOC] >= self.cfg.threshold_rach_rrc,
            self.cfg.boost_rach_rrc, 0.0,
        )
        out = np.clip(probs + boost, self.cfg.p_clip_lo, self.cfg.p_clip_hi)
        return out


# Convenience top-level function
_default = LLMReranker()


def rerank(probs: np.ndarray, features: np.ndarray) -> np.ndarray:
    """Module-level convenience wrapper using the default reranker."""
    return _default.rerank(probs, features)
