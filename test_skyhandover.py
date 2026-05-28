"""
Tests for the SkyHandover repo.

These tests exercise:
  * the 31-dim feature extractor on synthetic windows
  * the SkyGBM classifier on a small train/test split
  * the rule-based LLM reranker
  * the NTN channel model (USRP validation numbers)
  * the end-to-end pipeline (build_dataset -> train -> evaluate)
"""
from __future__ import annotations

import numpy as np
import pytest

from feature_extractor import (
    Window, extract_features, FEATURE_NAMES, GROUPS,
)
from feature_extractor.synthetic import (
    synth_normal_window, synth_preho_window, synth_dataset,
)
from gbm_predictor import SkyGBM
from llm_reranker import LLMReranker
from usrp_emulator import NTNChannel, ChannelParams
from skyhandover import build_dataset, train_model, evaluate


# ----------------------------------------------------------------------
# Feature extractor
# ----------------------------------------------------------------------

def test_feature_catalog_is_31():
    assert len(FEATURE_NAMES) == 31


def test_feature_groups_partition_invariants():
    invariant_idxs = sum((GROUPS[g] for g in "ABCD"), [])
    raw_idxs = GROUPS["RAW"]
    assert sorted(invariant_idxs) == list(range(16))
    assert sorted(raw_idxs) == list(range(16, 31))


def test_extract_empty_window_does_not_crash():
    vec = extract_features(Window())
    assert vec.shape == (31,)
    assert np.all(np.isfinite(vec))


def test_extract_synthetic_normal_window_dl_ul_ratio_near_089():
    rng = np.random.default_rng(0)
    rows = np.vstack([
        extract_features(synth_normal_window(rng)) for _ in range(200)
    ])
    # Group A feature index 0 is dl/ul tbs ratio; should mean ~0.89
    mean_ratio = rows[:, 0].mean()
    assert 0.86 <= mean_ratio <= 0.92, mean_ratio


def test_extract_synthetic_preho_window_dl_ul_ratio_falls():
    rng = np.random.default_rng(0)
    # very-near-HO windows
    near = np.vstack([
        extract_features(synth_preho_window(rng, seconds_until_ho=0.0))
        for _ in range(100)
    ])
    # 12-seconds-before windows, should be close to normal
    far = np.vstack([
        extract_features(synth_preho_window(rng, seconds_until_ho=15.0))
        for _ in range(100)
    ])
    # near-HO should have much lower DL/UL ratio than far
    assert near[:, 0].mean() < far[:, 0].mean()
    assert near[:, 0].mean() < 0.75


# ----------------------------------------------------------------------
# SkyGBM
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def synth_data():
    return build_dataset(n_normal=600, n_preho=300, seed=1)


def test_gbm_fits_and_predicts(synth_data):
    X, y, lead = synth_data
    model = SkyGBM(n_estimators=80, max_depth=4).fit(X, y, lead)
    probs = model.predict_proba(X)
    assert probs.shape == (X.shape[0],)
    assert np.all((0 <= probs) & (probs <= 1))


def test_gbm_evaluate_on_held_out_data(synth_data):
    X, y, lead = synth_data
    n = X.shape[0]
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    half = n // 2
    tr, te = idx[:half], idx[half:]
    model = SkyGBM(n_estimators=80, max_depth=4).fit(X[tr], y[tr], lead[tr])
    rpt = model.evaluate(X[te], y[te])
    assert rpt.f1 > 0.6, rpt
    assert rpt.fpr < 0.20, rpt


def test_gbm_feature_importance_sums_to_one(synth_data):
    X, y, lead = synth_data
    model = SkyGBM(n_estimators=80, max_depth=4).fit(X, y, lead)
    imp = model.feature_importance_
    assert imp.shape == (31,)
    assert abs(imp.sum() - 1.0) < 1e-6


# ----------------------------------------------------------------------
# Reranker
# ----------------------------------------------------------------------

def test_reranker_boosts_low_dl_ul_ratio():
    rr = LLMReranker()
    feat = np.zeros(31)
    feat[0] = 0.50   # dl/ul ratio below threshold (0.55)
    refined = rr.rerank_one(0.30, feat)
    assert refined >= 0.30 + 0.12 - 1e-9


def test_reranker_clips_at_one():
    rr = LLMReranker()
    feat = np.zeros(31)
    feat[0] = 0.50   # +0.12
    feat[8] = 0.99   # rach/rrc cooc > 0.3   +0.14
    rr._mr_density_thresh = 0.0
    feat[9] = 5.0    # mr_density above 0    +0.08
    refined = rr.rerank_one(0.9, feat)
    assert refined == 1.0


# ----------------------------------------------------------------------
# NTN channel
# ----------------------------------------------------------------------

def test_channel_delay_bracketed_by_3gpp_refs():
    chan = NTNChannel(ChannelParams(pass_duration_s=300.0))
    rpt = chan.validate_against_3gpp()
    # delay min ~ 1.83 ms, max ~ 7.19 ms (paper says delay 1.83-7.19)
    assert 1.7 <= rpt["delay_min_ms"] <= 1.95
    assert 6.6 <= rpt["delay_max_ms"] <= 7.4


def test_channel_doppler_peak_within_paper_tolerance():
    chan = NTNChannel(ChannelParams(pass_duration_s=300.0))
    rpt = chan.validate_against_3gpp()
    # paper says 25.35 ppm (5.6% above 24 ppm)
    assert 22.0 <= rpt["doppler_peak_ppm"] <= 28.0


def test_channel_rsrp_median_near_minus_121():
    chan = NTNChannel(ChannelParams(pass_duration_s=300.0, seed=0))
    rpt = chan.validate_against_3gpp()
    assert -123.0 <= rpt["rsrp_median_dbm"] <= -119.0


# ----------------------------------------------------------------------
# End-to-end pipeline
# ----------------------------------------------------------------------

def test_pipeline_end_to_end_clears_target_f1():
    X, y, lead = build_dataset(n_normal=800, n_preho=320, seed=7)
    # train/test split
    n = X.shape[0]
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    cut = int(0.75 * n)
    tr, te = idx[:cut], idx[cut:]
    model = train_model(X[tr], y[tr], lead[tr])
    rpt = evaluate(model, X[te], y[te], lead_true=lead[te])
    assert rpt["f1"] > 0.80, rpt
    assert rpt["fpr"] < 0.15, rpt
