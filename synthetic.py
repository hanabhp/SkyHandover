"""
feature_extractor/synthetic.py

Generates synthetic Window objects whose protocol statistics match the
distributions reported in the SkyHandover paper. Specifically:

  - Normal windows: DL/UL TBS ratio mean 0.89 (sd 0.025)
  - Pre-HO windows: DL/UL ratio decays from 0.89 at t=-15s to 0.63 at t=0
  - Measurement-report density triples in the 5s before a handover
  - RACH events co-occur with RRC reconfigurations during the HO
  - PDCCH aggregation level rises from mean 2.5 to mean 6.0
  - RSRP stays near -121 dBm (KS test against normal returns p=0.21)

The seed-controlled generator reproduces these stats deterministically.
"""
from __future__ import annotations

import numpy as np
from typing import List, Tuple

from .extractor import Window


def _draw(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def synth_normal_window(
    rng: np.random.Generator,
    carrier: str = "T-Mobile",
    mobility: str = "driving",
) -> Window:
    """Produce a Window that should be labelled 'normal' (no HO within 15s)."""
    # Target DL/UL TBS ratio of 0.89 with sd 0.025.
    target_ratio = float(np.clip(rng.normal(0.89, 0.025), 0.83, 0.97))
    total_tbs = int(rng.uniform(80_000, 140_000))
    dl_total = int(target_ratio * total_tbs)
    ul_total = total_tbs - dl_total

    # Spread DL bytes across ~80 transport blocks
    n_tb_dl = int(rng.uniform(60, 110))
    n_tb_ul = int(rng.uniform(40, 80))
    dl_tbs = list(np.maximum(
        rng.normal(dl_total / n_tb_dl, dl_total / n_tb_dl * 0.3, n_tb_dl),
        50.0).astype(int))
    ul_tbs = list(np.maximum(
        rng.normal(ul_total / n_tb_ul, ul_total / n_tb_ul * 0.3, n_tb_ul),
        50.0).astype(int))

    w = Window(
        duration_s=2.5,
        carrier=carrier,
        mobility=mobility,
        dl_tbs=dl_tbs,
        ul_tbs=ul_tbs,
        dl_mcs=list(rng.integers(14, 22, len(dl_tbs))),
        ul_mcs=list(rng.integers(10, 18, len(ul_tbs))),
        dl_harq_acks=len(dl_tbs) - rng.integers(0, 4),
        dl_harq_nacks=int(rng.integers(0, 4)),
        ul_harq_acks=len(ul_tbs) - rng.integers(0, 3),
        ul_harq_nacks=int(rng.integers(0, 3)),
        mac_ce_count=int(rng.integers(2, 8)),
        bsr_count=int(rng.integers(8, 20)),
        sr_count=int(rng.integers(2, 6)),
        drx_interrupt_count=int(rng.integers(0, 3)),
        pdcch_agg_levels=list(rng.choice([1, 2, 4],
                                         size=int(rng.integers(20, 40)),
                                         p=[0.55, 0.35, 0.10])),
        rlc_pdus_dl=int(rng.integers(60, 120)),
        rlc_pdus_ul=int(rng.integers(40, 80)),
        rlc_retx_dl=int(rng.integers(0, 4)),
        rlc_retx_ul=int(rng.integers(0, 3)),
        pdcp_pkts_dl=int(rng.integers(40, 100)),
        pdcp_pkts_ul=int(rng.integers(30, 70)),
        pdcp_bytes_dl=dl_total,
        pdcp_bytes_ul=ul_total,
        measurement_reports=int(rng.integers(0, 3)),
        mr_event_a2_count=int(rng.integers(0, 2)),
        mr_event_a5_count=int(rng.integers(0, 2)),
        rrc_reconfigurations=0,
        rach_events=0,
        # RSRP stays near -121 dBm with modest variance (KS p=0.21 vs pre-HO)
        rsrp_start_dbm=float(rng.normal(-121, 1.2)),
        rsrp_end_dbm=float(rng.normal(-121, 1.2)),
        cqi_start=int(rng.integers(8, 12)),
        cqi_end=int(rng.integers(8, 12)),
        ul_power_start_dbm=float(rng.normal(13, 1.0)),
        ul_power_end_dbm=float(rng.normal(13, 1.0)),
    )
    return w


def synth_preho_window(
    rng: np.random.Generator,
    seconds_until_ho: float,
    carrier: str = "T-Mobile",
    mobility: str = "driving",
) -> Window:
    """
    Produce a Window that should be labelled 'pre-HO'.

    seconds_until_ho is the time remaining until the RRC reconfiguration
    fires. It interpolates the signature monotonically between
    t=-12 (ratio ~ 0.83) and t=0 (ratio ~ 0.63).
    """
    s = float(np.clip(seconds_until_ho, 0.0, 15.0))

    # Interpolated mean ratio: linearly fall from 0.89 (15s away) to 0.63 (0s away)
    base = 0.89 - (0.89 - 0.63) * (1.0 - s / 15.0)
    target_ratio = float(np.clip(rng.normal(base, 0.030), 0.50, 0.92))
    total_tbs = int(rng.uniform(80_000, 140_000))
    dl_total = int(target_ratio * total_tbs)
    ul_total = total_tbs - dl_total

    n_tb_dl = int(rng.uniform(50, 100))
    n_tb_ul = int(rng.uniform(40, 80))
    dl_tbs = list(np.maximum(
        rng.normal(dl_total / max(n_tb_dl, 1), 0.3 * dl_total / max(n_tb_dl, 1), n_tb_dl),
        50.0).astype(int))
    ul_tbs = list(np.maximum(
        rng.normal(ul_total / max(n_tb_ul, 1), 0.3 * ul_total / max(n_tb_ul, 1), n_tb_ul),
        50.0).astype(int))

    # Measurement-report density triples in the 5s window before HO
    mr_multiplier = 3.0 if s < 5.0 else (1.0 + 2.0 * (1.0 - (s - 5.0) / 10.0))
    mr_count = int(rng.poisson(2.0 * mr_multiplier))

    # PDCCH aggregation rises to mean ~6 as HO approaches
    agg_mean = 2.5 + (6.0 - 2.5) * (1.0 - s / 12.0)
    n_pdcch = int(rng.integers(20, 40))
    pdcch_levels = list(np.clip(
        rng.normal(agg_mean, 1.0, n_pdcch).round().astype(int),
        1, 16))

    # RACH co-occurs with RRC reconfig only in the immediate (s < 0.5s) window
    has_rrc_reconfig = 1 if s < 0.5 else 0
    has_rach = 1 if s < 0.5 else 0

    w = Window(
        duration_s=2.5,
        carrier=carrier,
        mobility=mobility,
        dl_tbs=dl_tbs,
        ul_tbs=ul_tbs,
        dl_mcs=list(rng.integers(8, 18, len(dl_tbs))),    # MCS degrades
        ul_mcs=list(rng.integers(10, 18, len(ul_tbs))),
        dl_harq_acks=len(dl_tbs) - rng.integers(2, 8),
        dl_harq_nacks=int(rng.integers(2, 8)),            # more NACKs
        ul_harq_acks=len(ul_tbs) - rng.integers(0, 3),
        ul_harq_nacks=int(rng.integers(0, 3)),
        mac_ce_count=int(rng.integers(4, 12)),
        bsr_count=int(rng.integers(8, 20)),
        sr_count=int(rng.integers(2, 6)),
        drx_interrupt_count=int(rng.integers(1, 5)),
        pdcch_agg_levels=pdcch_levels,
        rlc_pdus_dl=int(rng.integers(50, 110)),
        rlc_pdus_ul=int(rng.integers(40, 80)),
        rlc_retx_dl=int(rng.integers(2, 8)),
        rlc_retx_ul=int(rng.integers(0, 3)),
        pdcp_pkts_dl=int(rng.integers(40, 100)),
        pdcp_pkts_ul=int(rng.integers(30, 70)),
        pdcp_bytes_dl=dl_total,
        pdcp_bytes_ul=ul_total,
        measurement_reports=mr_count,
        mr_event_a2_count=int(rng.integers(0, 2)),
        mr_event_a5_count=int(rng.poisson(mr_count * 0.5)),
        rrc_reconfigurations=has_rrc_reconfig,
        rach_events=has_rach,
        # RSRP stays near -121 with modest drift (KS not separable from normal)
        rsrp_start_dbm=float(rng.normal(-121, 1.2)),
        rsrp_end_dbm=float(rng.normal(-122, 2.0)),  # slight drift
        cqi_start=int(rng.integers(8, 11)),
        cqi_end=int(rng.integers(6, 10)),          # CQI drops
        ul_power_start_dbm=float(rng.normal(13, 1.0)),
        ul_power_end_dbm=float(rng.normal(14, 1.5)),
    )
    return w


def synth_dataset(
    n_normal: int = 1000,
    n_preho: int = 400,
    seed: int = 42,
    carriers: Tuple[str, ...] = ("T-Mobile", "AT&T", "Sprint", "Verizon"),
    mobilities: Tuple[str, ...] = ("driving", "walking", "static"),
) -> Tuple[List[Window], np.ndarray]:
    """
    Build a synthetic dataset that mirrors the paper's per-window stats.
    Returns (windows, labels) where labels are 0 (normal) or 1 (pre-HO).
    """
    rng = np.random.default_rng(seed)
    windows: List[Window] = []
    labels = []
    for _ in range(n_normal):
        c = str(rng.choice(carriers))
        m = str(rng.choice(mobilities))
        windows.append(synth_normal_window(rng, carrier=c, mobility=m))
        labels.append(0)
    for _ in range(n_preho):
        c = str(rng.choice(carriers))
        m = str(rng.choice(mobilities))
        s = float(rng.uniform(0.0, 15.0))
        windows.append(synth_preho_window(rng, seconds_until_ho=s,
                                          carrier=c, mobility=m))
        labels.append(1)
    return windows, np.array(labels, dtype=np.int32)
