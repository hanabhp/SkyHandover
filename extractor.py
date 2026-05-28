"""
feature_extractor/extractor.py

Implements the 16 protocol invariants and 15 raw counters described
in Sec. 5.1 of the SkyHandover paper.

The four invariant groups are:

  Group A (4 features), DL/UL asymmetry:
    A1  DL/UL TBS ratio
    A2  DL/UL HARQ-ACK ratio
    A3  DL/UL RLC PDU ratio
    A4  PDCP/RLC throughput ratio

  Group B (4 features), gradient correlations:
    B1  DL TBS gradient (mean d/dt over window)
    B2  UL TBS gradient
    B3  MCS gradient
    B4  RLC retransmission gradient

  Group C (4 features), causal consistency (3GPP state-machine):
    C1  RACH / RRC reconfig co-occurrence density
    C2  Measurement-report density (per second)
    C3  RRC reconfiguration rate
    C4  DRX interruption ratio

  Group D (4 features), PHY state indicators:
    D1  PDCCH aggregation level (mean)
    D2  RSRP proxy drop (window end minus window start)
    D3  Uplink power trend
    D4  CQI drop indicator

Plus 15 raw counters: DL_TBS_total, UL_TBS_total, MCS_DL_mean,
MCS_UL_mean, HARQ_NACK_DL, HARQ_NACK_UL, RLC_retx_DL, RLC_retx_UL,
PDCP_pkts_DL, PDCP_pkts_UL, MAC_CE_count, BSR_count, SR_count,
MR_A2, MR_A5.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Dict
import numpy as np


# ----------------------------------------------------------------------
# Feature catalog
# ----------------------------------------------------------------------

INVARIANT_NAMES: List[str] = [
    # Group A: DL/UL asymmetry
    "A_dl_ul_tbs_ratio",
    "A_dl_ul_harq_ack_ratio",
    "A_dl_ul_rlc_pdu_ratio",
    "A_pdcp_rlc_tput_ratio",
    # Group B: gradient correlations
    "B_dl_tbs_gradient",
    "B_ul_tbs_gradient",
    "B_mcs_gradient",
    "B_rlc_retx_gradient",
    # Group C: causal consistency
    "C_rach_rrc_cooccurrence",
    "C_mr_density",
    "C_rrc_reconfig_rate",
    "C_drx_interruption_ratio",
    # Group D: PHY state
    "D_pdcch_aggregation_level",
    "D_rsrp_proxy_drop",
    "D_ul_power_trend",
    "D_cqi_drop_indicator",
]

RAW_COUNTERS: List[str] = [
    "raw_dl_tbs_total",
    "raw_ul_tbs_total",
    "raw_mcs_dl_mean",
    "raw_mcs_ul_mean",
    "raw_harq_nack_dl",
    "raw_harq_nack_ul",
    "raw_rlc_retx_dl",
    "raw_rlc_retx_ul",
    "raw_pdcp_pkts_dl",
    "raw_pdcp_pkts_ul",
    "raw_mac_ce_count",
    "raw_bsr_count",
    "raw_sr_count",
    "raw_mr_a2_count",
    "raw_mr_a5_count",
]

FEATURE_NAMES: List[str] = INVARIANT_NAMES + RAW_COUNTERS
assert len(FEATURE_NAMES) == 31, "Feature catalog must be exactly 31 features."

GROUPS: Dict[str, List[int]] = {
    "A": [0, 1, 2, 3],
    "B": [4, 5, 6, 7],
    "C": [8, 9, 10, 11],
    "D": [12, 13, 14, 15],
    "RAW": list(range(16, 31)),
}


# ----------------------------------------------------------------------
# Window data model
# ----------------------------------------------------------------------

@dataclass
class Window:
    """
    A 2.5-second observation window of decoded cross-layer messages.

    Each list contains per-event records (one record per protocol event
    inside the window). Times are in seconds since the window start.
    """
    # Window-level metadata
    duration_s: float = 2.5
    carrier: str = "T-Mobile"
    mobility: str = "driving"        # driving | walking | static
    # MAC layer
    dl_tbs: List[int] = field(default_factory=list)       # bytes per TB
    ul_tbs: List[int] = field(default_factory=list)
    dl_mcs: List[int] = field(default_factory=list)       # 0..28
    ul_mcs: List[int] = field(default_factory=list)
    dl_harq_acks: int = 0
    dl_harq_nacks: int = 0
    ul_harq_acks: int = 0
    ul_harq_nacks: int = 0
    mac_ce_count: int = 0
    bsr_count: int = 0
    sr_count: int = 0
    drx_interrupt_count: int = 0
    pdcch_agg_levels: List[int] = field(default_factory=list)  # 1,2,4,8,16
    # RLC
    rlc_pdus_dl: int = 0
    rlc_pdus_ul: int = 0
    rlc_retx_dl: int = 0
    rlc_retx_ul: int = 0
    # PDCP
    pdcp_pkts_dl: int = 0
    pdcp_pkts_ul: int = 0
    pdcp_bytes_dl: int = 0
    pdcp_bytes_ul: int = 0
    # RRC layer
    measurement_reports: int = 0
    mr_event_a2_count: int = 0
    mr_event_a5_count: int = 0
    rrc_reconfigurations: int = 0
    rach_events: int = 0
    # PHY layer
    rsrp_start_dbm: float = -121.0
    rsrp_end_dbm: float = -121.0
    cqi_start: int = 9
    cqi_end: int = 9
    ul_power_start_dbm: float = 13.0
    ul_power_end_dbm: float = 13.0


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _safe_ratio(num: float, den: float, default: float = 0.0) -> float:
    """Safe division so empty windows do not produce inf/NaN."""
    if den <= 1e-9:
        return default
    return float(num) / float(den)


def _gradient(values: List[float]) -> float:
    """
    Mean rate of change (units per second). Returns 0 when fewer than
    two samples are present.
    """
    n = len(values)
    if n < 2:
        return 0.0
    # uniform spacing approximation across the window
    return float((values[-1] - values[0])) / float(n - 1)


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------

def extract_features(w: Window) -> np.ndarray:
    """
    Extract the 31-dimensional feature vector from a Window.

    The returned vector follows the order in FEATURE_NAMES.
    """
    dl_tbs_total = float(sum(w.dl_tbs)) if w.dl_tbs else 0.0
    ul_tbs_total = float(sum(w.ul_tbs)) if w.ul_tbs else 0.0

    # ---------- Group A: DL/UL asymmetry ----------
    A1 = _safe_ratio(ul_tbs_total, dl_tbs_total + ul_tbs_total, 0.5)
    # canonical form used in the paper is UL / (DL + UL); A1=0.5 -> equal,
    # below 0.5 means DL dominates. The textual "DL/UL TBS ratio at 0.89"
    # in the paper is the *MAC throughput ratio* defined as
    # DL_payload / (DL_payload + UL_payload), so we store that:
    A1 = _safe_ratio(dl_tbs_total, dl_tbs_total + ul_tbs_total, 0.5)

    A2 = _safe_ratio(
        float(w.dl_harq_acks),
        float(w.dl_harq_acks + w.ul_harq_acks),
        0.5,
    )
    A3 = _safe_ratio(float(w.rlc_pdus_dl),
                     float(w.rlc_pdus_dl + w.rlc_pdus_ul), 0.5)
    A4 = _safe_ratio(
        float(w.pdcp_bytes_dl + w.pdcp_bytes_ul),
        max(1.0, dl_tbs_total + ul_tbs_total),
        1.0,
    )

    # ---------- Group B: gradient correlations ----------
    # Per-bin TBS time series, 10 bins across the window
    nb = 10
    dl_series = _bin_series(w.dl_tbs, nb)
    ul_series = _bin_series(w.ul_tbs, nb)
    mcs_dl_series = _bin_series([float(x) for x in w.dl_mcs], nb, agg="mean")
    rlc_retx_series = _bin_series(
        [float(w.rlc_retx_dl)] * nb, nb, agg="passthrough"
    )

    B1 = _gradient(dl_series)
    B2 = _gradient(ul_series)
    B3 = _gradient(mcs_dl_series)
    B4 = _gradient(rlc_retx_series)

    # ---------- Group C: causal consistency ----------
    # rach/rrc co-occurrence density: rach_events when rrc_reconfigs > 0
    C1 = (
        _safe_ratio(float(min(w.rach_events, w.rrc_reconfigurations)),
                    float(max(1, w.rrc_reconfigurations)), 0.0)
        if w.rrc_reconfigurations > 0
        else 0.0
    )
    C2 = float(w.measurement_reports) / max(w.duration_s, 1e-3)
    C3 = float(w.rrc_reconfigurations) / max(w.duration_s, 1e-3)
    C4 = _safe_ratio(
        float(w.drx_interrupt_count),
        float(len(w.dl_tbs) + len(w.ul_tbs)),
        0.0,
    )

    # ---------- Group D: PHY state ----------
    D1 = float(np.mean(w.pdcch_agg_levels)) if w.pdcch_agg_levels else 2.0
    D2 = float(w.rsrp_start_dbm - w.rsrp_end_dbm)   # positive = drop
    D3 = float(w.ul_power_end_dbm - w.ul_power_start_dbm)
    D4 = float(w.cqi_start - w.cqi_end)             # positive = drop

    # ---------- 15 raw counters ----------
    raws = [
        dl_tbs_total,
        ul_tbs_total,
        float(np.mean(w.dl_mcs)) if w.dl_mcs else 0.0,
        float(np.mean(w.ul_mcs)) if w.ul_mcs else 0.0,
        float(w.dl_harq_nacks),
        float(w.ul_harq_nacks),
        float(w.rlc_retx_dl),
        float(w.rlc_retx_ul),
        float(w.pdcp_pkts_dl),
        float(w.pdcp_pkts_ul),
        float(w.mac_ce_count),
        float(w.bsr_count),
        float(w.sr_count),
        float(w.mr_event_a2_count),
        float(w.mr_event_a5_count),
    ]

    vec = np.array(
        [A1, A2, A3, A4,
         B1, B2, B3, B4,
         C1, C2, C3, C4,
         D1, D2, D3, D4,
         *raws],
        dtype=np.float64,
    )
    assert vec.shape == (31,), f"Bad feature shape: {vec.shape}"
    return vec


def _bin_series(values: List, n_bins: int, agg: str = "sum") -> List[float]:
    """Bin a flat event list into n_bins equal-time bins."""
    if not values:
        return [0.0] * n_bins
    bins = np.array_split(np.asarray(values, dtype=float), n_bins)
    if agg == "sum":
        return [float(b.sum()) if len(b) else 0.0 for b in bins]
    if agg == "mean":
        return [float(b.mean()) if len(b) else 0.0 for b in bins]
    if agg == "passthrough":
        # values is already binned, just truncate / pad
        v = list(values)[:n_bins]
        while len(v) < n_bins:
            v.append(0.0)
        return [float(x) for x in v]
    raise ValueError(f"Unknown aggregator: {agg}")


def extract_from_trace(windows: Iterable[Window]) -> np.ndarray:
    """
    Extract features from an iterable of windows; returns an (N, 31)
    matrix.
    """
    rows = [extract_features(w) for w in windows]
    if not rows:
        return np.zeros((0, 31), dtype=np.float64)
    return np.vstack(rows)
