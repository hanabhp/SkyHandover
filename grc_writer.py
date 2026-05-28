"""
usrp_emulator/grc_writer.py

Emit (a) a GNU Radio Companion .grc XML flow graph that runs the NTN
channel impairments on a USRP B210 pair in loopback, and (b) a runtime
JSON config that the GRC flow graph reads at startup.

The .grc file is hand-crafted at the XML level rather than via the
gnuradio.gr Python API because writing it textually keeps the repo
runnable without a GNU Radio install.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .channel import ChannelParams


GRC_FLOWGRAPH_TEMPLATE = """\
options:
  parameters:
    author: SkyHandover emulator
    catch_exceptions: 'True'
    category: '[GRC Hier Blocks]'
    cmake_opt: ''
    comment: ''
    copyright: ''
    description: 'NTN channel emulator for SkyHandover'
    gen_cmake: 'On'
    gen_linking: dynamic
    generate_options: no_gui
    hier_block_src_path: '.:'
    id: skyhandover_ntn_emulator
    max_nouts: '0'
    output_language: python
    placement: (0,0)
    qt_qss_theme: ''
    realtime_scheduling: ''
    run: 'True'
    run_command: '{{ python }} -u {{ filename }}'
    run_options: prompt
    sizing_mode: fixed
    thread_safe_setters: ''
    title: 'SkyHandover NTN Emulator'
    window_size: (1280, 1024)
  states:
    coordinate: [8, 8]
    rotation: 0
    state: enabled

blocks:
- name: samp_rate
  id: variable
  parameters:
    comment: ''
    value: '{samp_rate}'
  states:
    bus_sink: false
    bus_source: false
    bus_structure: null
    coordinate: [184, 12]
    rotation: 0
    state: enabled

- name: usrp_src
  id: uhd_usrp_source
  parameters:
    center_freq: '{center_freq_hz}'
    gain: '40'
    samp_rate: samp_rate
    args: '"serial=B210_TX,recv_frame_size=8000"'
  states:
    coordinate: [40, 220]
    rotation: 0
    state: enabled

- name: doppler_block
  id: ntn_doppler_cc
  parameters:
    freq_hz: '{center_freq_hz}'
    pass_duration_s: '{pass_duration_s}'
    band_hz: '{band_hz}'
  states:
    coordinate: [310, 220]
    rotation: 0
    state: enabled

- name: delay_block
  id: ntn_var_delay_cc
  parameters:
    min_delay_ms: '{min_delay_ms}'
    max_delay_ms: '{max_delay_ms}'
    pass_duration_s: '{pass_duration_s}'
  states:
    coordinate: [580, 220]
    rotation: 0
    state: enabled

- name: pathloss_block
  id: ntn_pathloss_cc
  parameters:
    target_rsrp_dbm: '{target_rsrp_dbm}'
    jitter_db: '{rsrp_jitter_db}'
  states:
    coordinate: [840, 220]
    rotation: 0
    state: enabled

- name: beam_event_block
  id: ntn_beam_transition_cc
  parameters:
    period_s: '{beam_period_s}'
    drop_ms: '{beam_drop_ms}'
  states:
    coordinate: [1100, 220]
    rotation: 0
    state: enabled

- name: usrp_sink
  id: uhd_usrp_sink
  parameters:
    center_freq: '{center_freq_hz}'
    gain: '30'
    samp_rate: samp_rate
    args: '"serial=B210_RX,send_frame_size=8000"'
  states:
    coordinate: [1360, 220]
    rotation: 0
    state: enabled

connections:
- [usrp_src, '0', doppler_block, '0']
- [doppler_block, '0', delay_block, '0']
- [delay_block, '0', pathloss_block, '0']
- [pathloss_block, '0', beam_event_block, '0']
- [beam_event_block, '0', usrp_sink, '0']

metadata:
  file_format: 1
"""


def write_grc_flowgraph(
    path: str | Path,
    params: Optional[ChannelParams] = None,
    samp_rate_hz: int = 7_680_000,
    center_freq_hz: float = 1.9125e9,
) -> None:
    """Write a runnable GRC flow graph to `path`."""
    p = params or ChannelParams()
    body = GRC_FLOWGRAPH_TEMPLATE.format(
        samp_rate=samp_rate_hz,
        center_freq_hz=int(center_freq_hz),
        band_hz=int(p.doppler_band_hz),
        pass_duration_s=p.pass_duration_s,
        min_delay_ms=1.83,
        max_delay_ms=7.19,
        target_rsrp_dbm=p.rsrp_target_dbm,
        rsrp_jitter_db=p.rsrp_jitter_db,
        beam_period_s=p.beam_transition_rate_s,
        beam_drop_ms=p.beam_transition_amplitude_drop_ms,
    )
    Path(path).write_text(body)


def write_emulator_config(
    path: str | Path,
    params: Optional[ChannelParams] = None,
) -> None:
    """Write a runtime JSON config that the flow graph reads at startup."""
    p = params or ChannelParams()
    cfg = {
        "schema": "skyhandover.usrp_emulator/v1",
        "orbit": {
            "altitude_km": 530.0,
            "min_elevation_deg": p.min_elevation_deg,
            "pass_duration_s": p.pass_duration_s,
            "orbital_velocity_kms": 7.66,
        },
        "rf": {
            "band_hz": p.doppler_band_hz,
            "target_rsrp_dbm": p.rsrp_target_dbm,
            "rsrp_jitter_db": p.rsrp_jitter_db,
        },
        "events": {
            "beam_transition_period_s": p.beam_transition_rate_s,
            "beam_transition_drop_ms": p.beam_transition_amplitude_drop_ms,
        },
        "calibration_targets_from_paper": {
            "delay_nadir_ms_3gpp_ref": 1.77,
            "delay_15deg_ms_3gpp_ref": 6.83,
            "doppler_ppm_3gpp_ref": 24.0,
            "rsrp_median_dbm_garcia2025": -121.0,
        },
    }
    Path(path).write_text(json.dumps(cfg, indent=2))
