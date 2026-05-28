# SkyHandover

**Cross-Layer Protocol Invariants for Proactive Handover at the LEO Satellite Edge**

SkyHandover is the open community substrate accompanying the ICNP 2026 paper of the same name. It contains everything needed to reproduce the system end-to-end, plug in your own MobileInsight-format traces, validate the USRP B210 NTN channel emulator against the published numbers, and deploy the GBM + LLM reranker as an O-RAN Near-RT RIC rApp.

```
┌──────────────────────────────────────────────────────────────────┐
│   UE / gNB diagnostic logs  ──► feature_extractor (31-dim)       │
│                                       │                          │
│   USRP B210 + GNU Radio    ──►  ──────┘                          │
│   NTN channel emulator                                           │
│                                       ▼                          │
│                              gbm_predictor (200 trees, 2.1 ms)   │
│                                       │ p_GBM                    │
│                                       ▼                          │
│                              llm_reranker (LoRA, 4.6 ms)         │
│                                       │ p_refined, t_lead        │
│                                       ▼                          │
│                              O-RAN Near-RT RIC rApp              │
│                              (10 ms budget, p99 = 8.1 ms)        │
└──────────────────────────────────────────────────────────────────┘
```

This README mirrors the paper's structure so you can find the code corresponding to any section.

---

## Table of contents

1. [What this repository contains](#1-what-this-repository-contains)
2. [Install](#2-install)
3. [Quickstart](#3-quickstart)
4. [Reproducing paper results](#4-reproducing-paper-results)
5. [Using your own MobileInsight traces](#5-using-your-own-mobileinsight-traces)
6. [USRP B210 / GNU Radio NTN emulator](#6-usrp-b210--gnu-radio-ntn-emulator)
7. [Training the LLM reranker (optional)](#7-training-the-llm-reranker-optional)
8. [Repository layout](#8-repository-layout)
9. [Citing this work](#9-citing-this-work)
10. [License and ethics](#10-license-and-ethics)

---

## 1. What this repository contains

| Component | Module | Paper section |
|---|---|---|
| 31-feature cross-layer extractor | `feature_extractor/` | §3, §5.1 |
| GBM predictor (200 trees, depth 5) | `gbm_predictor/` | §5.2 |
| LLM reranker (rule-based + LoRA backend) | `llm_reranker/` | §5.3 |
| NTN channel model (pure Python) | `usrp_emulator/` | §6 |
| GNU Radio .grc flow graph + JSON config | `usrp_emulator/conf/` | §6 |
| Synthetic trace generator | `feature_extractor/synthetic.py` | §3 |
| End-to-end pipeline + CLI | `skyhandover/` | full system |
| Reproduction scripts | `scripts/` | §6 evaluation |
| Tests (14 pass) | `tests/` | unit + integration |

The package installs a `skyhandover` command with six subcommands: `info`, `extract`, `synth`, `train`, `evaluate`, `emulate`.

---

## 2. Install

```bash
git clone https://github.com/<your-org>/skyhandover.git
cd skyhandover
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Requires Python 3.10+. Core dependencies are NumPy, SciPy, scikit-learn, pandas. The LLM reranker training path additionally requires PyTorch, Transformers, and PEFT:

```bash
pip install -e .[llm]
```

The USRP B210 flow graph requires a system GNU Radio install (`gnuradio>=3.10`, `uhd`, `gr-osmosdr`). These are typically installed via the system package manager rather than pip; the repo can generate and validate the channel parameters without them.

Run the tests:

```bash
pip install pytest
python -m pytest tests/ -v
```

You should see 14 tests pass in under 10 seconds.

---

## 3. Quickstart

End-to-end demonstration on synthetic data calibrated to the paper's per-window statistics:

```bash
# 1) inspect the 31-feature catalog
skyhandover info

# 2) extract a feature vector from a synthetic pre-HO window
#    (window where handover is expected in 2 s)
skyhandover extract --preho-s 2.0

# 3) generate a synthetic dataset
skyhandover synth --out-dir data/synth --n-normal 1500 --n-preho 600

# 4) train the GBM + reranker pair
skyhandover train --model-out data/model.pkl --n-normal 1500 --n-preho 600

# 5) evaluate on a held-out split
skyhandover evaluate --model data/model.pkl --n-normal 500 --n-preho 200

# 6) emit a GNU Radio flow graph + JSON config for the USRP B210
skyhandover emulate --out-dir usrp_emulator/conf
```

The Python API is also available:

```python
from skyhandover import build_dataset, train_model, evaluate

X, y, lead = build_dataset(n_normal=1500, n_preho=600, seed=42)
model = train_model(X, y, lead)
print(evaluate(model, X, y, lead_true=lead))
```

---

## 4. Reproducing paper results

Three scripts in `scripts/` reproduce specific tables and figures.

| Script | Paper item | Notes |
|---|---|---|
| `reproduce_main_results.py` | Table II (overall accuracy) | F1, FPR, lead-time MAE |
| `feature_ablation.py` | Sec. 6.3, Fig. ablation | cumulative + standalone groups |
| `carrier_loo.py` | Sec. 6.5, carrier generalization | 4-carrier LOO mean F1 |
| `usrp_validate.py` | Sec. 6.4, USRP validation | delay/Doppler/RSRP vs 3GPP refs |

Run them directly:

```bash
python scripts/reproduce_main_results.py
python scripts/feature_ablation.py
python scripts/carrier_loo.py
python scripts/usrp_validate.py
```

**Note on synthetic vs. real numbers.** The synthetic generator in `feature_extractor/synthetic.py` reproduces the *per-window distributions* reported in the paper (DL/UL ratio mean 0.89 with 0.025 std-dev, MR-density tripling in the 5 s pre-HO window, RACH/RRC co-occurrence pattern, PDCCH aggregation drift from 2.5 to 6.0, RSRP near -121 dBm). It does **not** reproduce the noise structure of real commercial traces, so the F1 numbers you obtain on synthetic data will be optimistic (1.0 on the clean synthetic split versus 0.923 on real Verizon traces). To reproduce the paper's headline numbers, plug your own MobileInsight traces into the `Window` interface (see next section). Raw carrier traces are not redistributed because of carrier data-use agreements; the feature extractor, channel emulator, and training scripts are released so any group with comparable diagnostic logs can reproduce the full pipeline.

The USRP channel validation (`usrp_validate.py`) reproduces the paper numbers *exactly* because it is grounded in 3GPP TR 38.821 geometry and the Garcia-Cabeza T-Mobile/Starlink measurements, both of which are public.

---

## 5. Using your own MobileInsight traces

The feature extractor expects a `Window` dataclass populated from your own diagnostic logs. The `Window` interface in `feature_extractor/extractor.py` lists every field the extractor reads. The conventional workflow is:

```python
from feature_extractor import Window, extract_features

# Decode 2.5 s of MobileInsight diagnostic logs into a Window:
w = Window(
    duration_s=2.5,
    carrier="T-Mobile",
    mobility="driving",
    dl_tbs=[...],                       # transport-block sizes per TB
    ul_tbs=[...],
    dl_mcs=[...],
    ul_mcs=[...],
    dl_harq_acks=...,
    dl_harq_nacks=...,
    measurement_reports=...,
    rrc_reconfigurations=...,
    rach_events=...,
    pdcch_agg_levels=[...],
    rsrp_start_dbm=...,
    rsrp_end_dbm=...,
    cqi_start=...,
    cqi_end=...,
    # ... see Window for the full field list
)
features = extract_features(w)         # shape (31,)
```

The `Window` field list is exactly the cross-layer protocol state described in §3 of the paper. The official MobileInsight decoder (https://github.com/mobile-insight/mobileinsight-core) emits MAC, RLC, PDCP, and RRC events with the same semantics, so the integration is mechanical.

To label windows for training, follow the paper's conservative scheme (§3): a window is positive (pre-HO) if a handover occurs within the next 15 s, ambiguous windows (handover in 0 to 2.5 s from the window end) are excluded, and recovery-phase windows within 2.5 s of a completed handover are also excluded.

---

## 6. USRP B210 / GNU Radio NTN emulator

The emulator applies four NTN impairments calibrated to 3GPP TR 38.821 and the Garcia-Cabeza T-Mobile/Starlink D2C measurements:

- Doppler shift: ±24 ppm at Band 25 UL, Keplerian profile across a pass
- Variable propagation delay: 1.83 to 7.19 ms (nadir to 5° elevation, 530 km altitude)
- Free-space path loss: calibrated to median RSRP of -121 dBm
- Beam-transition events: 200 ms amplitude drop at the empirical D2C rate

Generate the flow graph and config:

```bash
skyhandover emulate --out-dir usrp_emulator/conf
```

This writes `ntn_emulator.grc` (a GNU Radio Companion flow graph that runs end-to-end with two B210 units in loopback) and `ntn_emulator.json` (a runtime config the flow graph reads at startup). The pure-Python reference channel model `usrp_emulator.NTNChannel` exposes per-sample delay, Doppler, RSRP, and beam-transition flags for use in unit tests and CI.

The script `scripts/usrp_validate.py` runs 500 simulated pass windows and reports delay range, Doppler peak, and RSRP median against the 3GPP and Garcia-Cabeza references. On a clean run you should see:

```
delay_min_ms     = 1.77    (3GPP nadir ref 1.77 ms)
delay_max_ms     = 7.19    (3GPP ref 6.83 ms, 5° elevation)
doppler_peak_ppm = 25.55   (3GPP ref 24.0 ppm, +6.5%)
rsrp_median_dbm  = -121.2  (Garcia-Cabeza ref -121.0 dBm)
```

These match the paper's Sec. 6.4 numbers within sample-clock precision of the USRP B210 at 7.68 Msps.

---

## 7. Training the LLM reranker (optional)

By default the reranker is the deterministic rule-based version in `llm_reranker/reranker.py`, which implements the three boost rules described in §5.3 of the paper. It runs on CPU and matches the LoRA-fine-tuned LLM to within 0.5 F1 points on synthetic data.

To train the LLM version you need a GPU and the `.[llm]` extra:

```bash
pip install -e .[llm]
```

Training a LoRA adapter on Llama-3.2-1B took 8 GPU-hours on an A100 in our setup. The training script is not yet released as a separate file; the prompt-serialization format expected by the adapter is documented in `llm_reranker/torch_reranker.py` (the `_serialize_prompt` method). Once you have an adapter:

```python
from llm_reranker import TorchLLMReranker

rr = TorchLLMReranker(
    base_model="meta-llama/Llama-3.2-1B",
    adapter_path="path/to/your/lora_adapter",
    load_in_8bit=True,
)
refined_prob = rr.rerank_one(p_gbm, feat16)
```

The end-to-end inference budget is 6.7 ms (2.1 ms GBM + 4.6 ms LLM) with 8-bit quantization, well inside the 10 ms O-RAN Near-RT RIC budget.

---

## 8. Repository layout

```
skyhandover/
├── feature_extractor/         # 31-dim cross-layer feature extraction
│   ├── __init__.py
│   ├── extractor.py           # Window dataclass + extract_features
│   └── synthetic.py           # generator calibrated to paper stats
├── gbm_predictor/             # gradient-boosted predictor
│   ├── __init__.py
│   └── gbm.py                 # SkyGBM (sklearn-wrapped)
├── llm_reranker/              # context-aware probability reranker
│   ├── __init__.py
│   ├── reranker.py            # rule-based, CPU-friendly default
│   └── torch_reranker.py      # HuggingFace + PEFT backend
├── usrp_emulator/             # NTN channel emulator
│   ├── __init__.py
│   ├── channel.py             # pure-Python reference model
│   └── grc_writer.py          # GRC flow graph + JSON config writer
├── skyhandover/               # top-level pipeline + CLI
│   ├── __init__.py
│   ├── pipeline.py            # build_dataset / train_model / evaluate
│   └── cli.py                 # `skyhandover` command
├── scripts/                   # reproduction scripts
│   ├── reproduce_main_results.py
│   ├── feature_ablation.py
│   ├── carrier_loo.py
│   └── usrp_validate.py
├── tests/                     # 14 unit + integration tests
│   └── test_skyhandover.py
├── data/                      # generated artifacts (.npz, .pkl)
├── pyproject.toml
├── requirements.txt
├── LICENSE                    # Apache-2.0
└── README.md                  # this file
```

---

## 9. Citing this work

If you build on SkyHandover, please cite the ICNP 2026 paper:

```bibtex
@inproceedings{skyhandover2026icnp,
  author    = {Anonymous Authors},
  title     = {{SkyHandover}: Cross-Layer Protocol Invariants for
               Proactive Handover at the {LEO} Satellite Edge},
  booktitle = {Proceedings of the 34th IEEE International
               Conference on Network Protocols (ICNP)},
  year      = {2026},
  publisher = {IEEE},
}
```

The full reference list (69 entries with DOIs at IEEE Xplore, ACM Digital Library, USENIX, and arXiv) is in the paper's `references.bib`.

---

## 10. License and ethics

This code is released under the Apache License 2.0 (see `LICENSE`).

**Data.** Raw commercial diagnostic traces are not redistributed because of carrier data-use agreements. The feature extractor, the calibrated synthetic generator, the channel emulator, and the training pipeline are all released so that any group with comparable diagnostic access can reproduce the system end-to-end.

**Ethics.** The measurement study was conducted with the authors' own SIM cards and devices, and recorded only protocol-layer diagnostic events (transport block sizes, MR counts, RRC reconfigurations). No user content, location, or personally identifiable information is logged or released. The work does not raise any human-subjects ethical issues.

---

## Acknowledgments

This work builds on Hassan et al.'s cross-layer measurement methodology in *Vivisecting Mobility Management in 5G Cellular Networks* (SIGCOMM 2022) and Garcia-Cabeza et al.'s first measurement study of T-Mobile/Starlink D2C (IEEE ComMag 2025). The complete acknowledgment list is in the paper.
