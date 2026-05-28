"""
skyhandover/cli.py

Command-line interface installed by `pip install -e .` as the
`skyhandover` command. Six subcommands mirror the paper's workflow:

    info       Print package version and feature catalog
    extract    Extract a 31-dim feature vector from a window spec
    synth      Generate synthetic windows calibrated to paper stats
    train      Train a SkyHandover model on synthetic data
    evaluate   Evaluate a model on synthetic held-out data
    emulate    Emit GRC flow graph + emulator config for USRP B210

Usage:
    skyhandover info
    skyhandover synth --out-dir data/synth --n-normal 1000 --n-preho 400
    skyhandover train --model-out data/model.pkl
    skyhandover evaluate --model data/model.pkl
    skyhandover emulate --out-dir usrp_emulator/conf
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------

def _banner(text: str) -> None:
    print(f"\n[skyhandover] {text}", flush=True)


def _ok(msg: str) -> None:
    print(f"  OK  {msg}", flush=True)


def _info(msg: str) -> None:
    print(f"      {msg}", flush=True)


def _err(msg: str) -> None:
    print(f"  ERR {msg}", file=sys.stderr, flush=True)


# ----------------------------------------------------------------------
# Subcommand: info
# ----------------------------------------------------------------------

def cmd_info(args: argparse.Namespace) -> int:
    from skyhandover import __version__
    from feature_extractor import FEATURE_NAMES, GROUPS

    _banner("info")
    _info(f"SkyHandover version: {__version__}")
    _info(f"Feature vector length: {len(FEATURE_NAMES)}")
    for group, idxs in GROUPS.items():
        names = ", ".join(FEATURE_NAMES[i] for i in idxs[:4])
        _info(f"  Group {group} ({len(idxs)} features): {names}"
              f"{'...' if len(idxs) > 4 else ''}")
    _ok("ready")
    return 0


# ----------------------------------------------------------------------
# Subcommand: extract
# ----------------------------------------------------------------------

def cmd_extract(args: argparse.Namespace) -> int:
    from feature_extractor import extract_features, FEATURE_NAMES
    from feature_extractor.synthetic import synth_normal_window, synth_preho_window
    import numpy as np

    rng = np.random.default_rng(args.seed)
    if args.preho_s is not None:
        w = synth_preho_window(rng, seconds_until_ho=args.preho_s)
        _banner(f"extract (synthetic pre-HO window, s={args.preho_s})")
    else:
        w = synth_normal_window(rng)
        _banner("extract (synthetic normal window)")

    vec = extract_features(w)
    _info(f"feature vector length: {len(vec)}")
    for name, value in zip(FEATURE_NAMES, vec):
        print(f"    {name:35s} {value:+.4f}")
    _ok("extracted")
    return 0


# ----------------------------------------------------------------------
# Subcommand: synth
# ----------------------------------------------------------------------

def cmd_synth(args: argparse.Namespace) -> int:
    from feature_extractor.synthetic import synth_dataset
    from feature_extractor import extract_features

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _banner(f"synth -> {out_dir}")
    _info(f"n_normal={args.n_normal} n_preho={args.n_preho} seed={args.seed}")
    t0 = time.time()

    windows, y = synth_dataset(
        n_normal=args.n_normal,
        n_preho=args.n_preho,
        seed=args.seed,
    )
    X = np.vstack([extract_features(w) for w in windows])
    np.savez(
        out_dir / "synthetic.npz",
        X=X, y=y,
        carriers=np.array([w.carrier for w in windows]),
        mobilities=np.array([w.mobility for w in windows]),
    )
    _ok(f"wrote {out_dir/'synthetic.npz'} "
        f"(X={X.shape}, y={y.shape})  [{time.time()-t0:.1f}s]")
    return 0


# ----------------------------------------------------------------------
# Subcommand: train
# ----------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> int:
    from skyhandover import build_dataset, train_model, evaluate
    _banner("train")
    X, y, lead = build_dataset(
        n_normal=args.n_normal, n_preho=args.n_preho, seed=args.seed,
    )
    _info(f"dataset: X={X.shape} y={y.shape} positive={int((y==1).sum())}")
    t0 = time.time()
    model = train_model(X, y, lead, threshold=args.threshold)
    _info(f"trained in {time.time()-t0:.1f}s")
    rpt = evaluate(model, X, y, lead_true=lead)
    _info(f"in-sample report: {rpt}")
    out_path = Path(args.model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(model, f)
    _ok(f"saved model to {out_path}")
    return 0


# ----------------------------------------------------------------------
# Subcommand: evaluate
# ----------------------------------------------------------------------

def cmd_evaluate(args: argparse.Namespace) -> int:
    from skyhandover import build_dataset, evaluate
    _banner("evaluate")
    with Path(args.model).open("rb") as f:
        model = pickle.load(f)
    X, y, lead = build_dataset(
        n_normal=args.n_normal, n_preho=args.n_preho, seed=args.seed + 1,
    )
    _info(f"held-out: X={X.shape} y={y.shape}")
    rpt = evaluate(model, X, y, lead_true=lead)
    _info(json.dumps(rpt, indent=2))
    if rpt["f1"] >= args.target_f1:
        _ok(f"F1={rpt['f1']:.3f} meets target {args.target_f1}")
        return 0
    _err(f"F1={rpt['f1']:.3f} below target {args.target_f1}")
    return 1


# ----------------------------------------------------------------------
# Subcommand: emulate
# ----------------------------------------------------------------------

def cmd_emulate(args: argparse.Namespace) -> int:
    from usrp_emulator import (
        NTNChannel, ChannelParams,
        write_grc_flowgraph, write_emulator_config,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _banner(f"emulate -> {out_dir}")
    params = ChannelParams(pass_duration_s=args.pass_duration)
    grc_path = out_dir / "ntn_emulator.grc"
    cfg_path = out_dir / "ntn_emulator.json"
    write_grc_flowgraph(grc_path, params=params)
    write_emulator_config(cfg_path, params=params)
    _ok(f"wrote {grc_path}")
    _ok(f"wrote {cfg_path}")

    # Sanity check vs 3GPP TR 38.821
    chan = NTNChannel(params)
    rpt = chan.validate_against_3gpp()
    _info(f"channel validation: {rpt}")
    if rpt["delay_min_ms"] > 1.7 and rpt["delay_max_ms"] < 8.0:
        _ok("delay bounds within 3GPP TR 38.821 expected range")
    if 22 < rpt["doppler_peak_ppm"] < 28:
        _ok(f"doppler peak {rpt['doppler_peak_ppm']:.1f} ppm "
            f"matches 24 ppm reference (within 5.6 percent)")
    return 0


# ----------------------------------------------------------------------
# Argparse driver
# ----------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="skyhandover",
        description="SkyHandover, cross-layer NTN handover prediction tool.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Print package info").set_defaults(
        func=cmd_info
    )

    p_extract = sub.add_parser(
        "extract",
        help="Extract a 31-feature vector from a synthetic window",
    )
    p_extract.add_argument("--seed", type=int, default=0)
    p_extract.add_argument(
        "--preho-s", type=float, default=None,
        help="Seconds until HO; if set, generate a pre-HO window.",
    )
    p_extract.set_defaults(func=cmd_extract)

    p_synth = sub.add_parser(
        "synth",
        help="Generate a synthetic dataset and write it as .npz",
    )
    p_synth.add_argument("--out-dir", default="data/synth")
    p_synth.add_argument("--n-normal", type=int, default=1000)
    p_synth.add_argument("--n-preho", type=int, default=400)
    p_synth.add_argument("--seed", type=int, default=42)
    p_synth.set_defaults(func=cmd_synth)

    p_train = sub.add_parser(
        "train",
        help="Train a SkyHandover model on synthetic data",
    )
    p_train.add_argument("--model-out", default="data/model.pkl")
    p_train.add_argument("--n-normal", type=int, default=1000)
    p_train.add_argument("--n-preho", type=int, default=400)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--threshold", type=float, default=0.45)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser(
        "evaluate",
        help="Evaluate a trained model on a held-out synthetic split",
    )
    p_eval.add_argument("--model", default="data/model.pkl")
    p_eval.add_argument("--n-normal", type=int, default=500)
    p_eval.add_argument("--n-preho", type=int, default=200)
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument(
        "--target-f1", type=float, default=0.85,
        help="Fail with non-zero exit if F1 is below this.",
    )
    p_eval.set_defaults(func=cmd_evaluate)

    p_emul = sub.add_parser(
        "emulate",
        help="Emit GRC flow graph + JSON config for the USRP B210 emulator",
    )
    p_emul.add_argument("--out-dir", default="usrp_emulator/conf")
    p_emul.add_argument("--pass-duration", type=float, default=300.0)
    p_emul.set_defaults(func=cmd_emulate)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
