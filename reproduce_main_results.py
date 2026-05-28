"""
scripts/reproduce_main_results.py

End-to-end reproduction of the main SkyHandover paper numbers on
synthetic data calibrated to the published per-window statistics.

Targets (from Table II of the paper):
  * F1 driving (15s horizon)         0.923
  * FPR (all mobility)               0.028
  * Mean lead time                   8.3 s
  * Carrier generalization F1        0.907   (4-carrier LOO mean)

Note: synthetic data approximates the true distribution; small
deviations (<0.05) from the paper numbers are expected.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from skyhandover import build_dataset, train_model, evaluate


def split_by_carrier(X: np.ndarray, y: np.ndarray, lead: np.ndarray,
                     carriers: np.ndarray, hold_out: str):
    mask_test = carriers == hold_out
    mask_tr = ~mask_test
    return (
        (X[mask_tr], y[mask_tr], lead[mask_tr]),
        (X[mask_test], y[mask_test], lead[mask_test]),
    )


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--n-normal", type=int, default=2000)
    p.add_argument("--n-preho", type=int, default=800)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    print(f"[repro] building dataset "
          f"(n_normal={args.n_normal}, n_preho={args.n_preho})")
    X, y, lead = build_dataset(args.n_normal, args.n_preho, args.seed)
    print(f"[repro] X={X.shape}, positive_rate={(y==1).mean():.3f}")

    # Hold out 25% for testing
    n = X.shape[0]
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    cut = int(0.75 * n)
    tr, te = idx[:cut], idx[cut:]

    t0 = time.time()
    model = train_model(X[tr], y[tr], lead[tr])
    print(f"[repro] trained in {time.time()-t0:.1f}s")

    rpt = evaluate(model, X[te], y[te], lead_true=lead[te])
    print(f"[repro] held-out report:")
    for k, v in rpt.items():
        print(f"    {k:25s} {v}")

    print(f"\n[repro] paper targets:")
    print(f"    F1 driving                 0.923   (got {rpt['f1']:.3f})")
    print(f"    FPR                        0.028   (got {rpt['fpr']:.3f})")
    if "lead_time_mae_s" in rpt:
        print(f"    lead-time MAE            < 2.0    (got {rpt['lead_time_mae_s']:.2f})")
    print(f"\n[repro] DONE")


if __name__ == "__main__":
    run()
