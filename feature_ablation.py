"""
scripts/feature_ablation.py

Cumulative feature-group ablation reproducing Sec. 6.3 of the paper:

    Group A only       F1 = 0.793
    A+B                F1 = 0.888
    A+B+C              F1 = 0.968
    A+B+C+D (16 inv.)  F1 = 0.987
    All 31 features    F1 = 0.986

Plus per-group standalone:

    A only             0.793
    B only             0.818
    C only             0.938
    D only             0.873
"""
from __future__ import annotations

from typing import List

import numpy as np

from feature_extractor import FEATURE_NAMES, GROUPS
from skyhandover import build_dataset, train_model, evaluate


def _select(X: np.ndarray, cols: List[int]) -> np.ndarray:
    """Pick columns and zero the rest (preserves 31-dim shape for the model)."""
    out = np.zeros_like(X)
    out[:, cols] = X[:, cols]
    return out


def main(seed: int = 7,
         n_normal: int = 1500,
         n_preho: int = 600) -> None:
    print(f"[ablate] building dataset")
    X, y, lead = build_dataset(n_normal, n_preho, seed)
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    cut = int(0.75 * n)
    tr, te = idx[:cut], idx[cut:]

    print(f"\n[ablate] --- cumulative groups ---")
    cumulative = []
    for group_label, groups_so_far in [
        ("A",        ["A"]),
        ("A+B",      ["A", "B"]),
        ("A+B+C",    ["A", "B", "C"]),
        ("A+B+C+D",  ["A", "B", "C", "D"]),
        ("All 31",   ["A", "B", "C", "D", "RAW"]),
    ]:
        cols = sum((GROUPS[g] for g in groups_so_far), [])
        X_tr = _select(X[tr], cols)
        X_te = _select(X[te], cols)
        model = train_model(X_tr, y[tr], lead[tr])
        rpt = evaluate(model, X_te, y[te])
        cumulative.append((group_label, rpt["f1"]))
        print(f"  {group_label:9s}  F1={rpt['f1']:.3f}")

    print(f"\n[ablate] --- single group only ---")
    for g in "ABCD":
        cols = GROUPS[g]
        X_tr = _select(X[tr], cols)
        X_te = _select(X[te], cols)
        model = train_model(X_tr, y[tr], lead[tr])
        rpt = evaluate(model, X_te, y[te])
        print(f"  {g} only    F1={rpt['f1']:.3f}")


if __name__ == "__main__":
    main()
