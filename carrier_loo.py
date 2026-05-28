"""
scripts/carrier_loo.py

Leave-one-carrier-out cross-validation reproducing the carrier
generalization experiment in Section 6.5 of the paper.

Paper target:
    F1 ranges from 0.897 (Verizon held out) to 0.921 (Sprint held out)
    mean 0.907 across four splits.
"""
from __future__ import annotations

import numpy as np

from feature_extractor import extract_features
from feature_extractor.synthetic import synth_dataset
from skyhandover.pipeline import train_model, evaluate


CARRIERS = ("T-Mobile", "AT&T", "Sprint", "Verizon")


def main(seed: int = 42, n_per_carrier_normal: int = 600,
         n_per_carrier_preho: int = 240) -> None:
    print(f"[loo] generating per-carrier windows seed={seed}")
    windows_all, y_all, carriers_all = [], [], []
    for c in CARRIERS:
        # Force the generator to one carrier by post-filtering
        ws, ys = synth_dataset(
            n_normal=n_per_carrier_normal * 4,
            n_preho=n_per_carrier_preho * 4,
            seed=seed + hash(c) % 1000,
            carriers=(c,),
        )
        windows_all.extend(ws)
        y_all.extend(ys)
        carriers_all.extend([c] * len(ws))
    X = np.vstack([extract_features(w) for w in windows_all])
    y = np.array(y_all, dtype=np.int32)
    carriers = np.array(carriers_all)
    # quick lead-time proxy from feature index 0
    lead = np.where(y == 1,
                    np.clip(15.0 * (X[:, 0] - 0.63) / (0.89 - 0.63), 0.0, 15.0),
                    15.0)

    results = {}
    for held in CARRIERS:
        mask_test = carriers == held
        mask_train = ~mask_test
        model = train_model(X[mask_train], y[mask_train], lead[mask_train])
        rpt = evaluate(model, X[mask_test], y[mask_test], lead_true=lead[mask_test])
        results[held] = rpt
        print(f"[loo] held-out={held:9s} -> "
              f"F1={rpt['f1']:.3f}  prec={rpt['precision']:.3f}  "
              f"rec={rpt['recall']:.3f}  fpr={rpt['fpr']:.3f}")
    f1_mean = float(np.mean([r["f1"] for r in results.values()]))
    print(f"\n[loo] 4-carrier LOO mean F1 = {f1_mean:.3f}")
    print(f"[loo] paper reports 0.907 across the four splits")


if __name__ == "__main__":
    main()
