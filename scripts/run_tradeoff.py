"""Accuracy-fairness trade-off: sweep the regularisation strength of CF-FTT.

    python scripts/run_tradeoff.py --dataset german --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fairctt.data import load_dataset  # noqa: E402
from fairctt.fairness import all_metrics, best_threshold, flip_sensitive  # noqa: E402
from fairctt.models.ft_transformer import FTTransformer  # noqa: E402
from fairctt.train import TrainConfig, predict, train_model  # noqa: E402
from run_experiments import HP, SELECT_W  # noqa: E402

warnings.filterwarnings("ignore")
LAMBDAS = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="german")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--lambdas", type=float, nargs="+", default=LAMBDAS,
                    help="λ=0 and λ=0.3 equal FT-Transformer / CF-FTT in run_experiments and can be skipped")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    hp = HP[args.dataset]
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", args.dataset)
    os.makedirs(out, exist_ok=True)
    rows = []
    for seed in args.seeds:
        d = load_dataset(args.dataset, seed)
        va, te = d.splits["val"], d.splits["test"]
        Xn, Xc, y, a = d.subset(te)
        sidx = d.sensitive_index
        priv = list(d.cat_categories[sidx]).index(d.sensitive_privileged)
        Xc_flip = flip_sensitive(torch.as_tensor(Xc), sidx, priv, 1 - priv).numpy()
        for lam in args.lambdas:
            torch.manual_seed(seed)
            cfg = TrainConfig(lr=hp["lr"], batch_size=hp["bs"], max_epochs=hp["max_epochs"], patience=hp["patience"],
                              seed=seed, fair="eo", lambda_fair=lam, lambda_cf=lam,
                              select_fair_weight=SELECT_W if lam > 0 else 0.0)
            model, _, secs = train_model(FTTransformer(len(d.num_cols), d.cat_cardinalities), d, cfg)
            thr = best_threshold(d.y[va], predict(model, d.X_num[va], d.X_cat[va]))
            m = all_metrics(y, predict(model, Xn, Xc), a, predict(model, Xn, Xc_flip), thr=thr)
            m.update(seed=seed, lam=lam, train_sec=secs)
            rows.append(m)
            print(f"[{args.dataset} s{seed}] lambda={lam:<5} auc {m['auc']:.4f} bal_acc {m['bal_acc']:.4f} "
                  f"eo {m['eo_diff']:.3f} dp {m['dp_diff']:.3f} flip {m['cf_flip_rate']:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(out, f"tradeoff_{'_'.join(map(str, args.seeds))}.csv"), index=False)
