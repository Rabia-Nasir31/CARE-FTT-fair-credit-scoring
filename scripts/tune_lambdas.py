"""Pick the CARE-FTT regularisation weights on the *validation* split of seed 0 only
(test data is never touched), averaged over the validation splits of seeds 0-2. Selection rule: among settings whose validation AUC is within
0.01 of the plain FT-Transformer, take the one with the smallest validation recourse gap
measured with the real counterfactual generator.

    python scripts/tune_lambdas.py --dataset german
"""
import argparse
import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fairctt import counterfactual as cfm  # noqa: E402
from fairctt.data import load_dataset  # noqa: E402
from fairctt.fairness import all_metrics, best_threshold, flip_sensitive  # noqa: E402
from fairctt.models.ft_transformer import FTTransformer  # noqa: E402
from fairctt.train import TrainConfig, predict, train_model  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_experiments import HP  # noqa: E402

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="german")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rec", type=float, nargs="+", default=[0.0, 0.1, 0.3, 1.0])
    ap.add_argument("--att", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    hp = HP[args.dataset]
    d = load_dataset(args.dataset, args.seed)
    va = d.splits["val"]
    Xn, Xc, y, a = d.subset(va)
    sidx = d.sensitive_index
    priv = list(d.cat_categories[sidx]).index(d.sensitive_privileged)
    Xcf = flip_sensitive(torch.as_tensor(Xc), sidx, priv, 1 - priv).numpy()
    rows = []
    for lr_, la in itertools.product(args.rec, args.att):
        torch.manual_seed(args.seed)
        cfg = TrainConfig(lr=hp["lr"], batch_size=hp["bs"], max_epochs=hp["max_epochs"], patience=hp["patience"],
                          seed=args.seed, fair="eo", lambda_fair=0.3, lambda_cf=0.3, lambda_att=la, lambda_rec=lr_,
                          select_fair_weight=0.2, select_rec_weight=0.2 if lr_ > 0 else 0.0)
        model, hist, secs = train_model(FTTransformer(len(d.num_cols), d.cat_cardinalities), d, cfg)
        p = predict(model, Xn, Xc)
        thr = best_threshold(y, p)
        m = all_metrics(y, p, a, predict(model, Xn, Xcf), thr=thr)
        rej = np.where(p < thr)[0][:hp["cf_max"]]
        cn, cc, v = cfm.generate(model, d, Xn[rej], Xc[rej], threshold=thr)
        r, _, _ = cfm.evaluate(d, Xn[rej], Xc[rej], cn, cc, v, a[rej])
        row = dict(lambda_rec=lr_, lambda_att=la, val_auc=m["auc"], val_eo=m["eo_diff"], val_flip=m["cf_flip_rate"],
                   val_rec_gap=r["recourse_cost_gap"], val_rec_gap_signed=r["recourse_gap_signed"], seed=args.seed, val_validity=r["validity"], epochs=len(hist), sec=secs)
        rows.append(row)
        print(row, flush=True)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", args.dataset)
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, f"lambda_tuning_val_seed{args.seed}.csv"), index=False)
