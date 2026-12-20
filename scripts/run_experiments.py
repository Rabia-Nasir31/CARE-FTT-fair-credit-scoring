"""Main benchmark: all models x seeds on one dataset + counterfactual recourse audit.

Usage:
    python scripts/run_experiments.py --dataset german --seeds 0 1 2 3 4
    python scripts/run_experiments.py --dataset adult  --seeds 0 1 2

Writes results/<dataset>/{metrics_raw.csv, recourse_raw.csv, artifacts_seed0.pkl}
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fairctt import counterfactual as cfm  # noqa: E402
from fairctt.data import load_dataset  # noqa: E402
from fairctt.fairness import all_metrics, best_threshold, flip_sensitive  # noqa: E402
from fairctt.models import baselines_sk as sk  # noqa: E402
from fairctt.models.baselines_nn import MLP, ResNet, TabMWrapper  # noqa: E402
from fairctt.models.ft_transformer import FTTransformer  # noqa: E402
from fairctt.train import TrainConfig, predict, train_model  # noqa: E402

warnings.filterwarnings("ignore")

HP = {  # fixed a-priori hyper-parameters (no per-model tuning, see README)
    "german": dict(bs=256, lr=1e-4, max_epochs=200, patience=16, tabnet_epochs=200, cf_max=300),
    "adult": dict(bs=1024, lr=5e-4, max_epochs=20, patience=5, tabnet_epochs=50, cf_max=1000),
    "taiwan": dict(bs=1024, lr=5e-4, max_epochs=40, patience=6, tabnet_epochs=50, cf_max=300),
}
LAMBDA_FAIR, LAMBDA_CF, SELECT_W = 0.3, 0.3, 0.2
# chosen on the validation splits of seeds 0-2 (results/german/lambda_tuning_val.csv): among settings with
# val AUC within 0.01 of plain CF-FTT the smallest validation recourse gap was lambda_rec=0.03, lambda_att=0.
# The attention term therefore is NOT part of CARE-FTT; it is evaluated as an add-on ("CARE + Attn-CF").
LAMBDA_ATT, LAMBDA_REC, SELECT_REC = 1.0, 0.03, 0.2
OURS = "CARE-FTT (ours)"
CFFTT = "CF-FTT (EO+CF)"


def neural_specs(d, hp, seed):
    n, cards = len(d.num_cols), d.cat_cardinalities
    base = dict(lr=hp["lr"], batch_size=hp["bs"], max_epochs=hp["max_epochs"], patience=hp["patience"], seed=seed)
    return {
        "MLP": (lambda: MLP(n, cards), TrainConfig(**base)),
        "ResNet": (lambda: ResNet(n, cards), TrainConfig(**base)),
        "TabM": (lambda: TabMWrapper(n, cards), TrainConfig(**{**base, "lr": max(hp["lr"], 1e-3)})),
        "FT-Transformer": (lambda: FTTransformer(n, cards), TrainConfig(**base)),
        "FT-T + DP reg": (lambda: FTTransformer(n, cards),
                          TrainConfig(**base, fair="dp", lambda_fair=LAMBDA_FAIR, select_fair_weight=SELECT_W)),
        "FT-T + EO reg": (lambda: FTTransformer(n, cards),
                          TrainConfig(**base, fair="eo", lambda_fair=LAMBDA_FAIR, select_fair_weight=SELECT_W)),
        "FT-T + CF-consistency only": (lambda: FTTransformer(n, cards),
                                       TrainConfig(**base, lambda_cf=LAMBDA_CF)),
        CFFTT: (lambda: FTTransformer(n, cards),
                TrainConfig(**base, fair="eo", lambda_fair=LAMBDA_FAIR, lambda_cf=LAMBDA_CF,
                            select_fair_weight=SELECT_W)),
        # ---- novel components and ablations
        "FT-T + Attn-CF only": (lambda: FTTransformer(n, cards), TrainConfig(**base, lambda_att=LAMBDA_ATT)),
        "FT-T + Recourse-parity only": (lambda: FTTransformer(n, cards),
                                        TrainConfig(**base, lambda_rec=LAMBDA_REC, select_rec_weight=SELECT_REC)),
        "CARE w/o EO": (lambda: FTTransformer(n, cards),
                        TrainConfig(**base, lambda_cf=LAMBDA_CF, lambda_rec=LAMBDA_REC, select_rec_weight=SELECT_REC)),
        "CARE w/o CF": (lambda: FTTransformer(n, cards),
                        TrainConfig(**base, fair="eo", lambda_fair=LAMBDA_FAIR, lambda_rec=LAMBDA_REC,
                                    select_fair_weight=SELECT_W, select_rec_weight=SELECT_REC)),
        "CARE + Attn-CF": (lambda: FTTransformer(n, cards),
                           TrainConfig(**base, fair="eo", lambda_fair=LAMBDA_FAIR, lambda_cf=LAMBDA_CF,
                                       lambda_att=LAMBDA_ATT, lambda_rec=LAMBDA_REC, select_fair_weight=SELECT_W,
                                       select_rec_weight=SELECT_REC)),
        OURS: (lambda: FTTransformer(n, cards),
               TrainConfig(**base, fair="eo", lambda_fair=LAMBDA_FAIR, lambda_cf=LAMBDA_CF,
                           lambda_rec=LAMBDA_REC, select_fair_weight=SELECT_W, select_rec_weight=SELECT_REC)),
    }


SK_SPECS = {
    "Logistic Regression": lambda d, s: sk.LogReg(d, s),
    "LogReg + Reweighing": lambda d, s: sk.LogReg(d, s, reweigh=True),
    "Fairlearn ExpGrad (EO)": lambda d, s: sk.FairlearnEG(d, s),
    "XGBoost": lambda d, s: sk.XGB(d, s),
    "XGBoost + Reweighing": lambda d, s: sk.XGB(d, s, reweigh=True),
    "LightGBM": lambda d, s: sk.LGBM(d, s),
    "CatBoost": lambda d, s: sk.CatBoost(d, s),
    "TabNet": lambda d, s: sk.TabNetModel(d, s),
}
CF_MODELS = ["FT-Transformer", "FT-T + EO reg", "FT-T + Attn-CF only", CFFTT, "FT-T + Recourse-parity only",
             "CARE w/o EO", "CARE w/o CF", "CARE + Attn-CF", OURS]
ROBUST_MODELS = ["FT-Transformer", CFFTT, OURS]


def _proxy_corr(model, d, Xn, Xc, cost, valid):
    """Spearman correlation between the first-order recourse-cost proxy used in training and the cost of
    the counterfactual actually found by the optimiser (checks that the training signal is meaningful)."""
    from scipy.stats import spearmanr
    from fairctt.recourse_loss import recourse_cost_proxy
    num_mut = torch.tensor([c not in d.immutable for c in d.num_cols], dtype=torch.float32)
    cat_mut = [c not in d.immutable for c in d.cat_cols]
    tr = d.splits["train"]
    br = d.y[tr].mean()
    model.eval()
    _, pc, _ = recourse_cost_proxy(model, torch.as_tensor(Xn), torch.as_tensor(Xc), d.cat_cardinalities, num_mut,
                                   cat_mut, float(np.log(br / (1 - br))))
    pc = pc.detach().numpy()
    return float(spearmanr(pc[valid], cost[valid]).statistic) if valid.sum() > 3 else np.nan


def run_seed(name, seed, out_dir, only=None, tag="", robustness=False):
    d = load_dataset(name, seed)
    hp = HP[name]
    torch.manual_seed(seed)
    va, te = d.splits["val"], d.splits["test"]
    Xn, Xc, y, a = d.subset(te)
    sidx = d.sensitive_index
    priv = list(d.cat_categories[sidx]).index(d.sensitive_privileged)
    flip = lambda xc: flip_sensitive(torch.as_tensor(xc), sidx, priv, 1 - priv).numpy()  # noqa: E731
    Xc_flip = flip(Xc)
    rows, rec_rows, art = [], [], {"probs": {}, "history": {}, "y": y, "a": a}

    def record(model_name, p_val, p_test, p_flip, secs, family):
        thr = best_threshold(d.y[va], p_val)
        m = all_metrics(y, p_test, a, p_flip, thr=thr)
        m.update(model=model_name, seed=seed, threshold=thr, train_sec=secs, family=family)
        rows.append(m)
        art["probs"][model_name] = (p_test, thr)
        print(f"[{name} s{seed}] {model_name:28s} auc {m['auc']:.4f} bal_acc {m['bal_acc']:.4f} "
              f"dp {m['dp_diff']:.3f} eo {m['eo_diff']:.3f} flip {m['cf_flip_rate']:.3f} ({secs:.0f}s)", flush=True)
        return thr

    for mname, make in SK_SPECS.items():
        if only and mname not in only:
            continue
        if mname == "TabNet":
            make = lambda dd, s: sk.TabNetModel(dd, s, hp["tabnet_epochs"], 20 if len(dd.y) < 5000 else 8)  # noqa: E731
        t0 = time.time()
        mdl = make(d, seed).fit()
        family = "fair baseline" if ("Reweigh" in mname or "Fairlearn" in mname) else (
            "linear" if "Logistic" in mname else ("deep" if mname == "TabNet" else "GBDT"))
        record(mname, mdl.predict_proba(d.X_num[va], d.X_cat[va]), mdl.predict_proba(Xn, Xc),
               mdl.predict_proba(Xn, Xc_flip), time.time() - t0, family)

    for mname, (build, cfg) in neural_specs(d, hp, seed).items():
        if only and mname not in only:
            continue
        torch.manual_seed(seed)
        model, hist, secs = train_model(build(), d, cfg)
        fam = "ours" if mname == OURS else "ablation" if mname.startswith("CARE w/o") else ("fair deep" if "reg" in mname or "CF-cons" in mname else "deep")
        thr = record(mname, predict(model, d.X_num[va], d.X_cat[va]), predict(model, Xn, Xc),
                     predict(model, Xn, Xc_flip), secs, fam)
        art["history"][mname] = hist
        if mname in CF_MODELS:
            p = predict(model, Xn, Xc)
            rej = np.where(p < thr)[0]
            rng = np.random.default_rng(seed)
            if len(rej) > hp["cf_max"]:
                rej = np.sort(rng.choice(rej, hp["cf_max"], replace=False))
            for constrained in (True, False):
                t0 = time.time()
                cn, cc, v = cfm.generate(model, d, Xn[rej], Xc[rej],
                                         cfm.CFConfig(respect_constraints=constrained), threshold=thr)
                out, cost, freq = cfm.evaluate(d, Xn[rej], Xc[rej], cn, cc, v, a[rej])
                if constrained:
                    out["proxy_spearman"] = _proxy_corr(model, d, Xn[rej], Xc[rej], cost, v)
                out.update(model=mname, seed=seed, constrained=constrained, cf_sec=time.time() - t0)
                if constrained and robustness and mname in ROBUST_MODELS:
                    # recourse robustness: is the advice still valid after the bank retrains the same
                    # model specification with a different random seed? (model multiplicity)
                    torch.manual_seed(seed + 1000)
                    cfg2 = TrainConfig(**{**cfg.__dict__, "seed": seed + 1000})
                    model2, _, _ = train_model(build(), d, cfg2)
                    thr2 = best_threshold(d.y[va], predict(model2, d.X_num[va], d.X_cat[va]))
                    p2 = predict(model2, cn[v], cc[v]) if v.any() else np.array([])
                    out["robust_validity_retrain"] = float((p2 >= thr2).mean()) if v.any() else np.nan
                    print(f"    recourse still valid after retraining: {out['robust_validity_retrain']:.3f}", flush=True)
                rec_rows.append(out)
                print(f"    CF {'constrained' if constrained else 'UNconstrained'}: validity {out['validity']:.3f} "
                      f"changes {out['sparsity_mean_features_changed']:.2f} immut.viol {out['immutable_violation_rate']:.3f} "
                      f"cost gap {out['recourse_cost_gap']:.3f}", flush=True)
                if constrained:
                    art.setdefault("cf", {})[mname] = dict(
                        cost=cost, valid=v, a=a[rej], freq=freq,
                        examples=[(int(te[rej[i]]), float(p[rej[i]]), cfm.describe_change(d, Xn[rej[i]], Xc[rej[i]], cn[i], cc[i]))
                                  for i in range(min(15, len(rej)))])
        if mname in ("FT-Transformer", OURS):
            with torch.no_grad():
                _, att = model(torch.as_tensor(Xn), torch.as_tensor(Xc), return_attention=True)
            art.setdefault("attention", {})[mname] = att.mean((0, 1)).numpy()
    art["feature_names"] = d.num_cols + d.cat_cols

    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"metrics_seed{seed}{tag}.csv"), index=False)
    pd.DataFrame(rec_rows).to_csv(os.path.join(out_dir, f"recourse_seed{seed}{tag}.csv"), index=False)
    with open(os.path.join(out_dir, f"artifacts_seed{seed}{tag}.pkl"), "wb") as f:
        pickle.dump(art, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="german", choices=list(HP))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="run only these model names")
    ap.add_argument("--tag", default="", help="suffix for output files (to add models to an existing run)")
    ap.add_argument("--robustness", action="store_true", help="also measure recourse validity after retraining")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", args.dataset)
    for s in args.seeds:
        run_seed(args.dataset, s, out, args.only, args.tag, args.robustness)
    print(json.dumps({"done": args.dataset, "seeds": args.seeds}))
