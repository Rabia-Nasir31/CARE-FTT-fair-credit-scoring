"""Side-by-side comparison with the base paper

    Qi Xin (2026). "Explainable and Fair Credit Risk Scoring with Counterfactual Explanations:
    A Reproducible Evaluation on the German Credit Dataset (HELOC-Motivated)". J-INTECH.

Their protocol (from the paper's abstract), reproduced here:
  * German Credit, 600 / 200 / 200 train / validation / test split,
  * decision threshold chosen on validation to maximise F1 for *bad-risk* detection,
  * models LR, DT, RF, XGBoost, LightGBM (+ LightGBM with reweighing),
  * fairness by a sex attribute derived from `personal_status`:
      approval-rate difference (female minus male) and equalised-odds gap,
  * recourse for rejected applicants: share with a feasible action-constrained
    counterfactual, and its mean cost (standardised numeric change + categorical steps).

Their single split seed is not published, so we repeat the protocol on 10 random splits
and report mean ± std. We add our deep models (FT-Transformer, TabM, CF-FTT).

    python scripts/run_basepaper_protocol.py --seeds 0 1 2 3 4 5 6 7 8 9
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fairctt import counterfactual as cfm  # noqa: E402
from fairctt.data import load_dataset  # noqa: E402
from fairctt.fairness import all_metrics  # noqa: E402
from fairctt.models import baselines_sk as sk  # noqa: E402
from fairctt.models.baselines_nn import TabMWrapper  # noqa: E402
from fairctt.models.ft_transformer import FTTransformer  # noqa: E402
from fairctt.train import TrainConfig, predict, train_model  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_experiments import LAMBDA_ATT as LA, LAMBDA_CF as LC, LAMBDA_FAIR as LF  # noqa: E402
from run_experiments import LAMBDA_REC as LR, SELECT_REC as SR, SELECT_W as SW  # noqa: E402

warnings.filterwarnings("ignore")

# numbers reported in the base paper (single split; LGBM AUC also over 5 retraining seeds)
REPORTED = {
    "Logistic Regression": {"auc": 0.7888},
    "LightGBM": {"acc": 0.6550, "dp_signed": -0.0846, "eo_diff": 0.1000, "auc_5seeds": "0.7742 ± 0.0022"},
    "LightGBM + Reweighing": {"auc": 0.7804, "dp_signed": -0.0642},
    "LightGBM + EOpp thresholding": {"eo_diff": 0.0750},
    "Random Forest": {"ece": 0.0473},
    "_recourse": {"feasible_rate": 0.7864, "mean_cost": 1.5298},
}


class DT(sk._Base):
    def fit(self):
        X, y, a, w = self._train()
        self.m = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=self.seed).fit(X, y)
        return self

    def predict_proba(self, Xn, Xc):
        return self.m.predict_proba(self.X(Xn, Xc))[:, 1]


class RF(sk._Base):
    def fit(self):
        X, y, a, w = self._train()
        self.m = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, random_state=self.seed,
                                        n_jobs=1).fit(X, y)
        return self

    def predict_proba(self, Xn, Xc):
        return self.m.predict_proba(self.X(Xn, Xc))[:, 1]


def f1_bad_threshold(y, p_good):
    """Threshold on P(good) such that 'reject' (= flag as bad risk) maximises F1 for the bad class."""
    cands = np.unique(np.quantile(p_good, np.linspace(0.01, 0.99, 99)))
    return float(max(cands, key=lambda t: f1_score(1 - y, (p_good < t).astype(int))))


def main(seeds, threads, only=None, tag=""):
    torch.set_num_threads(threads)
    rows, rec_rows = [], []
    for seed in seeds:
        d = load_dataset("german", seed, test_size=0.2, val_size=0.2)   # 600 / 200 / 200
        va, te = d.splits["val"], d.splits["test"]
        Xn, Xc, y, a = d.subset(te)
        sidx = d.sensitive_index
        priv = list(d.cat_categories[sidx]).index(d.sensitive_privileged)
        from fairctt.fairness import flip_sensitive
        Xc_flip = flip_sensitive(torch.as_tensor(Xc), sidx, priv, 1 - priv).numpy()

        def rec(name, pv, pt, pf, secs):
            thr = f1_bad_threshold(d.y[va], pv)
            m = all_metrics(y, pt, a, pf, thr=thr)
            yh = pt >= thr
            m["dp_signed"] = yh[a == 0].mean() - yh[a == 1].mean()   # female minus male approval rate
            m.update(model=name, seed=seed, threshold=thr, train_sec=secs)
            rows.append(m)
            print(f"[s{seed}] {name:24s} auc {m['auc']:.4f} acc {m['acc']:.3f} ece {m['ece']:.3f} "
                  f"dp(f-m) {m['dp_signed']:+.3f} eo {m['eo_diff']:.3f}", flush=True)
            return thr

        sk_models = {"Logistic Regression": lambda: sk.LogReg(d, seed), "Decision Tree": lambda: DT(d, seed),
                     "Random Forest": lambda: RF(d, seed), "XGBoost": lambda: sk.XGB(d, seed),
                     "LightGBM": lambda: sk.LGBM(d, seed),
                     "LightGBM + Reweighing": lambda: sk.LGBM(d, seed, reweigh=True)}
        for name, mk in sk_models.items():
            if only and name not in only:
                continue
            t0 = time.time()
            mdl = mk().fit()
            rec(name, mdl.predict_proba(d.X_num[va], d.X_cat[va]), mdl.predict_proba(Xn, Xc),
                mdl.predict_proba(Xn, Xc_flip), time.time() - t0)

        n, cards = len(d.num_cols), d.cat_cardinalities
        base = dict(lr=1e-4, batch_size=256, max_epochs=200, patience=16, seed=seed)
        nn_models = {
            "TabM": (lambda: TabMWrapper(n, cards), TrainConfig(**{**base, "lr": 1e-3})),
            "FT-Transformer": (lambda: FTTransformer(n, cards), TrainConfig(**base)),
            "CF-FTT (EO+CF)": (lambda: FTTransformer(n, cards),
                               TrainConfig(**base, fair="eo", lambda_fair=LF, lambda_cf=LC, select_fair_weight=SW)),
            "CARE-FTT (ours)": (lambda: FTTransformer(n, cards),
                                TrainConfig(**base, fair="eo", lambda_fair=LF, lambda_cf=LC, lambda_att=LA,
                                            lambda_rec=LR, select_fair_weight=SW, select_rec_weight=SR)),
        }
        for name, (build, cfg) in nn_models.items():
            if only and name not in only:
                continue
            torch.manual_seed(seed)
            model, _, secs = train_model(build(), d, cfg)
            thr = rec(name, predict(model, d.X_num[va], d.X_cat[va]), predict(model, Xn, Xc),
                      predict(model, Xn, Xc_flip), secs)
            if name not in ("TabM",):
                p = predict(model, Xn, Xc)
                rej = np.where(p < thr)[0]
                cn, cc, v = cfm.generate(model, d, Xn[rej], Xc[rej], cfm.CFConfig(), threshold=thr)
                out, cost, _ = cfm.evaluate(d, Xn[rej], Xc[rej], cn, cc, v, a[rej])
                out.update(model=name, seed=seed)
                rec_rows.append(out)
                print(f"      recourse: feasible {out['validity']:.3f} cost {out['cost_mean']:.3f} "
                      f"(#rejected {len(rej)})", flush=True)

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "basepaper")
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"metrics_raw{tag}.csv"), index=False)
    pd.DataFrame(rec_rows).to_csv(os.path.join(out_dir, f"recourse_raw{tag}.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    main(args.seeds, args.threads, args.only, args.tag)
