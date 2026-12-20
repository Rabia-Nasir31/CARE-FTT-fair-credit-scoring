"""Classical / GBDT / fairness-aware baselines behind a common interface:

    m = Model(data, seed); m.fit(); p = m.predict_proba(X_num, X_cat)
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder


def reweighing_weights(y, a):
    """Kamiran & Calders (2012) reweighing: w(a,y) = P(a)P(y) / P(a,y)."""
    w = np.ones(len(y), dtype=float)
    for g in (0, 1):
        for lab in (0, 1):
            m = (a == g) & (y == lab)
            if m.any():
                w[m] = (a == g).mean() * (y == lab).mean() / m.mean()
    return w


class _Base:
    def __init__(self, data, seed=0, reweigh=False):
        self.d, self.seed, self.reweigh = data, seed, reweigh
        self.enc = OneHotEncoder(categories=[np.arange(c) for c in data.cat_cardinalities],
                                 handle_unknown="ignore", sparse_output=False)
        self.enc.fit(data.X_cat[data.splits["train"]])

    def X(self, X_num, X_cat):
        return np.hstack([X_num, self.enc.transform(X_cat)])

    def _train(self):
        Xn, Xc, y, a = self.d.subset(self.d.splits["train"])
        w = reweighing_weights(y, a) if self.reweigh else None
        return self.X(Xn, Xc), y, a, w

    def _val(self):
        Xn, Xc, y, a = self.d.subset(self.d.splits["val"])
        return self.X(Xn, Xc), y


class LogReg(_Base):
    def fit(self):
        X, y, a, w = self._train()
        self.m = LogisticRegression(max_iter=5000, C=1.0, random_state=self.seed).fit(X, y, sample_weight=w)
        return self

    def predict_proba(self, X_num, X_cat):
        return self.m.predict_proba(self.X(X_num, X_cat))[:, 1]


class XGB(_Base):
    def fit(self):
        import xgboost as xgb
        X, y, a, w = self._train()
        Xv, yv = self._val()
        self.m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=5, subsample=0.8,
                                   colsample_bytree=0.8, min_child_weight=1, reg_lambda=1.0,
                                   early_stopping_rounds=100, eval_metric="auc", random_state=self.seed,
                                   n_jobs=4, tree_method="hist")
        self.m.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)], verbose=False)
        return self

    def predict_proba(self, X_num, X_cat):
        return self.m.predict_proba(self.X(X_num, X_cat))[:, 1]


class LGBM(_Base):
    def fit(self):
        import lightgbm as lgb
        X, y, a, w = self._train()
        Xv, yv = self._val()
        self.m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, subsample=0.8,
                                    subsample_freq=1, colsample_bytree=0.8, random_state=self.seed,
                                    n_jobs=4, verbose=-1)
        self.m.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)], eval_metric="auc",
                   callbacks=[lgb.early_stopping(100, verbose=False)])
        return self

    def predict_proba(self, X_num, X_cat):
        return self.m.predict_proba(self.X(X_num, X_cat))[:, 1]


class CatBoost(_Base):
    """CatBoost with native categorical handling (ordered target statistics)."""

    def _cb_X(self, X_num, X_cat):
        import pandas as pd
        df = pd.DataFrame(X_num, columns=self.d.num_cols)
        for j, c in enumerate(self.d.cat_cols):
            df[c] = X_cat[:, j].astype(str)
        return df

    def fit(self):
        from catboost import CatBoostClassifier
        Xn, Xc, y, a = self.d.subset(self.d.splits["train"])
        Xvn, Xvc, yv, _ = self.d.subset(self.d.splits["val"])
        w = reweighing_weights(y, a) if self.reweigh else None
        self.m = CatBoostClassifier(iterations=3000, learning_rate=0.03, depth=6, eval_metric="AUC",
                                    random_seed=self.seed, od_type="Iter", od_wait=150, verbose=False,
                                    thread_count=4, cat_features=list(self.d.cat_cols))
        self.m.fit(self._cb_X(Xn, Xc), y, sample_weight=w, eval_set=(self._cb_X(Xvn, Xvc), yv),
                   use_best_model=True)
        return self

    def predict_proba(self, X_num, X_cat):
        return self.m.predict_proba(self._cb_X(X_num, X_cat))[:, 1]


class FairlearnEG(_Base):
    """Agarwal et al. (2018) exponentiated-gradient reduction with an equalised-odds constraint."""

    def fit(self):
        from fairlearn.reductions import EqualizedOdds, ExponentiatedGradient
        X, y, a, _ = self._train()
        self.m = ExponentiatedGradient(LogisticRegression(max_iter=5000, random_state=self.seed),
                                       constraints=EqualizedOdds(), eps=0.01)
        self.m.fit(X, y, sensitive_features=a)
        return self

    def predict_proba(self, X_num, X_cat):
        return self.m._pmf_predict(self.X(X_num, X_cat))[:, 1]


class TabNetModel(_Base):
    """TabNet (Arik & Pfister, AAAI 2021) via pytorch-tabnet."""

    def __init__(self, data, seed=0, max_epochs=200, patience=20):
        super().__init__(data, seed)
        self.max_epochs, self.patience = max_epochs, patience

    def fit(self):
        from pytorch_tabnet.tab_model import TabNetClassifier
        Xn, Xc, y, a = self.d.subset(self.d.splits["train"])
        Xvn, Xvc, yv, _ = self.d.subset(self.d.splits["val"])
        n = len(self.d.num_cols)
        self.m = TabNetClassifier(n_d=16, n_a=16, n_steps=4, seed=self.seed, verbose=0,
                                  cat_idxs=list(range(n, n + len(self.d.cat_cols))),
                                  cat_dims=self.d.cat_cardinalities, cat_emb_dim=4,
                                  optimizer_params=dict(lr=2e-2))
        bs = 256 if len(y) < 5000 else 1024
        self.m.fit(np.hstack([Xn, Xc]).astype(np.float32), y,
                   eval_set=[(np.hstack([Xvn, Xvc]).astype(np.float32), yv)], eval_metric=["auc"],
                   max_epochs=self.max_epochs, patience=self.patience, batch_size=bs, virtual_batch_size=min(128, bs))
        return self

    def predict_proba(self, X_num, X_cat):
        return self.m.predict_proba(np.hstack([X_num, X_cat]).astype(np.float32))[:, 1]
