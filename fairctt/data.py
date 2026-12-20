"""Data loading and preprocessing for public credit / fairness benchmarks.

Supported datasets
------------------
* ``german``  - UCI Statlog German Credit (1,000 applicants, 20 attributes).
* ``adult``   - UCI Adult / Census Income (48,842 people, 14 attributes).
* ``taiwan``  - UCI Default of Credit Card Clients (30,000 clients), optional.

Every dataset is turned into a :class:`TabularData` object holding

* quantile-normalised numerical features ``X_num`` (float32),
* integer-coded categorical features ``X_cat`` (int64),
* binary labels ``y`` where **1 is always the favourable outcome**
  (good credit / high income / no default),
* the binary protected attribute ``a`` (1 = privileged group),
* actionability metadata used by the counterfactual generator
  (immutable features, increase-only features, value bounds).
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")

# Primary source is UCI; the GitHub mirrors are byte-identical copies used as a fallback.
SOURCES = {
    "german": {
        "file": "german.data",
        "urls": [
            "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data",
            "https://raw.githubusercontent.com/awslabs/sagemaker-explaining-credit-decisions/master/dataset/german.data",
        ],
        "md5": "6b94c2e35480e671545e52a808a8a549",
    },
    "adult": {
        "file": "adult-all.csv",
        "urls": [
            "https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv",
        ],
        "md5": None,
    },
    "taiwan": {
        "file": "default_of_credit_card_clients.xls",
        "urls": [
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls",
        ],
        "md5": None,
    },
}


def download(name: str) -> str:
    """Download a raw dataset file (if missing) and return its local path."""
    src = SOURCES[name]
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, src["file"])
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    last_err = None
    for url in src["urls"]:
        try:
            print(f"[data] downloading {name} from {url}")
            urllib.request.urlretrieve(url, path)
            if os.path.getsize(path) < 1000:
                raise IOError("file too small (git-lfs pointer?)")
            if src["md5"]:
                md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
                if md5 != src["md5"]:
                    raise IOError(f"md5 mismatch {md5}")
            return path
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"[data]   failed: {e}")
    raise RuntimeError(f"Could not download {name}: {last_err}. Place {src['file']} in {RAW_DIR} manually.")


# --------------------------------------------------------------------------- German
GERMAN_COLS = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount", "savings",
    "employment", "installment_rate", "personal_status", "other_debtors", "residence_since",
    "property", "age", "other_installment_plans", "housing", "existing_credits", "job",
    "num_dependents", "own_telephone", "foreign_worker", "target",
]
# Human readable names for the coded categorical values (from german.doc)
GERMAN_CODES = {
    "A11": "<0 DM", "A12": "0-200 DM", "A13": ">=200 DM", "A14": "no checking acct",
    "A30": "no credits/all paid", "A31": "all paid at this bank", "A32": "existing paid duly",
    "A33": "delay in past", "A34": "critical account",
    "A40": "car (new)", "A41": "car (used)", "A42": "furniture", "A43": "radio/TV", "A44": "appliances",
    "A45": "repairs", "A46": "education", "A47": "vacation", "A48": "retraining", "A49": "business",
    "A410": "others",
    "A61": "<100 DM", "A62": "100-500 DM", "A63": "500-1000 DM", "A64": ">=1000 DM", "A65": "unknown/none",
    "A71": "unemployed", "A72": "<1 yr", "A73": "1-4 yrs", "A74": "4-7 yrs", "A75": ">=7 yrs",
    "A101": "none", "A102": "co-applicant", "A103": "guarantor",
    "A121": "real estate", "A122": "life insurance", "A123": "car/other", "A124": "unknown/none",
    "A141": "bank", "A142": "stores", "A143": "none",
    "A151": "rent", "A152": "own", "A153": "for free",
    "A171": "unskilled non-resident", "A172": "unskilled resident", "A173": "skilled", "A174": "management",
    "A191": "none", "A192": "yes",
    "A201": "yes", "A202": "no",
}


@dataclass
class TabularData:
    name: str
    num_cols: list
    cat_cols: list
    cat_categories: list            # list of arrays of category labels per cat column
    X_num: np.ndarray
    X_cat: np.ndarray
    y: np.ndarray
    a: np.ndarray
    sensitive: str                   # name of sensitive column (categorical)
    sensitive_privileged: str        # label of privileged value
    immutable: list                  # feature names that may not be changed by recourse
    increase_only: list              # numeric features that may only increase
    forbidden_targets: dict = field(default_factory=dict)  # categories recourse may not move TO
    raw: pd.DataFrame = field(repr=False, default=None)
    file_size_mb: float = 0.0
    qt: QuantileTransformer = field(repr=False, default=None)
    splits: dict = field(repr=False, default=None)

    @property
    def cat_cardinalities(self):
        return [len(c) for c in self.cat_categories]

    @property
    def sensitive_index(self):
        return self.cat_cols.index(self.sensitive)

    @property
    def n_features(self):
        return len(self.num_cols) + len(self.cat_cols)

    def subset(self, idx):
        return self.X_num[idx], self.X_cat[idx], self.y[idx], self.a[idx]

    def num_to_raw(self, X_num):
        """Invert the quantile transform so counterfactuals can be reported in raw units."""
        return self.qt.inverse_transform(np.asarray(X_num, dtype=np.float64))

    def snap_num(self, X_num):
        """Round integer-valued raw features (age, duration, ...) after a counterfactual edit,
        so that the explanation never proposes e.g. 2.37 existing credits."""
        X = np.asarray(X_num, dtype=np.float64)
        raw = self.qt.inverse_transform(X)
        int_cols = np.array([np.allclose(self.raw[c], np.round(self.raw[c])) for c in self.num_cols])
        raw[:, int_cols] = np.round(raw[:, int_cols])
        out = self.qt.transform(raw).astype(np.float32)
        # keep untouched features bit-identical
        return out

    def cat_label(self, j, code):
        lab = str(self.cat_categories[j][int(code)])
        return GERMAN_CODES.get(lab, lab) if self.name == "german" else lab


def _load_german(path):
    df = pd.read_csv(path, sep=" ", header=None, names=GERMAN_COLS)
    df["target"] = (df["target"] == 1).astype(int)  # 1 = good credit (favourable)
    # personal_status mixes sex and marital status: split it.
    df["sex"] = np.where(df["personal_status"].isin(["A92", "A95"]), "female", "male")
    df["marital_status"] = df["personal_status"].map(
        {"A91": "divorced/separated", "A92": "div/sep/married", "A93": "single",
         "A94": "married/widowed", "A95": "single"})
    df = df.drop(columns=["personal_status"])
    num = ["duration", "credit_amount", "installment_rate", "residence_since", "age",
           "existing_credits", "num_dependents"]
    cat = [c for c in df.columns if c not in num + ["target"]]
    meta = dict(
        sensitive="sex", privileged="male",
        # Things an applicant cannot (or should not be asked to) change.
        immutable=["sex", "marital_status", "age", "foreign_worker", "num_dependents",
                   "credit_history", "residence_since", "job", "employment"],
        increase_only=[],
        # "unknown / none" codes are missing-information markers; advising someone to
        # e.g. close their checking account to look like "no checking account" is not recourse.
        forbidden_targets={"checking_status": ["A14"], "savings": ["A65"], "property": ["A124"]},
    )
    return df, num, cat, meta


def _load_adult(path):
    cols = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
            "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
            "hours_per_week", "native_country", "target"]
    df = pd.read_csv(path, header=None, names=cols, skipinitialspace=True, na_values="?")
    df = df.dropna(subset=["target"])
    df["target"] = df["target"].astype(str).str.strip().str.rstrip(".").eq(">50K").astype(int)
    df = df.drop(columns=["fnlwgt", "education"])  # education duplicates education_num
    for c in ["workclass", "occupation", "native_country"]:
        df[c] = df[c].fillna("Unknown")
    num = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
    cat = ["workclass", "marital_status", "occupation", "relationship", "race", "sex", "native_country"]
    meta = dict(
        sensitive="sex", privileged="Male",
        immutable=["age", "sex", "race", "native_country", "marital_status", "relationship"],
        increase_only=["education_num"],
        forbidden_targets={"workclass": ["Unknown", "Without-pay", "Never-worked"], "occupation": ["Unknown"]},
    )
    return df, num, cat, meta


def _load_taiwan(path):
    df = pd.read_excel(path, header=1)
    df = df.rename(columns={"default payment next month": "target"}).drop(columns=["ID"])
    df["target"] = (df["target"] == 0).astype(int)  # 1 = no default (favourable)
    df["SEX"] = df["SEX"].map({1: "male", 2: "female"})
    for c in ["EDUCATION", "MARRIAGE"]:
        df[c] = df[c].astype(str)
    cat = ["SEX", "EDUCATION", "MARRIAGE"]
    num = [c for c in df.columns if c not in cat + ["target"]]
    meta = dict(sensitive="SEX", privileged="male",
                immutable=["SEX", "AGE", "MARRIAGE", "EDUCATION"] + [c for c in num if c.startswith("PAY_") and not c.startswith("PAY_AMT")] + [c for c in num if c.startswith("BILL_AMT")],
                increase_only=[])
    return df, num, cat, meta


LOADERS = {"german": _load_german, "adult": _load_adult, "taiwan": _load_taiwan}


def load_dataset(name: str, seed: int = 0, test_size=0.15, val_size=0.15) -> TabularData:
    path = download(name)
    df, num, cat, meta = LOADERS[name](path)
    cat_categories, X_cat = [], []
    for c in cat:
        codes, uniques = pd.factorize(df[c].astype(str), sort=True)
        cat_categories.append(np.asarray(uniques))
        X_cat.append(codes)
    X_cat = np.stack(X_cat, 1).astype(np.int64)
    X_num_raw = df[num].to_numpy(dtype=np.float64)
    y = df["target"].to_numpy().astype(np.int64)
    a = (df[meta["sensitive"]].astype(str) == meta["privileged"]).to_numpy().astype(np.int64)

    # stratify on label x group so small groups appear in every split
    strat = y * 2 + a
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=strat)
    tr, va = train_test_split(tr, test_size=val_size / (1 - test_size), random_state=seed, stratify=strat[tr])

    qt = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, len(tr)),
                             subsample=10**9, random_state=seed)
    # tiny noise breaks ties in discrete numerics (as in the FT-Transformer paper)
    rng = np.random.default_rng(seed)
    noise = 1e-5 * X_num_raw[tr].std(0, keepdims=True) * rng.standard_normal(X_num_raw[tr].shape)
    qt.fit(X_num_raw[tr] + noise)
    X_num = qt.transform(X_num_raw).astype(np.float32)

    return TabularData(
        name=name, num_cols=num, cat_cols=cat, cat_categories=cat_categories,
        X_num=X_num, X_cat=X_cat, y=y, a=a, sensitive=meta["sensitive"],
        sensitive_privileged=meta["privileged"], immutable=meta["immutable"],
        increase_only=meta["increase_only"], forbidden_targets=meta.get("forbidden_targets", {}), raw=df, file_size_mb=os.path.getsize(path) / 2**20,
        qt=qt, splits={"train": tr, "val": va, "test": te},
    )


def describe(d: TabularData) -> dict:
    """Summary statistics for the dataset-details table."""
    priv = d.a == 1
    return {
        "dataset": d.name,
        "file_size_MB": round(d.file_size_mb, 3),
        "rows": len(d.y),
        "features": d.n_features,
        "numerical": len(d.num_cols),
        "categorical": len(d.cat_cols),
        "one_hot_width": len(d.num_cols) + sum(d.cat_cardinalities),
        "favourable_rate": round(d.y.mean(), 3),
        "protected_attr": d.sensitive,
        "privileged_group": d.sensitive_privileged,
        "n_privileged": int(priv.sum()),
        "n_unprivileged": int((~priv).sum()),
        "fav_rate_privileged": round(d.y[priv].mean(), 3),
        "fav_rate_unprivileged": round(d.y[~priv].mean(), 3),
        "train/val/test": f"{len(d.splits['train'])}/{len(d.splits['val'])}/{len(d.splits['test'])}",
        "immutable_features": ", ".join(d.immutable),
    }
