"""Fairness metrics (numpy) and differentiable fairness regularisers (torch).

Notation: y=1 favourable outcome, a=1 privileged group, yhat = 1[p >= 0.5].
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score


def _rate(mask, v):
    return float(v[mask].mean()) if mask.sum() > 0 else float("nan")


def group_rates(y, yhat, a):
    out = {}
    for g in (0, 1):
        m = a == g
        out[g] = {
            "selection_rate": _rate(m, yhat),
            "tpr": _rate(m & (y == 1), yhat),
            "fpr": _rate(m & (y == 0), yhat),
            "base_rate": _rate(m, y),
        }
    return out


def ece(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def best_threshold(y, p):
    """Decision threshold that maximises balanced accuracy (chosen on the validation set)."""
    qs = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 97)))
    return float(max(qs, key=lambda t: balanced_accuracy_score(y, (p >= t).astype(int))))


def all_metrics(y, p, a, p_flip=None, thr=0.5):
    """Performance + group-fairness + counterfactual-fairness metrics."""
    y, p, a = np.asarray(y), np.asarray(p), np.asarray(a)
    yhat = (p >= thr).astype(int)
    r = group_rates(y, yhat, a)
    sr0, sr1 = r[0]["selection_rate"], r[1]["selection_rate"]
    m = {
        "acc": accuracy_score(y, yhat),
        "bal_acc": balanced_accuracy_score(y, yhat),
        "f1": f1_score(y, yhat),
        "auc": roc_auc_score(y, p),
        "ece": ece(y, p),
        # demographic parity difference |P(yhat=1|a=1) - P(yhat=1|a=0)|
        "dp_diff": abs(sr1 - sr0),
        # disparate impact ratio min/max of selection rates (80% rule -> >= 0.8 is OK)
        "di_ratio": min(sr0, sr1) / max(sr0, sr1) if max(sr0, sr1) > 0 else float("nan"),
        # equal opportunity: TPR gap; equalised odds: max(TPR gap, FPR gap)
        "eop_diff": abs(r[1]["tpr"] - r[0]["tpr"]),
        "eo_diff": max(abs(r[1]["tpr"] - r[0]["tpr"]), abs(r[1]["fpr"] - r[0]["fpr"])),
    }
    # threshold-free ("soft") gaps on scores, used for model selection
    def gap(mask_extra):
        m1, m0 = (a == 1) & mask_extra, (a == 0) & mask_extra
        return abs(p[m1].mean() - p[m0].mean()) if m1.any() and m0.any() else 0.0
    m["dp_soft"] = gap(np.ones_like(y, dtype=bool))
    m["eo_soft"] = gap(y == 1) + gap(y == 0)
    # scale-free versions (a model cannot look "fair" just by squashing all scores together)
    sd = float(np.std(p)) + 1e-6
    m["dp_soft_norm"], m["eo_soft_norm"] = m["dp_soft"] / sd, m["eo_soft"] / sd
    if p_flip is not None:
        p_flip = np.asarray(p_flip)
        # share of individuals whose decision changes if ONLY the protected attribute is flipped
        m["cf_flip_rate"] = float(((p_flip >= thr).astype(int) != yhat).mean())
        m["cf_mean_abs_dp"] = float(np.abs(p_flip - p).mean())
    return m


# --------------------------------------------------------------- differentiable regularisers
def dp_penalty(p, a):
    """Soft demographic-parity gap |E[p|a=1] - E[p|a=0]|."""
    if (a == 1).sum() == 0 or (a == 0).sum() == 0:
        return p.new_zeros(())
    return (p[a == 1].mean() - p[a == 0].mean()).abs()


def eo_penalty(p, a, y):
    """Soft equalised-odds gap: TPR gap + FPR gap computed on probabilities."""
    loss = p.new_zeros(())
    for lab in (0, 1):
        m1, m0 = (a == 1) & (y == lab), (a == 0) & (y == lab)
        if m1.sum() > 0 and m0.sum() > 0:
            loss = loss + (p[m1].mean() - p[m0].mean()).abs()
    return loss


def flip_sensitive(x_cat: torch.Tensor, sens_idx: int, privileged_code: int, unpriv_code: int):
    """Counterfactual copy of the batch where only the binary protected attribute is swapped."""
    x = x_cat.clone()
    col = x[:, sens_idx]
    x[:, sens_idx] = torch.where(col == privileged_code, torch.full_like(col, unpriv_code),
                                 torch.full_like(col, privileged_code))
    return x
