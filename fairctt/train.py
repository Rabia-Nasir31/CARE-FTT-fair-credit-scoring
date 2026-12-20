"""Generic trainer for the neural models with the counterfactual-guided fairness objective.

    L = BCE(f(x), y)
        + lambda_fair * FairGap(f(x), a, y)                      (DP or EO, soft)
        + lambda_cf   * E| sigma(f(x)) - sigma(f(x_{a<-a'})) |   (counterfactual consistency)

``x_{a<-a'}`` is the same applicant with only the protected attribute swapped.
The consistency term pushes the network to ignore the protected attribute *directly*,
the group term removes the remaining *indirect* (proxy) disparity.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .fairness import all_metrics, dp_penalty, eo_penalty, flip_sensitive
from .recourse_loss import attention_invariance_penalty, recourse_cost_proxy, recourse_parity_penalty


@dataclass
class TrainConfig:
    lr: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_epochs: int = 200
    patience: int = 16
    fair: str = "none"          # none | dp | eo
    lambda_fair: float = 0.0
    lambda_cf: float = 0.0
    lambda_att: float = 0.0     # attention-level counterfactual invariance (CAR-style)
    lambda_rec: float = 0.0     # recourse-parity (novel)
    select_rec_weight: float = 0.0    # model selection: also subtract w * val recourse-cost gap (proxy)
    select_fair_weight: float = 0.0   # model selection: val AUC - w * soft val gap (DP or EO)
    seed: int = 0
    verbose: bool = False


def _probs(model, logits):
    p = torch.sigmoid(logits)
    return p.mean(1) if getattr(model, "ensemble", False) else p


def _bce(model, logits, y):
    if getattr(model, "ensemble", False):
        return F.binary_cross_entropy_with_logits(logits, y.unsqueeze(1).expand_as(logits))
    return F.binary_cross_entropy_with_logits(logits, y)


@torch.no_grad()
def predict(model, X_num, X_cat, batch=4096):
    model.eval()
    out = []
    for i in range(0, len(X_num), batch):
        xn = torch.as_tensor(X_num[i:i + batch])
        xc = torch.as_tensor(X_cat[i:i + batch])
        out.append(_probs(model, model(xn, xc)).numpy())
    return np.concatenate(out)


def train_model(model, data, cfg: TrainConfig):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    tr, va = data.splits["train"], data.splits["val"]
    Xn, Xc, y, a = (torch.as_tensor(v) for v in data.subset(tr))
    y = y.float()
    sens_idx = data.sensitive_index
    cats = list(data.cat_categories[sens_idx])
    priv_code = cats.index(data.sensitive_privileged)
    unpriv_code = 1 - priv_code
    Xn_va, Xc_va, y_va, a_va = data.subset(va)
    Xc_va_flip = flip_sensitive(torch.as_tensor(Xc_va), sens_idx, priv_code, unpriv_code).numpy()

    # actionability masks + decision logit used by the recourse-parity term
    num_mut = torch.tensor([c not in data.immutable for c in data.num_cols], dtype=torch.float32)
    cat_mut = [c not in data.immutable for c in data.cat_cols]
    base_rate = float(y.mean())
    t_dec = float(np.log(base_rate / (1 - base_rate)))  # balanced-accuracy threshold of a calibrated model
    cards = data.cat_cardinalities

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best, best_state, bad, history = -np.inf, None, 0, []
    g = torch.Generator().manual_seed(cfg.seed)
    t0 = time.time()
    for epoch in range(cfg.max_epochs):
        model.train()
        perm = torch.randperm(len(y), generator=g)
        tot = 0.0
        for i in range(0, len(y), cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            if len(b) < 2:
                continue
            att = None
            if cfg.lambda_rec > 0:
                logits, rcost, att = recourse_cost_proxy(model, Xn[b], Xc[b], cards, num_mut, cat_mut, t_dec,
                                                         return_attention=cfg.lambda_att > 0)
            elif cfg.lambda_att > 0:
                logits, att = model(Xn[b], Xc[b], return_attention=True)
            else:
                logits = model(Xn[b], Xc[b])
            loss = _bce(model, logits, y[b])
            if cfg.lambda_rec > 0:
                loss = loss + cfg.lambda_rec * recourse_parity_penalty(logits, rcost, a[b], t_dec)
            if cfg.lambda_att > 0:
                xc_f = flip_sensitive(Xc[b], sens_idx, priv_code, unpriv_code)
                logits_f, att_f = model(Xn[b], xc_f, return_attention=True)
                loss = loss + cfg.lambda_att * attention_invariance_penalty(att, att_f)
            if cfg.lambda_fair > 0 or cfg.lambda_cf > 0:
                p = _probs(model, logits)
                if cfg.fair == "dp" and cfg.lambda_fair > 0:
                    loss = loss + cfg.lambda_fair * dp_penalty(p, a[b])
                elif cfg.fair == "eo" and cfg.lambda_fair > 0:
                    loss = loss + cfg.lambda_fair * eo_penalty(p, a[b], y[b])
                if cfg.lambda_cf > 0:
                    lf = logits_f if cfg.lambda_att > 0 else model(Xn[b], flip_sensitive(Xc[b], sens_idx, priv_code, unpriv_code))
                    p_flip = _probs(model, lf)
                    loss = loss + cfg.lambda_cf * (p - p_flip).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        p_va = predict(model, Xn_va, Xc_va)
        m = all_metrics(y_va, p_va, a_va, predict(model, Xn_va, Xc_va_flip))
        if cfg.select_rec_weight > 0:
            lv, cv, _ = recourse_cost_proxy(model, torch.as_tensor(Xn_va), torch.as_tensor(Xc_va), cards,
                                            num_mut, cat_mut, t_dec)
            m["rec_gap"] = float(recourse_parity_penalty(lv, cv, torch.as_tensor(a_va), t_dec).detach())
        score = m["auc"] - cfg.select_rec_weight * m.get("rec_gap", 0.0) - cfg.select_fair_weight * (m["dp_soft_norm"] if cfg.fair == "dp" else m["eo_soft_norm"])
        history.append({"epoch": epoch, "train_loss": tot / len(y), "val_auc": m["auc"],
                        "val_eo": m["eo_diff"], "val_dp": m["dp_diff"], "val_flip": m["cf_flip_rate"], "val_rec_gap": m.get("rec_gap", np.nan)})
        if cfg.verbose:
            print(f"  ep {epoch:3d} loss {tot/len(y):.4f} val auc {m['auc']:.4f} eo {m['eo_diff']:.3f}")
        if score > best + 1e-4:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history, time.time() - t0
