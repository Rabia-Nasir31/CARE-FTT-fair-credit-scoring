"""Actionable counterfactual explanations (algorithmic recourse) for differentiable tabular models.

For a rejected applicant x0 we search for the cheapest x' that the model approves:

    min_x'  lambda_i * max(0, m - f(x'))  +  sum_k |x'_k - x0_k| / s_k  +  sum_j (1 - pi_j[x0_j])

subject to
    * immutable features (sex, age, marital status, ...) are frozen,
    * increase-only features (e.g. education) can only go up,
    * numerical values stay inside the range seen in training,
    * "unknown / none" placeholder categories are never proposed as a target,
    * categorical features are relaxed to a softmax pi_j over categories during the
      search and snapped back to a single category (argmax) for the final answer.

lambda_i is raised per-applicant until the hard (discretised) counterfactual is valid
(Wachter et al. 2017 style), and the result is then greedily *sparsified*: every
changed feature is reverted if the decision stays positive. Everything is vectorised
over all applicants at once.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class CFConfig:
    steps: int = 400
    lr: float = 0.05
    margin: float = 0.2          # required logit above the decision boundary
    lambda_init: float = 1.0
    lambda_mult: float = 3.0
    lambda_every: int = 50
    respect_constraints: bool = True
    sparsify: bool = True


def _masks(data, respect):
    imm = set(data.immutable) if respect else set()
    num_mut = torch.tensor([c not in imm for c in data.num_cols], dtype=torch.float32)
    cat_mut = [c not in imm for c in data.cat_cols]
    inc = torch.tensor([respect and c in data.increase_only for c in data.num_cols])
    return num_mut, cat_mut, inc


def _snap(data, xn, x0n):
    """Snap edited integer-valued features to integers in raw units; unedited ones stay exact."""
    changed = (xn - x0n).abs() > 1e-6
    snapped = torch.as_tensor(data.snap_num(xn.numpy()))
    out = torch.where(changed, snapped, x0n)
    # if rounding brought a feature back to its original value treat it as unchanged
    return torch.where((out - x0n).abs() < 1e-6, x0n, out)


def _hard_logit(model, xn, xc):
    with torch.no_grad():
        return model(xn, xc)


def generate(model, data, X_num, X_cat, cfg: CFConfig = CFConfig(), threshold: float = 0.5):
    """Returns (cf_num, cf_cat, valid). ``threshold`` is the model's decision threshold on p."""
    t = float(np.log(threshold / (1 - threshold)))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tr = data.splits["train"]
    lo = torch.as_tensor(data.X_num[tr].min(0))
    hi = torch.as_tensor(data.X_num[tr].max(0))
    scale = torch.as_tensor(data.X_num[tr].std(0) + 1e-6)
    num_mut, cat_mut, inc = _masks(data, cfg.respect_constraints)
    x0n = torch.as_tensor(X_num).float()
    x0c = torch.as_tensor(X_cat).long()
    N = len(x0n)
    cards = data.cat_cardinalities

    delta = torch.zeros_like(x0n, requires_grad=True)
    logits_c = []
    for j, c in enumerate(cards):
        init = F.one_hot(x0c[:, j], c).float() * 4.0
        logits_c.append(init.clone().requires_grad_(cat_mut[j]))
    # forbidden target categories get a large negative logit bias (unless it is the current value)
    bias = []
    for j, c in enumerate(cards):
        b = torch.zeros(N, c)
        labels = [str(v) for v in data.cat_categories[j]]
        for lab in data.forbidden_targets.get(data.cat_cols[j], []) if cfg.respect_constraints else []:
            if lab in labels:
                k = labels.index(lab)
                b[:, k] = torch.where(x0c[:, j] == k, 0.0, -1e4)
        bias.append(b)
    params = [delta] + [l for l, m in zip(logits_c, cat_mut) if m]
    opt = torch.optim.Adam(params, lr=cfg.lr)
    lam = torch.full((N,), cfg.lambda_init)

    def project(d):
        xn = x0n + d * num_mut
        xn = torch.maximum(torch.minimum(xn, hi), lo)
        xn = torch.where(inc, torch.maximum(xn, x0n), xn)
        return xn

    def cost(xn, xc):
        c_num = ((xn - x0n).abs() / scale).sum(1)
        c_cat = (xc != x0c).float().sum(1)
        return c_num + c_cat

    best_n, best_c = x0n.clone(), x0c.clone()
    best_cost = torch.full((N,), float("inf"))
    for step in range(cfg.steps):
        xn = project(delta)
        soft = [F.softmax(l + bias[j], -1) if m else F.one_hot(x0c[:, j], cards[j]).float()
                for j, (l, m) in enumerate(zip(logits_c, cat_mut))]
        logit = model(xn, x_cat_soft=soft)
        l_valid = F.relu(cfg.margin + t - logit)
        l_num = ((xn - x0n).abs() / scale).sum(1)
        l_cat = sum((1 - s.gather(1, x0c[:, j:j + 1]).squeeze(1)) for j, s in enumerate(soft))
        loss = (lam * l_valid + l_num + l_cat).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 5 == 4 or step == cfg.steps - 1:
            with torch.no_grad():
                xn_h = project(delta)
                xn_h = _snap(data, xn_h, x0n)
                xc_h = torch.stack([(l + bias[j]).argmax(-1) if m else x0c[:, j]
                                    for j, (l, m) in enumerate(zip(logits_c, cat_mut))], 1)
                valid = _hard_logit(model, xn_h, xc_h) > t
                cst = cost(xn_h, xc_h)
                better = valid & (cst < best_cost)
                best_n[better], best_c[better], best_cost[better] = xn_h[better], xc_h[better], cst[better]
        if step % cfg.lambda_every == cfg.lambda_every - 1:
            lam = torch.where(torch.isinf(best_cost), lam * cfg.lambda_mult, lam)

    found = ~torch.isinf(best_cost)
    if cfg.sparsify:
        best_n, best_c = _sparsify(model, x0n, x0c, best_n, best_c, found, t)
    for p in model.parameters():
        p.requires_grad_(True)
    valid = (_hard_logit(model, best_n, best_c) > t) & found
    return best_n.numpy(), best_c.numpy(), valid.numpy()


def _sparsify(model, x0n, x0c, xn, xc, found, t):
    """Greedily undo changes that are not needed for a positive decision (largest-first is not
    required for validity, we simply try every feature once)."""
    xn, xc = xn.clone(), xc.clone()
    for k in range(xn.shape[1]):
        changed = (xn[:, k] - x0n[:, k]).abs() > 1e-6
        if not changed.any():
            continue
        cand = xn.clone()
        cand[:, k] = x0n[:, k]
        ok = (_hard_logit(model, cand, xc) > t) & changed & found
        xn[ok] = cand[ok]
    for j in range(xc.shape[1]):
        changed = xc[:, j] != x0c[:, j]
        if not changed.any():
            continue
        cand = xc.clone()
        cand[:, j] = x0c[:, j]
        ok = (_hard_logit(model, xn, cand) > t) & changed & found
        xc[ok] = cand[ok]
    return xn, xc


def evaluate(data, X_num, X_cat, cf_num, cf_cat, valid, a):
    """Recourse quality + recourse fairness metrics."""
    tr = data.splits["train"]
    scale = data.X_num[tr].std(0) + 1e-6
    num_changed = np.abs(cf_num - X_num) > 1e-6
    cat_changed = cf_cat != X_cat
    n_changed = num_changed.sum(1) + cat_changed.sum(1)
    cost = (np.abs(cf_num - X_num) / scale).sum(1) + cat_changed.sum(1)
    imm_num = np.array([c in data.immutable for c in data.num_cols])
    imm_cat = np.array([c in data.immutable for c in data.cat_cols])
    violations = (num_changed[:, imm_num].sum(1) + cat_changed[:, imm_cat].sum(1)) > 0
    sens_changed = cat_changed[:, data.sensitive_index]

    # plausibility: distance to the closest *real* favourable training applicant, relative to the
    # same distance for real favourable test applicants (1.0 = as typical as real data).
    def enc(xn, xc):
        oh = np.concatenate([np.eye(c)[xc[:, j]] for j, c in enumerate(data.cat_cardinalities)], 1)
        return np.hstack([xn / scale, oh])
    pos = tr[data.y[tr] == 1]
    ref = torch.as_tensor(enc(data.X_num[pos], data.X_cat[pos]))
    def nn_dist(Z):
        return torch.cdist(torch.as_tensor(Z), ref).min(1).values.numpy()
    te = data.splits["test"]
    te_pos = te[data.y[te] == 1]
    base = np.median(nn_dist(enc(data.X_num[te_pos], data.X_cat[te_pos])))
    v = valid
    plaus = nn_dist(enc(cf_num[v], cf_cat[v])) / base if v.any() else np.array([np.nan])

    out = {
        "n_rejected": int(len(valid)),
        "validity": float(valid.mean()),
        "sparsity_mean_features_changed": float(n_changed[v].mean()) if v.any() else np.nan,
        "cost_mean": float(cost[v].mean()) if v.any() else np.nan,
        "immutable_violation_rate": float(violations[v].mean()) if v.any() else np.nan,
        "protected_attr_changed_rate": float(sens_changed[v].mean()) if v.any() else np.nan,
        "plausibility_ratio": float(np.median(plaus)),
    }
    for g, name in ((1, "priv"), (0, "unpriv")):
        m = v & (a == g)
        out[f"cost_{name}"] = float(cost[m].mean()) if m.any() else np.nan
        out[f"validity_{name}"] = float(valid[a == g].mean()) if (a == g).any() else np.nan
    out["recourse_cost_gap"] = abs(out["cost_priv"] - out["cost_unpriv"])
    out["recourse_gap_signed"] = out["cost_unpriv"] - out["cost_priv"]   # >0: unprivileged group pays more
    feat_freq = {c: float(num_changed[v, k].mean()) for k, c in enumerate(data.num_cols)}
    feat_freq.update({c: float(cat_changed[v, j].mean()) for j, c in enumerate(data.cat_cols)})
    return out, cost, feat_freq


def describe_change(data, x_num, x_cat, cf_num, cf_cat):
    """Human-readable list of the changes for one applicant (raw units)."""
    raw0 = data.num_to_raw(x_num[None])[0]
    raw1 = data.num_to_raw(cf_num[None])[0]
    lines = []
    for k, c in enumerate(data.num_cols):
        if abs(cf_num[k] - x_num[k]) > 1e-6:
            lines.append(f"{c}: {raw0[k]:.0f} -> {raw1[k]:.0f}")
    for j, c in enumerate(data.cat_cols):
        if cf_cat[j] != x_cat[j]:
            lines.append(f"{c}: '{data.cat_label(j, x_cat[j])}' -> '{data.cat_label(j, cf_cat[j])}'")
    return lines
