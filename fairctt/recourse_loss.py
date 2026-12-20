"""Differentiable recourse-parity regulariser (the main novelty of CARE-FTT).

Prediction-level fairness (DP / EO) equalises *who* is rejected, but says nothing about
*how hard it is* for a rejected applicant to become approved. Two groups can have identical
approval rates while one of them needs much larger changes to its actionable features.

For an applicant with logit f(x) below the decision logit t, the distance to the decision
boundary along the *actionable* subspace is, to first order,

    c(x) = (t - f(x))_+ / || P_A grad_x f(x) ||_2

where P_A keeps only mutable features (immutable ones such as sex, age, marital status
cannot be used for recourse). Categorical features enter through their one-hot input:
the best single-category switch for feature j gains max_k (g_jk - g_j,current).

CARE-FTT minimises the gap of the expected recourse cost between protected groups,

    L_rec = | E[c(x) | rejected, a=1] - E[c(x) | rejected, a=0] |,

with soft "rejected" weights sigma((t - f(x)) / tau). The gradient flows through
grad_x f(x) (double back-propagation), so the network learns decision surfaces whose
*actionable slopes* are similar for both groups - i.e. equal recourse burden by design,
rather than auditing it after training (Qi Xin 2026) or repairing it in the explainer
(Ezzeddine et al. 2026).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def recourse_cost_proxy(model, xn, xc, cards, num_mut, cat_mut, t, max_cost=10.0, return_attention=False):
    """Returns (logit, first-order recourse cost, attention or None). Differentiable (create_graph)."""
    xn = xn.detach().clone().requires_grad_(True)
    soft = [F.one_hot(xc[:, j], c).float().requires_grad_(bool(cat_mut[j])) for j, c in enumerate(cards)]
    out = model(xn, x_cat_soft=soft, return_attention=return_attention)
    logit, att = (out if return_attention else (out, None))
    wrt = [xn] + [s for s, m in zip(soft, cat_mut) if m]
    grads = torch.autograd.grad(logit.sum(), wrt, create_graph=True)
    sq = (grads[0] * num_mut).pow(2).sum(1)
    gi = 1
    for j, m in enumerate(cat_mut):
        if not m:
            continue
        g = grads[gi]
        gi += 1
        cur = (g * soft[j]).sum(1, keepdim=True)
        sq = sq + F.relu((g - cur).max(1).values).pow(2)
    norm = torch.sqrt(sq + 1e-8)
    cost = torch.clamp(F.softplus(t - logit, beta=5.0) / norm, max=max_cost)
    return logit, cost, att


def recourse_parity_penalty(logit, cost, a, t, tau=0.5, y=None):
    """|E[cost | rejected, a=1] - E[cost | rejected, a=0]| with soft rejection weights."""
    w = torch.sigmoid((t - logit) / tau).detach()
    if y is not None:  # optional: only qualified (y=1) but rejected applicants
        w = w * (y == 1).float()
    m1, m0 = w * (a == 1).float(), w * (a == 0).float()
    if m1.sum() < 1e-3 or m0.sum() < 1e-3:
        return logit.new_zeros(())
    return ((m1 * cost).sum() / m1.sum() - (m0 * cost).sum() / m0.sum()).abs()


def attention_invariance_penalty(att, att_flip):
    """Counterfactual attention regularisation (in the spirit of CAR, Dong et al. 2026):
    the [CLS]->feature attention must not change when only the protected attribute is flipped."""
    return (att - att_flip).abs().sum(-1).mean()
