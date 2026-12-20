# CARE-FTT: method details

## 1. Backbone: FT-Transformer

Every feature becomes a token: numerical feature *k* -> `x_k * W_k + b_k`, categorical feature *j*
-> `E_j[x_j] + b_j`. A `[CLS]` token is appended and `L = 3` pre-norm Transformer blocks
(8 heads, d = 96, ReGLU feed-forward, attention dropout 0.2) mix the tokens. The prediction is
`head(LN(CLS))`. (Gorishniy et al., NeurIPS 2021.)

Two additions used throughout this repo:

* **Soft categorical input.** A categorical feature may be passed as a probability vector
  `pi_j`; its token is `pi_j @ E_j`. With a one-hot vector this is identical to the normal
  lookup, but it makes the network differentiable with respect to categorical inputs, which is
  needed by both the recourse-parity loss and the counterfactual generator.
* **CLS attention read-out.** The `[CLS] -> feature` attention of every layer can be returned
  for auditing (figure `*_attention_importance.png`) and for the attention-invariance term.

## 2. Training objective

```
L(θ) =  BCE(f(x), y)
      + λ_EO  · Σ_{y'∈{0,1}} | E[σ(f(x)) | a=1, y=y'] − E[σ(f(x)) | a=0, y=y'] |      (group fairness, soft EO)
      + λ_CF  · E | σ(f(x)) − σ(f(x_{a←a'})) |                                       (counterfactual consistency)
      + λ_REC · | E_w[c(x) | a=1] − E_w[c(x) | a=0] |                                 (recourse parity, NEW)
     (+ λ_ATT · E ‖ A_CLS(x) − A_CLS(x_{a←a'}) ‖₁                                     (attention invariance, optional add-on))
```

* `x_{a←a'}` is the same applicant with only the protected attribute swapped.
* `c(x)` is the **first-order recourse cost**: the distance from `x` to the decision boundary
  when only actionable features may move,

  ```
  c(x) = softplus(t − f(x)) / ‖ P_A ∇_x f(x) ‖₂
  ```

  `P_A` zeroes immutable features (sex, age, marital status, foreign worker, …). For a categorical
  feature the gradient w.r.t. its one-hot input gives the logit gain of every possible switch;
  the best switch `max_k (g_jk − g_j,current)₊` enters the norm. `t` is the logit of the training
  base rate (the balanced-accuracy threshold of a calibrated model).
* `E_w` weights applicants by a soft "rejected" indicator `w = σ((t − f(x))/τ)` (τ = 0.5, no gradient).
* The recourse term needs `∇_x f` inside the loss, so training uses double back-propagation
  (`torch.autograd.grad(..., create_graph=True)`); this costs ~2–3× a normal step.

**Model selection** (early stopping on validation):
`AUC − 0.2 · (soft EO gap / std(p)) − 0.2 · recourse-proxy gap`. Dividing the fairness gap by the
score spread stops a model from looking fair by squashing all scores together (we saw that failure
mode in early experiments).

**Hyper-parameters.** λ_EO = λ_CF = 0.3 were fixed a priori. λ_REC ∈ {0, 0.03, 0.1, 0.3} and
λ_ATT ∈ {0, 1} were chosen on the *validation* splits of seeds 0–2 (test data never used):
among settings within 0.01 validation AUC of λ_REC = λ_ATT = 0, the smallest validation recourse
gap was λ_REC = 0.03, λ_ATT = 0. So the attention term is reported as an add-on
("CARE + Attn-CF"), not as part of CARE-FTT. Grid results: `results/german/lambda_tuning_val.csv`.

## 3. Actionable counterfactual generator (evaluation)

For each rejected test applicant:

```
min_{x'}  λ_i · max(0, m + t − f(x')) + Σ_k |x'_k − x_k| / s_k + Σ_j (1 − π_j[x_j])
```

* immutable features frozen, increase-only features (education) cannot decrease,
* numerical values clipped to the training range and rounded back to integers in raw units,
* "unknown / none" codes (e.g. *no checking account*, *unknown savings*) are forbidden as targets,
  because "close your account" is not meaningful advice,
* categorical features relaxed to a softmax and snapped back with argmax,
* λ_i is multiplied by 3 every 50 steps until the hard counterfactual is valid (Wachter et al. 2017),
* the result is greedily sparsified (every change is undone if the decision stays positive).

Reported: validity, number of changed features, cost (normalised L1 + categorical edits),
immutable-feature violations, plausibility (distance to the nearest real approved applicant,
relative to real approved test applicants), cost by group and the **recourse gap**
(female − male cost), and **recourse robustness**: the share of counterfactuals that are still
approved by a model retrained with another seed (model multiplicity).

## 4. Fairness metrics

| metric | definition |
|---|---|
| ΔDP | \|P(ŷ=1 \| male) − P(ŷ=1 \| female)\| |
| DI ratio | min/max of the two approval rates (80 % rule ⇔ ≥ 0.8) |
| ΔEOpp | TPR gap |
| ΔEO | max(TPR gap, FPR gap) |
| CF flip | share of applicants whose decision changes when only sex is flipped |
| Recourse gap | mean recourse cost (female) − mean recourse cost (male) among rejected applicants |

Decision thresholds are chosen on the validation split (maximum balanced accuracy; the
base-paper protocol uses maximum F1 for bad-risk detection instead).
