# CARE-FTT: Counterfactual- and Recourse-Equalised FT-Transformer for Fair and Auditable Credit Risk Assessment

A complete, CPU-runnable PyTorch research implementation for **fair, explainable credit scoring with
tabular transformers**. Besides the usual fairness constraints on *who* gets rejected, CARE-FTT
adds a training loss that targets *how hard it is* for a rejected applicant to get approved, so
that both sexes face a similar **recourse burden**. This is learned during training instead of being
checked or repaired afterwards.

> **Core problem.** Deep tabular models can hide demographic bias behind black-box predictions, and
> they don't give actionable feedback on what a rejected applicant could change to flip the decision.

## Key results (real numbers from this repo, CPU runs)

| | German Credit (10 seeds) | Adult (3 seeds) |
|---|---|---|
| Best AUC overall | XGBoost 0.783 ± 0.032 | XGBoost / CatBoost 0.928 |
| FT-Transformer AUC → **CARE-FTT** AUC | 0.768 → **0.762** (p = 0.92, no significant loss) | 0.915 → **0.905** |
| ΔEO (equalised-odds gap) FT-T → **CARE-FTT** | 0.162 → **0.122** | 0.223 → **0.100** |
| Counterfactual flip rate (decision changes when only sex is flipped) | 0.055 → **0.019** (p = 0.02) | 0.056 → **0.013** |
| **Recourse gap**: extra cost a rejected woman pays vs. a man, \|female − male\| | 0.61 → **0.23** (−63 %, **p = 0.004**) | 0.60 → 0.62 (no gain; vs. CF-FTT 0.81 → 0.62) |
| Immutable-feature violations of the counterfactuals | 0 % (constrained) vs. **25 %** if unconstrained | 0 % vs. **74 %** |

Main findings:
1. **Prediction fairness alone doesn't equalise recourse (gap G7).** On Adult, the EO-regularised
   FT-Transformer *increases* the recourse gap from 0.60 to 0.72, and EO + CF raises it to 0.81.
2. **The recourse-parity loss closes that gap on German Credit.** CARE-FTT has the smallest
   \|recourse gap\| of all 10 FT-Transformer variants (0.23), a significant 63 % reduction versus the
   plain FT-Transformer (Wilcoxon p = 0.004, 10 seeds), with no significant AUC change. On Adult it
   only removes the *extra* gap created by the fairness terms (0.81 → 0.62). λ_REC was tuned on
   German validation data, and Adult has only 3 seeds, so this result is weaker and is reported as such.
3. **The training signal is faithful.** The first-order recourse-cost proxy used in the loss has a
   Spearman correlation of **0.85–0.92** with the cost of the counterfactual that the optimiser
   actually finds.
4. **Recourse is fragile under retraining (gap G8).** Only **≈ 50 %** of the counterfactual advice
   is still approved after the *same* model specification is retrained with another seed, for every
   model tested. None of the losses fixes this, so it is an open problem.
5. **Base-paper protocol (Qi Xin 2026).** We re-ran their 600/200/200 F1-threshold protocol on 10
   splits. Our LightGBM numbers match theirs within one standard deviation (female − male approval
   −0.094 ± 0.077 vs. −0.085 reported). Among all trained models, CARE-FTT has the lowest
   equalised-odds gap (0.102 ± 0.045). Their simple EOpp post-hoc thresholding (0.075, single split)
   is still lower, and the tree models keep the higher AUC.


---

## 1. Research gaps in the latest work (2025–2026)

| Work | What it does | What is missing (gap) |
|---|---|---|
| **Qi Xin (2026)**, *Explainable and Fair Credit Risk Scoring with Counterfactual Explanations: A Reproducible Evaluation on the German Credit Dataset*, J-INTECH | LR / DT / RF / XGBoost / LightGBM on German Credit (600/200/200), DP & EO by sex, reweighing, EOpp thresholding, action-constrained recourse (78.64 % feasible, mean cost 1.53) | **G1** recourse is only *audited after training*; **G2** no deep / transformer models; **G3** single split (fairness gaps "vary across seeds" but no significance testing) |
| **Dong et al. (2026)**, *Efficient and Interpretable Transformer for Counterfactual Fairness* (FCorrTransformer + Counterfactual Attention Regularisation, CAR), arXiv | attention-light tabular transformer; counterfactual fairness enforced at the attention level | **G4** no actionable recourse for rejected applicants; **G5** attention invariance is not tested against output-level consistency or group fairness |
| **Ezzeddine et al. (2026)**, *Fair Recourse for All*, IEEE TAI | RL-based generator of individually / group-fair counterfactuals | **G6** fairness is imposed on the *explainer*; the *model* still has unequal decision geometry, so any other explainer finds unequal recourse again |
| Martin et al. (2026); Hartomo et al. (2025) | hybrid FT-Transformer + TabNet / weighted-loss TabTransformer for credit risk | accuracy-oriented, no fairness or recourse |
| Kusner et al. (2017), *Counterfactual Fairness* | causal definition of individual fairness | needs a causal model; no recourse |

**Additional gaps we address:** **G7** prediction-level fairness (DP / EO) does *not* imply equal
recourse cost (we measure it); **G8** recourse advice can become invalid when the bank simply
retrains the model (*model multiplicity*), which is rarely reported.

## 2. Contributions

1. **Recourse-parity loss (novel).** A differentiable first-order estimate of each rejected
   applicant's distance to approval along the *actionable* features only,
   `c(x) = (t − f(x))₊ / ‖P_A ∇ₓ f(x)‖₂`, and a loss that equalises its expectation across
   protected groups. It is trained end-to-end with double back-propagation
   (`fairctt/recourse_loss.py`). → gaps G1, G6, G7
2. **CARE-FTT**, an FT-Transformer trained with soft equalised odds + counterfactual (sex-flip)
   consistency + recourse parity; the Dong-et-al.-style **attention-invariance** term is
   implemented and evaluated as an add-on. → G2, G4, G5
3. **Actionable counterfactual generator** for transformers with mixed features: immutable and
   increase-only features, integer snapping, forbidden "unknown/none" targets, relaxed categorical
   search, adaptive validity weight and greedy sparsification (`fairctt/counterfactual.py`). → G4
4. **Audit protocol:** 16 models (linear, GBDT, fairness baselines, TabNet, TabM, MLP, ResNet,
   FT-Transformer), 10 seeds, paired Wilcoxon tests, ablation of every loss term, recourse
   robustness to retraining, and an exact re-run of the Qi Xin (2026) protocol for a side-by-side
   comparison. → G3, G8

## 3. Method in one picture

```
             ┌───────────── FT-Transformer ─────────────┐
 x_num ──► numeric tokens ─┐                              │
 x_cat ──► category tokens ┼─► [CLS] + 3 Transformer ──► f(x)  ── BCE
                           │      blocks                  │
 x with sex flipped ───────┘                              ├── λ_CF  · |σ f(x) − σ f(x_flip)|      counterfactual consistency
                                                          ├── λ_EO  · soft TPR/FPR gap            group fairness
                                                          └── λ_REC · |E[c|male] − E[c|female]|   recourse parity (NEW)
                                     c(x) = (t − f(x))₊ / ‖P_actionable ∇ₓ f(x)‖₂   (double backprop)
```

Full details, equations and the counterfactual generator: [`docs/method.md`](docs/method.md).

## 4. Datasets

| Dataset | File | Size | Rows | Features (num / cat) | One-hot width | Favourable rate | Protected | Male / Female | Fav. rate male / female | Split (train/val/test) |
|---|---|---|---|---|---|---|---|---|---|---|
| German Credit | `german.data` | **0.076 MB** | 1,000 | 21 (7 / 14) | 63 | 0.700 | sex | 690 / 310 | 0.723 / 0.648 | 700 / 150 / 150 |
| Adult (Census Income) | `adult-all.csv` | **5.03 MB** | 48,842 | 12 (5 / 7) | 91 | 0.239 | sex | 32,650 / 16,192 | 0.304 / 0.109 | 34,188 / 7,327 / 7,327 |

![group base rates](figures/dataset_group_base_rates.png)

Full table incl. immutable features: [`results/dataset_details.md`](results/dataset_details.md).

* **German Credit** (UCI Statlog, 1994; CC BY 4.0). The `personal_status` attribute mixes sex and
  marital status. We split it into `sex` (protected attribute, female = A92/A95, as in Qi Xin 2026)
  and `marital_status`. Label 1 = good credit (approve).
* **Adult / Census Income** (UCI, 1996; CC BY 4.0). Standard fairness benchmark (income > 50K as
  the favourable outcome, `sex` protected). `fnlwgt` and the duplicated `education` text column are dropped.
* **Taiwan Default of Credit Card Clients** (30,000 rows) has a loader (`--dataset taiwan`), but it
  was not run here because its host was not reachable from the compute environment.

Immutable features are never changed by the recourse generator. "Unknown / none" categories such as
*no checking account* are not allowed as recourse targets, since advice like "close your checking
account" is not meaningful.

## 5. Experimental protocol

* **Splits.** Stratified on label × sex. German 70/15/15 with **10 seeds**; Adult 70/15/15 with
  **3 seeds**. Base-paper protocol: German 60/20/20 on **10 random splits**.
* **Thresholds.** Chosen on validation: maximum balanced accuracy (main experiments), or maximum F1
  for bad-risk detection (base-paper protocol, as in Qi Xin 2026).
* **Hyper-parameters** were fixed in advance and not tuned per model, except the two CARE weights,
  which were chosen on validation data only (`results/german/lambda_tuning_val.csv`). The GBDTs use
  early stopping on validation AUC. Neural nets use AdamW and early stopping with patience 16
  (German) or 5 (Adult).
* **Recourse** is computed for every rejected test applicant (up to 300 for German, 1,000 for Adult)
  with the generator described above.
* **Hardware.** Everything runs on a 4-core CPU without a GPU.

**Models.** Logistic Regression · LogReg + Reweighing (Kamiran & Calders 2012) · Fairlearn
Exponentiated Gradient with EO constraint (Agarwal et al. 2018) · XGBoost · XGBoost + Reweighing ·
LightGBM · CatBoost · TabNet (Arik & Pfister 2021) · MLP · ResNet and FT-Transformer (Gorishniy et
al. 2021) · TabM (Gorishniy et al., ICLR 2025) · FT-T + DP / EO regularisation · FT-T +
CF-consistency · FT-T + attention invariance (CAR-style, after Dong et al. 2026) · FT-T +
recourse parity · CF-FTT (EO + CF) · **CARE-FTT (EO + CF + recourse parity)** · CARE ablations.

TabPFN v2 was not included because its weights have to be downloaded from Hugging Face, which was
not reachable from the compute environment.

## 6. Results: German Credit (10 seeds, mean ± std)

Complete table with 22 models and 11 metrics (Acc, F1, ECE, DI ratio, ΔEOpp, train time):
[`results/german/summary.md`](results/german/summary.md).

| Model | AUC ↑ | Bal.Acc ↑ | ΔDP ↓ | ΔEO ↓ | CF flip ↓ |
|---|---|---|---|---|---|
| Logistic Regression | 0.779 ± 0.029 | 0.707 ± 0.025 | 0.150 ± 0.078 | 0.184 ± 0.080 | 0.029 ± 0.013 |
| LogReg + Reweighing | 0.778 ± 0.030 | 0.709 ± 0.026 | 0.072 ± 0.057 | 0.111 ± 0.056 | 0.021 ± 0.012 |
| Fairlearn ExpGrad (EO) | 0.690 ± 0.037 | 0.679 ± 0.040 | 0.100 ± 0.047 | 0.157 ± 0.062 | 0.029 ± 0.015 |
| XGBoost | **0.783 ± 0.032** | 0.693 ± 0.036 | 0.097 ± 0.031 | 0.140 ± 0.037 | 0.032 ± 0.020 |
| XGBoost + Reweighing | 0.781 ± 0.033 | 0.702 ± 0.046 | 0.079 ± 0.047 | 0.116 ± 0.047 | **0.010 ± 0.010** |
| LightGBM | 0.775 ± 0.027 | 0.689 ± 0.028 | 0.122 ± 0.051 | 0.180 ± 0.071 | 0.026 ± 0.017 |
| CatBoost | 0.764 ± 0.036 | 0.677 ± 0.027 | 0.077 ± 0.028 | 0.133 ± 0.054 | 0.017 ± 0.010 |
| TabNet | 0.669 ± 0.059 | 0.624 ± 0.041 | 0.135 ± 0.063 | 0.180 ± 0.071 | 0.199 ± 0.065 |
| MLP | 0.772 ± 0.029 | 0.698 ± 0.027 | 0.122 ± 0.060 | 0.182 ± 0.053 | 0.047 ± 0.018 |
| ResNet | 0.756 ± 0.036 | 0.687 ± 0.040 | 0.153 ± 0.059 | 0.181 ± 0.079 | 0.066 ± 0.028 |
| TabM (ICLR 2025) | 0.771 ± 0.025 | 0.691 ± 0.031 | 0.114 ± 0.076 | 0.160 ± 0.083 | 0.030 ± 0.020 |
| FT-Transformer | 0.768 ± 0.032 | 0.700 ± 0.040 | 0.134 ± 0.073 | 0.162 ± 0.067 | 0.055 ± 0.040 |
| FT-T + DP reg | 0.764 ± 0.036 | 0.685 ± 0.038 | 0.065 ± 0.048 | 0.116 ± 0.074 | 0.031 ± 0.016 |
| FT-T + EO reg | 0.764 ± 0.049 | 0.694 ± 0.055 | 0.085 ± 0.066 | 0.148 ± 0.064 | 0.023 ± 0.016 |
| CF-FTT (EO + CF) | 0.767 ± 0.044 | 0.699 ± 0.058 | **0.054 ± 0.038** | **0.101 ± 0.036** | 0.019 ± 0.010 |
| **CARE-FTT (ours)** | 0.762 ± 0.055 | 0.682 ± 0.053 | 0.071 ± 0.050 | 0.122 ± 0.048 | 0.019 ± 0.011 |

![German model comparison](figures/german_model_comparison.png)
![German ROC](figures/german_roc.png) ![German trade-off](figures/german_tradeoff.png)

**Reading the table honestly.** German Credit is small (150 test applicants), so AUC differences
of ±0.02 between the good models are inside one standard deviation. The GBDTs stay the most
accurate. TabNet clearly underperforms on 700 training rows. The fairness-regularised transformers
cut ΔDP / ΔEO roughly in half compared with the plain FT-Transformer, at no significant AUC cost.

### 6.1 Recourse (the novel part)

| Model | Validity | #changed | Cost male | Cost female | Gap F−M | \|Gap\| ↓ | Valid after retrain |
|---|---|---|---|---|---|---|---|
| FT-Transformer | 0.99 | 1.94 | 1.88 | 2.49 | 0.61 ± 0.28 | 0.61 ± 0.28 | 0.47 ± 0.29 |
| FT-T + EO reg | 1.00 | 1.93 | 2.06 | 2.13 | 0.07 ± 0.37 | 0.31 ± 0.18 | – |
| FT-T + Attn-CF (CAR-style) | 1.00 | 2.01 | 1.84 | 2.47 | 0.63 ± 0.33 | 0.63 ± 0.33 | – |
| FT-T + Recourse-parity only | 1.00 | 1.93 | 1.92 | 2.15 | 0.23 ± 0.41 | 0.32 ± 0.34 | – |
| CF-FTT (EO + CF) | 1.00 | 1.98 | 2.18 | 2.45 | 0.26 ± 0.38 | 0.36 ± 0.28 | 0.54 ± 0.28 |
| **CARE-FTT (ours)** | 0.99 | 2.05 | 2.18 | 2.32 | **0.14 ± 0.26** | **0.23 ± 0.18** | 0.50 ± 0.23 |

Full table, including unconstrained search, plausibility and immutable-feature violations:
[`results/german/recourse_summary.md`](results/german/recourse_summary.md).

![recourse gap by seed](figures/german_recourse_gap_by_seed.png)
![recourse cost by group](figures/german_recourse_cost_by_group.png)
![recourse features](figures/german_recourse_features.png)
![constraints matter](figures/german_constraint_ablation.png)
![robustness](figures/german_recourse_robustness.png)

Example advice from CARE-FTT for rejected test applicants
([`results/german/counterfactual_examples.md`](results/german/counterfactual_examples.md)):

| Applicant | P(approve) | Minimal actionable change that flips the decision |
|---|---|---|
| 133 | 0.79 | duration: 18 → 14 months |
| 719 | 0.61 | checking account: 0–200 DM → ≥ 200 DM |
| 674 | 0.79 | duration: 21 → 12 months |

(The decision threshold is chosen on validation for balanced accuracy, about 0.8 on German, which
is why applicants with P(approve) = 0.79 are still rejected.)

### 6.2 Ablation: which loss term does what (German, 10 seeds)

| Variant | Loss terms | AUC | ΔEO | CF flip | \|Recourse gap\| |
|---|---|---|---|---|---|
| FT-Transformer | – | 0.768 | 0.162 | 0.055 | 0.61 |
| + EO only | EO | 0.764 | 0.148 | 0.023 | 0.31 |
| + CF-consistency only | CF | 0.769 | 0.204 | **0.013** | – |
| + attention invariance only (CAR-style) | Att | 0.771 | 0.187 | 0.055 | 0.63 |
| + recourse parity only | Rec | 0.763 | 0.134 | 0.042 | 0.32 |
| CF-FTT | EO+CF | 0.767 | **0.101** | 0.019 | 0.36 |
| CARE w/o EO | CF+Rec | 0.750 | 0.125 | 0.025 | 0.40 |
| CARE w/o CF | EO+Rec | 0.756 | 0.130 | 0.032 | 0.32 |
| CARE + attention | EO+CF+Rec+Att | 0.765 | 0.122 | 0.021 | 0.39 |
| **CARE-FTT** | EO+CF+Rec | 0.762 | 0.122 | 0.019 | **0.23** |

![ablation](figures/german_ablation.png)

* Each term does what it targets: CF-consistency gives the lowest flip rate, EO + CF the lowest
  ΔEO, and only the configurations with the recourse term reach the lowest recourse gap.
* **Attention invariance (the CAR idea of Dong et al. 2026) did not help** on an FT-Transformer. It
  does not reduce the flip rate (0.055, same as no regulariser) or any group gap. Equal attention
  maps are not sufficient for equal outputs when the value vectors still encode sex. This answers
  gap G5 negatively for standard multi-head attention; FCorrTransformer's attention-light design may behave differently.

### 6.3 Statistical significance (paired Wilcoxon, 10 seeds, CARE-FTT minus model)

| vs. | AUC | ΔEO | CF flip | \|recourse gap\| |
|---|---|---|---|---|
| FT-Transformer | −0.007 (p=0.92) | −0.040 (p=0.06) | −0.037 (p=0.02)* | **−0.382 (p=0.004)\*\*** |
| FT-T + EO reg | −0.003 (p=0.38) | −0.026 (p=0.13) | −0.005 (p=0.31) | −0.086 (p=0.28) |
| CF-FTT (EO+CF) | −0.005 (p=0.77) | +0.021 (p=0.06) | −0.000 (p=0.79) | −0.130 (p=0.06) |
| LightGBM | −0.013 (p=0.56) | −0.057 (p=0.01)* | −0.007 (p=0.34) | – |
| XGBoost | −0.021 (p=0.28) | −0.018 (p=0.38) | −0.013 (p=0.16) | – |

All comparisons: [`results/german/significance.md`](results/german/significance.md).

## 7. Results: Adult (3 seeds)

| Model | AUC ↑ | Bal.Acc ↑ | ΔDP ↓ | ΔEO ↓ | CF flip ↓ | \|Recourse gap\| ↓ |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.900 ± 0.001 | 0.817 | 0.346 | 0.253 | 0.101 | – |
| LogReg + Reweighing | 0.890 ± 0.002 | 0.802 | 0.179 | 0.089 | 0.095 | – |
| XGBoost | **0.928 ± 0.002** | 0.843 | 0.322 | 0.215 | 0.032 | – |
| XGBoost + Reweighing | 0.922 ± 0.002 | 0.835 | 0.213 | 0.104 | 0.052 | – |
| LightGBM | 0.927 ± 0.003 | **0.844** | 0.312 | 0.205 | 0.030 | – |
| CatBoost | 0.928 ± 0.003 | 0.843 | 0.320 | 0.212 | 0.030 | – |
| TabNet | 0.910 ± 0.001 | 0.825 | 0.316 | 0.216 | 0.066 | – |
| TabM | 0.913 ± 0.001 | 0.827 | 0.320 | 0.219 | 0.055 | – |
| FT-Transformer | 0.915 ± 0.001 | 0.830 | 0.322 | 0.223 | 0.056 | 0.60 ± 0.10 |
| FT-T + EO reg | 0.901 ± 0.006 | 0.810 | **0.163** | **0.087** | 0.106 | 0.72 ± 0.10 |
| FT-T + Attn-CF only | 0.913 ± 0.001 | 0.829 | 0.320 | 0.220 | 0.048 | 0.55 ± 0.43 |
| FT-T + Recourse-parity only | 0.914 ± 0.001 | 0.830 | 0.332 | 0.232 | 0.055 | 1.13 ± 0.90 |
| CF-FTT (EO + CF) | 0.906 ± 0.003 | 0.815 | 0.188 | 0.099 | **0.011** | 0.81 ± 0.44 |
| **CARE-FTT (ours)** | 0.905 ± 0.003 | 0.815 | 0.183 | 0.100 | 0.013 | 0.62 ± 0.40 |

Full tables: [`results/adult/summary.md`](results/adult/summary.md),
[`results/adult/recourse_summary.md`](results/adult/recourse_summary.md).

![Adult model comparison](figures/adult_model_comparison.png)
![Adult recourse gap](figures/adult_recourse_gap_by_seed.png)

On Adult, **only about half (mean 49 %, 36–81 % across models and seeds) of rejected applicants have any actionable recourse**: income is driven
by marital status and relationship, which are immutable. Without constraints, 74 % of the
"explanations" would tell people to change their marital status, relationship, age or sex
(`figures/adult_constraint_ablation.png`). With 3 seeds, none of the Adult differences between
FT-T variants is significant (minimum attainable p = 0.25).

## 8. Comparison with the base papers

### 8.1 Qi Xin (2026), same protocol (German, 600/200/200, F1(bad) threshold, 10 random splits)

| Model | AUC (this repo) | AUC (paper) | Acc (this repo) | Acc (paper) | ΔApproval F−M (this repo) | ΔApproval F−M (paper) | ΔEO (this repo) | ΔEO (paper) |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.772 ± 0.026 | 0.7888 | 0.681 ± 0.041 | – | −0.122 ± 0.075 | – | 0.139 ± 0.071 | – |
| Decision Tree | 0.703 ± 0.024 | – | 0.637 ± 0.038 | – | −0.059 ± 0.056 | – | 0.120 ± 0.054 | – |
| Random Forest | **0.782 ± 0.026** | – | 0.707 ± 0.047 | – | −0.116 ± 0.083 | – | 0.168 ± 0.062 | – |
| XGBoost | 0.780 ± 0.026 | – | **0.718 ± 0.041** | – | −0.087 ± 0.067 | – | 0.135 ± 0.085 | – |
| LightGBM | 0.764 ± 0.034 | 0.7742 ± 0.0022 (5 seeds) | 0.689 ± 0.049 | 0.6550 | −0.094 ± 0.077 | −0.0846 | 0.149 ± 0.057 | 0.1000 |
| LightGBM + Reweighing | 0.769 ± 0.029 | 0.7804 | 0.708 ± 0.037 | – | **−0.056 ± 0.061** | −0.0642 | 0.114 ± 0.069 | – |
| LightGBM + EOpp thresholding | – | – | – | – | – | – | – | **0.0750** |
| TabM | 0.771 ± 0.028 | – | 0.677 ± 0.038 | – | −0.085 ± 0.051 | – | 0.118 ± 0.057 | – |
| FT-Transformer | 0.769 ± 0.027 | – | 0.706 ± 0.035 | – | −0.134 ± 0.065 | – | 0.159 ± 0.041 | – |
| **CARE-FTT (ours)** | 0.751 ± 0.030 | – | 0.679 ± 0.058 | – | −0.071 ± 0.065 | – | **0.102 ± 0.045** | – |

| Recourse | Feasible rate | Mean cost |
|---|---|---|
| Qi Xin 2026: action-constrained search on LightGBM, 6 actionable features (reported) | 78.64 % | 1.53 |
| This repo: gradient search on CARE-FTT, 12 actionable features | **99.4 ± 1.4 %** | 2.19 ± 0.58 |
| This repo: gradient search on FT-Transformer | 100 % | 1.68 ± 0.28 |

![base-paper comparison](figures/basepaper_comparison.png)

Our reproduction agrees with the paper: LightGBM's female-minus-male approval gap is −0.094 here
vs. −0.085 reported, reweighing shrinks it in both, and the AUCs are within about 1.5 standard
deviations. The paper used one split, and the spread over 10 splits (± 0.03 AUC, ± 0.07 approval
gap) shows how much single-split German Credit numbers can move. The recourse rates are *not*
directly comparable. We allow 12 actionable features where they allow 6, and our cost is measured
in quantile-normalised units. The difference is reported as a protocol difference, not a win.

### 8.2 Dong et al. (2026), FCorrTransformer + CAR

Their code and per-dataset numbers for German / Adult were not available, so we did not compare
numbers with them. Instead we implemented the core of their idea, **counterfactual attention
regularisation**, on the FT-Transformer ("FT-T + Attn-CF") and tested it under identical
conditions (§6.2). It left the counterfactual flip rate unchanged on German (0.055 → 0.055) and
only slightly lowered it on Adult (0.056 → 0.048), and it did not reduce the group gaps on either
dataset. Output-level CF-consistency did reduce the flip rate (German 0.055 → 0.013).

### 8.3 Positioning

![positioning](figures/positioning_vs_base_papers.png)

## 8.4 Limitations

* German Credit is small, so many differences are within noise. We report std and paired tests instead of single numbers.
* Adult has only 3 seeds (CPU budget), and λ_REC was tuned on German, so the Adult recourse result is inconclusive.
* The recourse gap is measured with one gradient-based generator. Another generator (e.g. DiCE, or Ezzeddine et al.'s RL method) could give different absolute costs.
* `sex` in German Credit is derived from `personal_status` (as in prior work). The dataset is from 1994 and has known coding issues.
* Recourse validity under retraining stays at about 50 % for all models (open problem).


## 9. Reproduce

```bash
pip install -r requirements.txt
python scripts/download_data.py german adult            # UCI first, verified GitHub mirrors as fallback
python scripts/run_experiments.py --dataset german --seeds 0 1 2 3 4 5 6 7 8 9 --threads 1 --robustness
python scripts/run_experiments.py --dataset adult  --seeds 0 1 2 --threads 1
python scripts/run_basepaper_protocol.py --seeds 0 1 2 3 4 5 6 7 8 9
(cd scripts && python run_tradeoff.py --dataset german --seeds 0 1 2 3 4)
python scripts/tune_lambdas.py --dataset german --seed 0          # (and --seed 1, --seed 2)
python scripts/make_report.py                                    # tables -> results/, figures -> figures/
```

`run_all.sh` lists the full sequence. German takes about 1–2 hours on 4 CPU cores. Adult takes
several hours, because the recourse loss needs double back-propagation.

**Tip:** run one process per core with `--threads 1`. Running several multi-threaded PyTorch
processes on the same cores makes everything 5–10× slower.

## 10. Repository layout

```
fairctt/
  data.py               loaders, preprocessing, actionability metadata, dataset statistics
  models/ft_transformer.py   FT-Transformer with soft categorical input + CLS attention read-out
  models/baselines_nn.py     MLP, ResNet, TabM wrapper
  models/baselines_sk.py     LR, XGBoost, LightGBM, CatBoost, TabNet, Fairlearn, reweighing
  fairness.py           metrics (AUC, ECE, ΔDP, DI, ΔEO, ΔEOpp, CF flip) + soft regularisers
  recourse_loss.py      recourse-parity loss and attention-invariance loss (novel part)
  train.py              trainer with the combined objective and fairness-aware model selection
  counterfactual.py     actionable counterfactual generator + recourse metrics
scripts/                experiments, base-paper protocol, λ tuning, trade-off sweep, report
results/                all raw per-seed CSVs and the aggregated tables (markdown + CSV)
figures/                all figures
docs/method.md          method details
```

## 11. References

* Qi Xin (2026). Explainable and Fair Credit Risk Scoring with Counterfactual Explanations: A Reproducible Evaluation on the German Credit Dataset (HELOC-Motivated). *J-INTECH*.
* P. Dong et al. (2026). Efficient and Interpretable Transformer for Counterfactual Fairness. *arXiv*.
* F. Ezzeddine et al. (2026). Fair Recourse for All: Ensuring Individual and Group Fairness in Counterfactual Explanations. *IEEE Transactions on Artificial Intelligence*.
* Martin et al. (2026). Hybrid FT-Transformer + TabNet for credit risk. Hartomo et al. (2025). Weighted-loss TabTransformer for credit scoring. *IEEE Access*. Yeo et al. (2025). Explainable AI in finance: a review. *Artificial Intelligence Review*.
* M. Kusner, J. Loftus, C. Russell, R. Silva (2017). Counterfactual Fairness. *NeurIPS*.
* Y. Gorishniy, I. Rubachev, V. Khrulkov, A. Babenko (2021). Revisiting Deep Learning Models for Tabular Data. *NeurIPS*.
* Y. Gorishniy, A. Kotelnikov, A. Babenko (2025). TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling. *ICLR*.
* S. Arik, T. Pfister (2021). TabNet: Attentive Interpretable Tabular Learning. *AAAI*.
* S. Wachter, B. Mittelstadt, C. Russell (2017). Counterfactual Explanations without Opening the Black Box. *Harvard JOLT*.
* B. Ustun, A. Spangher, Y. Liu (2019). Actionable Recourse in Linear Classification. *FAT\**.
* S. Upadhyay, S. Joshi, H. Lakkaraju (2021). Towards Robust and Reliable Algorithmic Recourse. *NeurIPS*.
* F. Kamiran, T. Calders (2012). Data preprocessing techniques for classification without discrimination. *KAIS*.
* A. Agarwal et al. (2018). A Reductions Approach to Fair Classification. *ICML*.
* R. K. Mothilal, A. Sharma, C. Tan (2020). Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations (DiCE). *FAccT*.

## License

MIT (code). The datasets are owned by their creators and distributed by UCI under CC BY 4.0. They
are downloaded at run time and are not included in this repository.
