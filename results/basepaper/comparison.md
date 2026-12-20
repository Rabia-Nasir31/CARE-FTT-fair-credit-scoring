## Predictive performance and fairness (German Credit, 600/200/200, F1(bad) threshold)

| Model | AUC (ours, 10 splits) | AUC (Qi Xin 2026) | Acc (ours, 10 splits) | Acc (Qi Xin 2026) | ECE (ours, 10 splits) | ECE (Qi Xin 2026) | ΔApproval (F−M) (ours, 10 splits) | ΔApproval (F−M) (Qi Xin 2026) | ΔEO (ours, 10 splits) | ΔEO (Qi Xin 2026) | CF flip (ours, 10 splits) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.772 ± 0.026 | 0.7888 | 0.681 ± 0.041 | – | 0.072 ± 0.021 | – | -0.122 ± 0.075 | – | 0.139 ± 0.071 | – | 0.019 ± 0.015 |
| Decision Tree | 0.703 ± 0.024 | – | 0.637 ± 0.038 | – | 0.108 ± 0.017 | – | -0.059 ± 0.056 | – | 0.120 ± 0.054 | – | 0.000 ± 0.000 |
| Random Forest | 0.782 ± 0.026 | – | 0.707 ± 0.047 | – | 0.062 ± 0.014 | 0.0473 | -0.116 ± 0.083 | – | 0.168 ± 0.062 | – | 0.042 ± 0.014 |
| XGBoost | 0.780 ± 0.026 | – | 0.718 ± 0.041 | – | 0.088 ± 0.032 | – | -0.087 ± 0.067 | – | 0.135 ± 0.085 | – | 0.035 ± 0.018 |
| LightGBM | 0.764 ± 0.034 | – | 0.689 ± 0.049 | 0.6550 | 0.087 ± 0.037 | – | -0.094 ± 0.077 | -0.0846 | 0.149 ± 0.057 | 0.1000 | 0.029 ± 0.024 |
| LightGBM + Reweighing | 0.769 ± 0.029 | 0.7804 | 0.708 ± 0.037 | – | 0.093 ± 0.035 | – | -0.056 ± 0.061 | -0.0642 | 0.114 ± 0.069 | – | 0.017 ± 0.018 |
| TabM | 0.771 ± 0.028 | – | 0.677 ± 0.038 | – | 0.086 ± 0.028 | – | -0.085 ± 0.051 | – | 0.118 ± 0.057 | – | 0.029 ± 0.013 |
| FT-Transformer | 0.769 ± 0.027 | – | 0.706 ± 0.035 | – | 0.097 ± 0.029 | – | -0.134 ± 0.065 | – | 0.159 ± 0.041 | – | 0.036 ± 0.024 |
| CF-FTT (EO+CF) | 0.749 ± 0.035 | – | 0.669 ± 0.056 | – | 0.090 ± 0.033 | – | -0.065 ± 0.086 | – | 0.127 ± 0.052 | – | 0.027 ± 0.023 |
| CARE-FTT (ours) | 0.751 ± 0.030 | – | 0.679 ± 0.058 | – | 0.075 ± 0.023 | – | -0.071 ± 0.065 | – | 0.102 ± 0.045 | – | 0.019 ± 0.024 |
| LightGBM + EOpp thresholding (paper only) | – | – | – | – | – | – | – | – | – | 0.0750 | – |

## Recourse for rejected applicants

| Recourse generator | Feasible recourse rate | Mean cost | #features changed | Immutable violations |
|---|---|---|---|---|
| action-constrained search on LightGBM (Qi Xin 2026, reported) | 0.7864 | 1.5298 | – | – |
| gradient CF on CARE-FTT (ours) (this repo) | 0.994 ± 0.014 | 2.193 ± 0.580 | 1.98 ± 0.44 | 0.001 ± 0.002 |
| gradient CF on CF-FTT (EO+CF) (this repo) | 0.976 ± 0.072 | 2.110 ± 0.404 | 1.92 ± 0.31 | 0.000 ± 0.000 |
| gradient CF on FT-Transformer (this repo) | 1.000 ± 0.000 | 1.681 ± 0.284 | 1.74 ± 0.25 | 0.000 ± 0.000 |
