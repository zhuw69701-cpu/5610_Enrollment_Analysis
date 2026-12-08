# Results summary: online-learning dropout early-warning model

_Generated 2026-12-08 16:43_

## Data
- n = **1200**, dropout prevalence **38.4%**; train/test = 960/240.
- Removed empty columns: father_education, extra_col_29, extra_col_30.
- Excluded for target leakage: **dislike_most_text, dropout_reason, ever_dropped_out, improvements_suggested_text, like_most_text, overall_feeling_text, problems_faced_text** (univariate CV-AUC: ever_dropped_out=1.000, overall_feeling_text=0.979, dislike_most_text=0.979, like_most_text=0.977, improvements_suggested_text=0.976, problems_faced_text=0.975, dropout_reason=0.545).

## Reliability of survey scales
| scale | items | n | cronbach_alpha | alpha_ci_low | alpha_ci_high | mean_inter_item_r | first_eigen_share |
|---|---|---|---|---|---|---|---|
| Engagement | 5 | 1200 | 0.953 | 0.945 | 0.960 | 0.803 | 0.843 |
| Learning experience | 5 | 1200 | 0.947 | 0.937 | 0.956 | 0.784 | 0.828 |
| Technical burden | 2 | 1200 | 0.918 | 0.904 | 0.933 | 0.849 | 0.924 |

## Inferential logistic regression (OR per +1 SD)
- Maximum likelihood; McFadden R² = 0.723, Nagelkerke R² = 0.840, LR χ²(8) = 1155.07, p = 4.88e-244.
- Engagement index: OR = 0.26 [0.18, 0.39], p = 2.63e-11
- Technical burden: OR = 4.15 [3.07, 5.62], p = 3.21e-20
- Study hours / week: OR = 0.54 [0.38, 0.75], p = 0.000278
- Academic performance change: OR = 0.42 [0.30, 0.59], p = 7.63e-07
- Max VIF = 5.43; condition number = 9.5.

## AIC forward selection and logistic diagnostics
- AIC-selected terms: engagement_index, tech_burden, perf_change, hours_week, experience_index.
| model | n | predictors | loglik | AIC | BIC |
|---|---|---|---|---|---|
| full main-effects | 1200 | 8 | -221.744 | 461.489 | 507.299 |
| AIC-selected main-effects | 1200 | 5 | -222.683 | 457.365 | 487.906 |

### Focused interaction LR tests
The focused models share the selected controls and retain both component main effects.
These comparisons follow data-driven selection and are exploratory.
- engagement_index × tech_burden: LR χ²(1) = 0.84, raw p = 0.359, Holm p across focused tests = 0.359.
- engagement_index × perf_change: LR χ²(1) = 9.19, raw p = 0.00243, Holm p across focused tests = 0.00486.

Residuals are saved for the AIC-selected main-effects model.

## Exploratory interactions in the full main-effects model
- Valid tests: 28/28; Holm-adjusted p < 0.05: 5.
- See Table 34 (logit_interaction_lr) for estimates and adjusted p-values.
- hours_week × age: LR χ²(1) = 17.67, Holm-adjusted p = 0.000737.
- engagement_index × age: LR χ²(1) = 13.44, Holm-adjusted p = 0.00663.
- experience_index × age: LR χ²(1) = 10.83, Holm-adjusted p = 0.0259.
- engagement_index × perf_change: LR χ²(1) = 10.31, Holm-adjusted p = 0.0331.
- age × education_ord: LR χ²(1) = 10.08, Holm-adjusted p = 0.0359.

## Model selection: repeated nested CV (corrected 95% CI)
| model | mean | sd | ci_low | ci_high | folds |
|---|---|---|---|---|---|
| Random forest | 0.986 | 0.008 | 0.972 | 1.000 | 5 |
| Gradient boosting | 0.985 | 0.003 | 0.979 | 0.991 | 5 |
| SVM (RBF) | 0.980 | 0.012 | 0.958 | 1.003 | 5 |
| Elastic-net logit | 0.973 | 0.012 | 0.950 | 0.995 | 5 |
| Logistic (L2) | 0.972 | 0.011 | 0.952 | 0.992 | 5 |
| Baseline (prior) | 0.500 | 0.000 | 0.500 | 0.500 | 5 |

**Selected model: Random forest**

## Hold-out test (calibrated model)
- ROC-AUC = **0.984** (DeLong 95% CI 0.974–0.995)
- ROC_AUC: 0.984 [0.973, 0.994]
- PR_AUC: 0.977 [0.961, 0.990]
- Brier: 0.051 [0.031, 0.070]
- Brier_skill: 0.783 [0.703, 0.867]
- LogLoss: 0.173 [0.117, 0.229]
- ECE: 0.038 [0.029, 0.072]
- KS: 0.881 [0.826, 0.940]
- Balanced_acc: 0.906 [0.871, 0.939]
- Sensitivity: 0.967 [0.924, 1.000]
- Specificity: 0.845 [0.784, 0.899]
- Precision: 0.795 [0.736, 0.858]
- F1: 0.873 [0.832, 0.914]
- MCC: 0.791 [0.723, 0.861]
- Cohen_kappa: 0.780 [0.705, 0.854]
- Threshold (F2, chosen on OOF training predictions) = 0.11
- Calibration slope = 1.06, CITL = -0.11, Hosmer–Lemeshow χ²(8) = 5.86, p = 0.663

## Cost-sensitive threshold scenarios
False-positive cost is one unit; false-negative costs are hypothetical.
Cost cutoffs were selected using training OOF predictions.
| rule | cost_FN | cost_FP | threshold | oof_cost | test_contacts | test_TP | test_FP | test_FN | test_TN | test_cost |
|---|---|---|---|---|---|---|---|---|---|---|
| cost-minimizing | 1 | 1 | 0.542 | 61 | 90 | 82 | 8 | 10 | 140 | 18 |
| F2 | 1 | 1 | 0.110 | 87 | 112 | 89 | 23 | 3 | 125 | 26 |
| cost-minimizing | 2 | 1 | 0.243 | 88 | 105 | 88 | 17 | 4 | 131 | 25 |
| F2 | 2 | 1 | 0.110 | 97 | 112 | 89 | 23 | 3 | 125 | 29 |
| cost-minimizing | 5 | 1 | 0.045 | 121 | 121 | 92 | 29 | 0 | 119 | 29 |
| F2 | 5 | 1 | 0.110 | 127 | 112 | 89 | 23 | 3 | 125 | 38 |

## Trust diagnostics
- Label-permutation test: CV-AUC 0.987 vs null 0.493; p = 0.0323
- Temporal validation (train on earliest 80%, test on latest 20%): AUC 1.000 [1.000, 1.000]

## Top risk drivers (permutation importance)
1. Connectivity issues: ΔAUC = 0.0179 ± 0.0030
2. Technical problems: ΔAUC = 0.0125 ± 0.0030
3. Live-class participation: ΔAUC = 0.0080 ± 0.0026
4. Regular login: ΔAUC = 0.0063 ± 0.0018
5. Age: ΔAUC = 0.0052 ± 0.0021
6. Academic performance change: ΔAUC = 0.0048 ± 0.0018
7. Completes quizzes: ΔAUC = 0.0037 ± 0.0029
8. Study hours / week: ΔAUC = 0.0032 ± 0.0008