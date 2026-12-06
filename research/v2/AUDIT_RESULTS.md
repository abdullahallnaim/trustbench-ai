# FARE-Audit: exploratory research extension (2026-12-06)

**Not a validated new algorithm or a manuscript ready for submission.** The original V2 FARE pilot remains intact. This extension changes the estimand from relative RMSE to normalized mean squared error (MSE); numbers are not directly comparable to the old pilot. See [frozen protocol](AUDIT_PROTOCOL.md).

## Abstract

Estimating post-deployment regression loss when labels are delayed is difficult, especially when corruption breaks the assumptions of covariate shift. We extend the TrustBench benchmark with a source-corruption-augmented loss regressor and a finite-population label-budget audit. The proposed sampling design stratifies by disagreement between clean and augmented loss predictors and model-response-weighted source support distance. A stratified difference estimator corrects the proxy mean with randomized target labels. Its conditional unbiasedness follows from standard survey sampling, not a new theorem. Eight public datasets (3,848 rows), two frozen regressors, three seeds, five held-out corruption families with two severities each, plus clean and concept-change controls yield 576 correlated target batches, including 480 stressed batches. On stress-only batches, corruption-augmented direct loss achieves 189.21 percentage points (pp) of normalized-MSE estimation MAE versus 223.09 for the strongest tested alternative (FARE signature, 15.2% lower); it does not win all datasets and performs poorly on clean controls. FARE-Audit marginally improves on ordinary loss-stratified residual correction at nominal 10% and 40% label budgets, but is worse at 20%. Label-free estimates are identical on 48 matched clean/concept-change pairs despite a mean absolute realized change of 206.39 pp. The results are exploratory and motivate a larger independent comparison, not superiority or priority claims.

## 1. Relation to earlier work and research gap

Direct loss estimation estimates per-example loss in the absence of target labels; it assumes predictable source losses and cannot resolve arbitrary concept drift (NannyML documentation [1]). Importance weighting can transfer source risk under covariate shift and overlap [2]. PAPE addresses unlabeled binary classification [3], not this regression estimand. Active testing [4] already establishes sample-efficient, bias-corrected evaluation including regression. Prediction-powered inference [5] and StratPPI [6] already combine automated proxies with small labeled samples and stratification. Consequently, using a difference estimator or stratified sampling is **not** scientific novelty by itself.

Our narrower candidate contribution is the source-corruption-conditioned *disagreement/support* stratification, alongside controlled leave-one-corruption-family-out comparison and a paired non-identifiability demonstration. Whether the exact combination is new or useful requires a systematic search and independent evidence. The root README retains the original 31 references and V2 research README retains its bibliography. Relevant extension references are below.

## 2. Method

Let f be the frozen regressor, s its clean calibration MSE (floor 1e-12), and l_i=(y_i-f(x_i))^2/s. The target is R=mean(l_i) over the finite target batch, not population risk. The augmented direct-loss model m_i uses labeled *source* calibration rows with synthetic corruptions, omitting the entire family held out for evaluation. The clean loss model c_i uses only uncorrupted calibration rows. Both models are fixed extra-trees regressors. A support distance d_i is the nearest-training distance after training-median imputation, training-scale normalization, missing flags and weighting each feature/indicator by sqrt(response_weight). Use score q_i=(rank(|m_i-c_i|)+rank(d_i))/(2N). Partition sorted scores into three near-equal strata; sample without replacement with positive proportional allocations (minimum two per stratum where possible). The primary candidate uses no target labels to decide strata or budgets.

Estimator: mean(m_i) + sum_h (N_h/N) mean_{i in S_h}(l_i-m_i). Conditional on fixed target population and design, every within-stratum sample mean is unbiased for its stratum residual mean. Summing yields E[estimate]=R. Independence of draws across strata gives variance sum_h (N_h/N)^2*(1-b_h/N_h)*S_h^2/b_h, with S_h^2 the finite population residual variance (denominator N_h-1). Census strata have zero variance. This standard finite-population identity holds even with inaccurate proxies or concept change, assuming selected labels are observed and accurate. It does not establish confidence coverage or unbiasedness after square rooting or clipping. Estimate may be negative. The reported root conditional design variance is computed with all revealed losses for evaluation only, not an operational uncertainty estimate. `corrected_estimate` implements the estimator using only sampled losses; enumeration tests verify its expectation and variance.

## 3. Experimental design and data

The protocol was written before execution. Eight packaged datasets were selected for availability, not favorable outcomes. Diabetes (442), STAR98 (303), Diamonds (1,800), MPG (234), Penguins (342), Old Faithful (272), Engel (235), Grunfeld (220). MPG uses manufacturer/model groups; Grunfeld uses firm groups. Diamonds uses a fixed sample after dropping zero-dimensional and duplicate numeric records; Penguins drops missing selected features. All other row splits may retain dependence or fail to represent genuine temporal change. Group-aware partitions may differ in size. Seeds 607, 701, 809. No natural deployment shifts or construction-specific dataset were obtained; network access to UCI failed. Source packages and features/fingerprints are recorded in generated summary and raw output.

## 4. Results

### 4.1 Label-free estimators (480 stress-only batches)

| Method | Dataset-macro MAE (pp of clean calibration MSE) |
|---|---:|
| No change | 266.00 |
| Clean direct loss | 259.66 |
| kNN loss | 262.77 |
| Clipped logistic density-ratio loss | 246.70 |
| Output Wasserstein | 243.46 |
| FARE signature | 223.09 |
| Corruption-augmented direct loss | **189.21** |

The augmented proxy wins on six of eight datasets, not STAR98 or Grunfeld. Median absolute error across the 480 batches is 85.62 pp for augmented DLE vs 61.91 for importance weighting; extreme errors strongly affect means. Clean controls have augmented-DLE MAE 107.10 pp compared with 29.16 for importance weighting. Thus the method is not a generally better estimator, and a clean-versus-shift gate is a possible future study, not an evaluated solution. No statistical significance or real-world external validity claim is made.

### 4.2 Budgeted audit (stress-only)

| Nominal budget | Random labels | Uniform residual | Loss-quantile strata | Disagreement/support strata |
|---|---:|---:|---:|---:|
| 10% | 177.89 | 175.97 | 164.05 | **163.04** |
| 20% | 123.98 | 122.64 | **115.75** | 116.33 |
| 40% | 76.81 | 75.97 | 70.63 | **70.57** |

Values are dataset-macro means of within-batch root conditional design variance, in percentage points of clean calibration MSE. Actual budgets use ceil(fraction*N), minimum six (actual label counts: 6–36, 10–72, and 19–144 respectively). Stratification is promising versus uniform sampling but the proposed score offers only tiny gains over loss stratification at 10% and 40%, and loses at 20%. At 10%, it wins against loss strata on Diabetes and Engel, not the other six datasets. Outlier family is where the proposed score has the clearest advantage; this is exploratory and must not be post-hoc promoted to a confirmed hypothesis. No independence or significance assumption is made for batches.

### 4.3 Concept-change control

For each of 48 frozen-model/split pairs, retain exactly the same clean features and predictions and shift labels by 0.75 training-target SD. Maximum difference between the seven label-free estimates on matched pairs is 0.00; mean absolute difference in realized normalized MSE is 206.39 pp. This is a concrete demonstration that feature-only estimation cannot identify an unrestricted change in the labeling mechanism. Random target labels can reveal such change, but their cost and noise remain relevant. This is a synthetic counterexample, not evidence of actual concept drift.

## 5. Limitations and next steps

The primary design is not yet superior to the strongest stratified baseline. The clean proxy is a lightweight DLE-style implementation, not the official NannyML method; density ratio is approximate and clipped; there are no active-testing LURE/StratPPI implementations, formal inference, realistic temporal shifts or independent replication. Source-augmentation scenarios overlap heavily and severe measurement corruption may produce physically impossible values. The macro means are sensitive to small calibration MSE. More datasets and larger independent batches, support-score and missingness ablations, equal-cost active testing/StratPPI comparisons, a preregistered metric and paired cluster-level uncertainty are needed before publication. The design variance comparison is exact conditional on the simulated batch, not an actual deployment confidence interval. Actual sample costs are simplified to equal cost per label. Verify dataset licenses, attribution and independent reproducibility. Do not claim any guarantee or publication acceptance. Human researchers must understand, validate and contribute substantively to the work and disclose AI assistance according to venue policy.

## 6. Reproduce and explore

From the repository root:

```sh
pip install -r requirements-research.txt -r requirements-dev.txt
python -m pytest -q
python -m trustbench.audit --out research/v2/audit_raw.json
python -m trustbench.build_audit_site
```

Combined tests: 22 passed locally. 576 batch records retained in raw JSON; summary is generated from raw records. The GitHub branch contains a rounded aggregate snapshot and standalone [dashboard](../../site/audit.html); running the commands reconstructs full precision results and the dashboard. SHA-256 of local raw JSON: `6bf3f431e776e340dbf65eba9da2e677ad2d18b78d3624064b40548e53ba36c1` (exact environment-dependent). SHA-256 of protocol before run: `a568dd8a09c6e3218b84914317beae4c1d306b0225b544b9dc6dda86106d00e7`. Full dependencies fresh installation, hosted CI and Pages deployment have not been verified.

## 7. Additional references

1. NannyML. [Estimation of performance of the monitored model](https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html).
2. Sugiyama, M., Krauledat, M., Müller, K.-R. (2007). [Covariate Shift Adaptation by Importance Weighted Cross Validation](https://www.jmlr.org/papers/v8/sugiyama07a.html). JMLR 8, 985–1005.
3. Białek, J. et al. [Estimating Model Performance Under Covariate Shift Without Labels](https://arxiv.org/abs/2401.08348).
4. Kossen, J., Farquhar, S., Gal, Y., Rainforth, T. (2021). [Active Testing: Sample-Efficient Model Evaluation](https://proceedings.mlr.press/v139/kossen21a.html). ICML, PMLR 139, 5753–5763.
5. Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., Zrnic, T. (2023). [Prediction-powered inference](https://doi.org/10.1126/science.adi6000). Science 382, 669–674.
6. Fisch, A., Maynez, J., Hofer, R. A., Dhingra, B., Globerson, A., Cohen, W. W. (2024). [Stratified Prediction-Powered Inference for Effective Hybrid Evaluation of Language Models](https://arxiv.org/abs/2406.04291). NeurIPS 37.
7. plotnine. [Packaged datasets](https://plotnine.org/reference/).
8. statsmodels. [Engel](https://www.statsmodels.org/stable/datasets/generated/engel.html) and [Grunfeld](https://www.statsmodels.org/stable/datasets/generated/grunfeld.html) dataset documentation.
