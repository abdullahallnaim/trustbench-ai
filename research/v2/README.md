# TrustBench AI V2: FARE research track

**Status: exploratory pilot, not a validated method, not a submitted paper.** This branch extends the original V1 research artifact without replacing its results. FARE (Feature-Aware Reliability Estimation) is a working name, not a verified unique name or a priority claim.

## Abstract

When target labels are delayed, traditional input-distribution alarms may provide a poor estimate of realized predictive loss. We investigate a source-calibrated signature that combines response-weighted marginal Jensen–Shannon divergence, weighted rank-dependence changes, and prediction-output shift. A leave-one-corruption-family-out protocol tests unseen synthetic measurement perturbations using disjoint target rows. In an exploratory study on Diabetes and STAR98, three regressors, five seeds, five corruption families and three severity levels yield 450 held-out target-batch evaluations and seven comparison methods. Full FARE attains a pooled absolute estimation error of 11.57 percentage points (pp), worse than the strongest tested baseline, calibrated output shift (10.75 pp). Adding the dependence channel improves the candidate's own ablation (11.89 to 11.57 pp). Results do not establish scientific novelty or superiority. The pilot motivates a preregistered, independently validated study of failure estimation rather than a claimed solution.

## 1. Research problem and literature position

The aim is to estimate the realized RMSE of a frozen regression model on a batch whose labels are unavailable at scoring time. This is not individual failure prediction and it is not guaranteed under arbitrary shifts.

Prior work includes:
- Białek et al., [Estimating Model Performance under Covariate Shift without Labels](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ebd8a977883fd8d5bccf9575e873ce75-Abstract-Conference.html), NeurIPS 2025 (PAPE, classification).
- NannyML, [Performance estimation](https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html), direct loss estimation for regression. Our simple ExtraTrees comparator is a DLE-style baseline, not the official implementation.
- Garg et al., [Leveraging Unlabeled Data to Predict Out-of-Distribution Performance](https://arxiv.org/abs/2201.04234), ICLR 2022.
- Chen et al., [MANDOLINE: Model Evaluation under Distribution Shift](https://proceedings.mlr.press/v139/chen21i.html), ICML 2021.
- Guillory et al., [Predicting With Confidence on Unseen Distributions](https://openaccess.thecvf.com/content/ICCV2021/html/Guillory_Predicting_With_Confidence_on_Unseen_Distributions_ICCV_2021_paper.html), ICCV 2021.
- Rabanser et al., [Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift](https://proceedings.neurips.cc/paper_files/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html), NeurIPS 2019.
- Rosenfeld and Garg, [(Almost) Provable Error Bounds Under Distribution Shift via Disagreement Discrepancy](https://papers.neurips.cc/paper_files/paper/2023/hash/5bacb12bf81e98e2ee0eed953a23c656-Abstract-Conference.html), NeurIPS 2023.
- scikit-learn, [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html).

The V1 root README retains the original 31-reference literature review. Existing work already covers performance estimation, synthetic-shift calibration, importance weighting and dependence monitoring. A systematic search for model-aware drift, dependence/copula monitoring, and label-free regression estimators is required before claiming scientific priority. Generic feature-weighted drift is not a new algorithm.

## 2. Candidate contribution and mathematical specification

For a frozen regressor f and source training features R, define feature weights proportional to RMS prediction change when one feature is permuted on R; normalize to sum one, with uniform fallback. For an unlabeled target batch T, the four features are:

1. Mean marginal Jensen–Shannon divergence (JSD), including a missing-value bin.
2. Response-weighted JSD: sum_j w_j JSD_j.
3. Weighted rank-dependence change: sum_(i<j) sqrt(w_i w_j) |rho_R(i,j)-rho_T(i,j)| / (2 sum_(i<j) sqrt(w_i w_j)), with zero denominator mapped to zero. Spearman correlations use reference medians to impute missingness.
4. Wasserstein distance between f(R) and f(T), divided by source prediction standard deviation (floor 1e-8).

Fit standardized Ridge(alpha=1) on source calibration corruption signatures and their labeled loss values. Estimate 100*(RMSE_target / RMSE_clean_calibration - 1), clipped below at -100%. This percentage change is relative to clean source calibration error, not a counterfactual clean target error. Target labels are only revealed for evaluation. Absolute estimation errors are in percentage points. There is no calibrated failure probability or universal guarantee.

Candidate differentiators (hypotheses, not verified first-of-kind claims):
- Model-response-sensitive dependence and marginal drift signature, with output shift as a separate channel.
- Marginal-preserving partial column shuffle as a controlled corruption: preserves the exact marginal multiset while altering row associations. Can affect X-Y as well as X-X dependence; not guaranteed covariate shift.
- Separate target rows and held-out corruption families with matched corruptions across models, fixed baselines and ablation. The central question is whether the dependence channel adds predictive value beyond simpler measures.

A model cannot identify arbitrary changes in Y|X from unlabeled X alone. Do not imply that FARE can.

## 3. Exploratory protocol

- Datasets: Diabetes (442 rows, 9 predictors) and STAR98 (303 district aggregates, 7 predictors), as loaded by V1. No raw data redistribution.
- Models: Ridge, Random forest, Hist gradient boosting. Fixed V1 model settings.
- Seeds: 101, 211, 307, 401, 503. Disjoint training, labeled calibration and target splits within each seed. Repeated seeds overlap.
- Five families, three severities each: noise (.25,.5,1), missing (.05,.15,.30), outlier (.02,.05,.10), additive shift (.5,1,2), partial shuffle (.25,.5,1). Calibration and target draws differ; within a split they are paired across models.
- For each family, fit the meta-estimator using 12 source calibration conditions from the other four families. Evaluate the three held-out-family conditions on disjoint target rows. Source-only direct loss regression fits ExtraTrees to clean calibration squared residuals. No test-label tuning.
- Baselines: no change, calibrated mean JSD, calibrated weighted JSD, calibrated prediction-output shift, simple direct-loss regression, and FARE with dependence removed. Full FARE is the seventh method. Each uses the same reference outcome; proxy regressors share the same calibration protocol.
- 2 x 3 x 5 x 5 x 3 = 450 correlated target-batch outcomes, seven estimates per outcome. Not 450 independent observations. Primary pilot metric: mean absolute estimation error (pp); secondary signed bias. No statistical significance claim.

## 4. Measured pilot results

| Method | MAE (pp) | Signed bias (pp) |
|---|---:|---:|
| No change | 11.52 | -6.43 |
| Mean JSD | 12.35 | 2.77 |
| Weighted JSD | 11.06 | 1.40 |
| Output shift | **10.75** | 2.26 |
| Simple direct loss | 11.55 | -5.89 |
| FARE without dependence | 11.89 | 1.82 |
| FARE full | 11.57 | 0.39 |

Full FARE is 0.82 pp worse than the best tested baseline, and improves over its own ablation by 0.32 pp. The candidate's pooled bias is smaller, but offsetting errors may cancel. On Diabetes, full FARE is 14.41 pp versus weighted JSD 12.88; on STAR98 it is 8.73 versus no-change 7.87. The candidate does not consistently improve across families. These negative results are part of the research record. [Aggregate results](summary.json) include dataset/family MAE and bias rounded to eight decimals; run the experiment to reconstruct all raw per-condition estimates. [V2 dashboard source](../../site/v2.html) embeds these measured aggregates.

## 5. Confirmatory research plan (proposed after this pilot, not preregistered)

1. Perform a systematic prior-art and project-name search; obtain domain expert/supervisor feedback and narrow the novelty claim before submission.
2. Expand to at least ten appropriately licensed regression datasets including engineering (e.g., UCI concrete and building energy), education and other domains. Freeze development versus untouched confirmatory tasks; use group/time-aware splits where justified.
3. Compare official DLE where compatible, density-ratio-weighted source loss with overlap diagnostics, output shift, simpler drift baselines, and weighted/unweighted dependence detectors. Tune exclusively on development/source labels.
4. Freeze the algorithm, severity grid, feature selection, estimator hyperparameters, metric and a minimum practically important effect before final evaluation. Include natural temporal/site shifts with delayed labels, marginal-preserving controls and a concept-shift counterexample.
5. Evaluate macro-average over independent datasets and paired dataset-level differences, uncertainty with appropriate cluster-aware resampling, failure-case analysis, sample size and runtime. Do not pool correlated batches as independent replicates.
6. Investigate an out-of-support abstention policy with risk-coverage curves. This is a proposed extension, not a current feature.
7. Report both improvements and failures, full code, environment, seeds, raw outputs, dataset licenses and AI assistance. Researchers must understand and independently verify the methods; publication and authorship depend on genuine contributions and venue rules.

## 6. Reproduce

Use the pinned V1 environment; from the repository root run:

    python -m pytest -q
    python -m trustbench.fare --out research/v2/pilot.json

The local combined suite passed 17 tests (11 original + 6 new). The raw JSON is regenerated by the second command. The dashboard is standalone HTML with precomputed aggregate pilot data, not browser-based training. The V1 Pages deployment is unchanged. V2 is not deployed, peer reviewed or publication ready.
