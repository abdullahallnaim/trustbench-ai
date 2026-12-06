# Independent-dataset validation of FARE-Audit

**Status: measured exploratory external-task validation, not evidence of a publishable novel algorithm.** Date: 2026-12-06. The candidate score was frozen from the earlier eight-dataset study. This extension evaluates it on ten additional, previously unused tasks. The protocol was specified before executing the run, but was not registered in an external registry and this is not independent replication by another investigator.

## Abstract

We evaluate a corruption-aware finite-population regression-risk audit against stronger research baselines on ten new historical datasets, including seven chronological and one group-disjoint split design. Two regressors, two seeds, five held-out synthetic corruption families plus uncorrupted historical holdouts yield 240 target-batch outcomes. Each method is evaluated at three matched nominal label budgets with 96 Monte Carlo draws per batch and budget. We execute the upstream LURE estimator with a fixed source-derived acquisition surrogate, verify the fixed-lambda PPI point estimate against the author code, and include a fixed-lambda PPAT-inspired centered-LURE comparator. The original FARE-Audit score is unchanged. At the primary 20% budget on stressed batches, its dataset-macro arithmetic mean sampling RMSE is 229.25 pp versus 231.05 for ordinary loss-stratified correction and 226.45 for LURE. The paired dataset geometric RMSE ratio versus loss strata is 1.014 (exploratory dataset-block bootstrap 95% interval 0.981–1.063, 7 wins / 3 losses, two-sided sign-test p=0.344). The candidate does not demonstrate superiority. Approximate 95% finite-population normal intervals under-cover on these heavy-tailed finite pools. Results narrow the claim to an empirical investigation of model-aware sampling, not a validated novel risk estimator.

## 1. Data and experimental design

See [prospectively specified protocol](VALIDATION_PROTOCOL.md) for frozen seeds, features, corruptions, methods and primary endpoint. Dataset row counts before within-partition caps:

| New dataset | Rows | Split | Target |
|---|---:|---|---|
| Midwest | 437 | State-group disjoint | County poverty percentage |
| Fertility | 204 | Random cross-sectional | 2010 fertility rate from historic predictors |
| Mammal sleep | 83 | Random cross-sectional | Total sleep hours |
| Macrodata | 202 | Chronological | Quarterly GDP percentage change |
| Mauna Loa CO2 | 2,225 | Chronological | Weekly CO2 concentration |
| El Nino | 732 | Chronological | Sea surface temperature |
| Economics | 574 | Chronological | Median unemployment duration |
| Texas housing | 7,986 | Chronological | Log median home price |
| Meat production | 960 | Chronological | Beef production |
| Sunspots | 309 | Chronological | Solar activity |
| Total | 13,712 | 10 distinct new tasks | |

This adds ten distinct tasks to the prior eight (18 distinct dataset names in the research program); datasets are not necessarily statistically independent (e.g., related US economic series). Historical holdouts are not validated live deployments. There are 200 stressed and 40 uncorrupted holdout batches. The three matched budgets (10%, 20%, 40%) use actual label counts 6–24, 6–48 and 7–96 respectively. Across six methods this yields 414,720 Monte Carlo estimates, *not* independent scientific observations. All 240 batch records, source links, split indices, fingerprints and package versions are retained. The validation uses the same normalized MSE estimand as the prior FARE-Audit extension, not the original FARE RMSE pilot. Numerical normalization by clean calibration MSE can produce very large percentage-point errors for certain tasks. Texas housing is built-environment-adjacent; UCI concrete/construction data could not be downloaded in the offline environment.

## 2. Comparator fidelity and scientific novelty

- **LURE (official estimator method):** the `FancyUnbiasedRiskEstimator` class from Kossen et al.'s [official Active Testing repository](https://github.com/jlko/active-testing/blob/main/activetesting/risk_estimators.py) is executed on sampled loss arrays through a minimal adapter. The acquisition uses a fixed positive Plackett–Luce proposal based on a source-trained second-moment regressor, not the full author's adaptive acquisition pipeline. The upstream Git blob and MIT notice are in [THIRD_PARTY_LURE.md](THIRD_PARTY_LURE.md).
- **Fixed-lambda PPI (upstream point estimate parity):** the fixed-lambda branch from [ppi_py](https://github.com/aangelopoulos/ppi_py/blob/main/ppi_py/ppi.py) is extracted with its two helpers, and numerically verified on the same uniform samples and full-pool predictions. The point estimator is algebraically the uniform residual correction when lambda=1. The author's IID confidence intervals and PPI++ adaptive-lambda package were not executed. See [THIRD_PARTY_PPI.md](THIRD_PARTY_PPI.md).
- **StratPPI-inspired:** loss-quantile strata with proportional allocation and a fixed-lambda finite-pool difference estimator; not the complete Fisch et al. method with optimal allocation/power tuning.
- **PPAT-inspired:** Ashouritaklimi et al. (NeurIPS 2026) combine LURE with centered loss proxies and adaptive acquisition. We evaluate the centered LURE point estimator at lambda=1 with a frozen source moment surrogate and positive sequential sampling, not the full published adaptive posterior updates, lambda optimization or confidence procedure.
- **Original FARE-Audit:** fixed disagreement/support strata, equal-cost matched budgets and fixed source-calibrated proxy. The conventional difference estimator is not new. Active Testing, PPI, StratPPI, PPAT and recent Pro-Active Inference overlap significantly with our objective. A plausible narrow contribution is comparison of the corruption-conditioned disagreement/support score under unseen measurement corruption and chronological holdout. The present evidence does not establish that score as novel or superior. Do not claim invention of label-efficient evaluation, control-variate risk estimation or stratified sampling.

## 3. Measured results

### 3.1 Stress-only macro sampling RMSE (pp of clean calibration MSE)

| Label budget | Random | Uniform residual | Loss strata | FARE-Audit | LURE | Fixed PPAT-inspired |
|---|---:|---:|---:|---:|---:|---:|
| 10% | 349.18 | 358.76 | 313.07 | 312.01 | **306.24** | 358.24 |
| 20% | 245.73 | 254.59 | 231.05 | 229.25 | **226.45** | 256.39 |
| 40% | 156.43 | 158.78 | 147.58 | 146.93 | **134.43** | 161.85 |

At 20%, FARE-Audit is 6.71% lower than random and 0.78% lower than loss strata by arithmetic macro RMSE, but 1.24% higher than LURE. The primary paired *geometric* comparison weights relative task effects equally rather than letting high normalized-error datasets dominate. It disagrees slightly with the arithmetic macro direction; both are reported rather than choosing whichever favors the candidate.

### 3.2 Primary paired dataset-level statistics, stressed batches, 20% budget

| Comparator | FARE / comparator geometric RMSE ratio | Exploratory 95% block bootstrap | Wins/losses | Exact sign p |
|---|---:|---:|---:|---:|
| Loss strata (primary) | 1.0141 | [0.9811, 1.0631] | 7/3 | 0.34375 |
| LURE | 1.0330 | [0.9943, 1.0690] | 2/8 | 0.10938 |
| Fixed PPAT-inspired | 0.9369 | [0.8894, 0.9842] | 7/3 | 0.34375 |
| Random labels | 0.9274 | [0.8920, 0.9587] | 9/1 | 0.02148 |
| Uniform residual | 0.9289 | [0.8956, 0.9583] | 10/0 | 0.00195 |

The primary ratio above 1 means the candidate's geometric average RMSE is slightly worse; interval crosses 1 and sign test does not reject equality of win probabilities. Neither is evidence of equivalence. The dataset-block bootstrap resamples the ten observed tasks with replacement (10,000 draws, fixed seed); it is descriptive for this convenience sample. The sign test assumes independently exchangeable task-level signs under its null, which is not fully justified for related historical datasets. Secondary comparisons and budgets are exploratory and p-values are not adjusted; do not convert them to confirmatory discoveries. Monte Carlo draws and correlated batch observations are not used as the statistical sample size. Individual dataset effects are retained in `validation_summary.json`.

### 3.3 Uncorrupted historical/group holdouts

At 20%, macro RMSE is 88.12 (random), 96.21 (uniform residual), 81.38 (loss strata), 80.03 (FARE-Audit), 73.46 (LURE), 93.71 (fixed PPAT-inspired). The candidate/loss-strata geometric ratio is 1.0016, block interval [0.9533, 1.0488], 4/6 wins/losses. The historical holdout result is not an improvement on LURE. Label-free MAE on stress batches is 682.23 (no change), 686.32 (clean DLE), 668.74 (augmented DLE); on uncorrupted holdouts it is 270.88, 286.07, 334.86, respectively. The augmentation improves stress macro MAE modestly, but is detrimental on uncorrupted holdouts.

### 3.4 Uncertainty validation and failure analysis

The approximate nominal 95% finite-population Wald intervals have dataset-macro empirical coverage at 20% budget of 84.22% (random), 85.63% (uniform residual), 84.53% (loss strata), and 85.22% (FARE-Audit) on stressed batches. They are **not calibrated 95% intervals**. At 40%, FARE-Audit coverage is 88.11%, still below nominal. Sparse strata and heavy-tailed squared loss make normal approximations unreliable; report intervals only as an evaluated diagnostic, not a deployment guarantee. No LURE or PPAT interval coverage is asserted. One important negative result is that the source corruption prior may poorly predict realized residuals (including on CO2), and a uniform correction can increase variance when the proxy is weak. The strong upstream-method LURE comparator should not be omitted from later studies.

## 4. Reproduce and verify

From repository root, with the existing pinned research environment:

```sh
pip install -r requirements-research.txt -r requirements-dev.txt
python -m pytest -q
python -m trustbench.validate_audit
python -m trustbench.build_validation_site
```

All **28 tests passed locally**, including exact enumeration of LURE and centered LURE unbiasedness on a tiny finite pool, census and probability checks, PPI fixed-lambda upstream parity, partition disjointness and bootstrap sanity. This validates mathematical/software components, not publication claims. Official full-package installations could not be tested: local network DNS blocked downloads. No claim of reproducing PPAT's full paper experiments. Code and output artifacts are versioned; `validation_raw.json.gz` contains the exact raw batch summary JSON, decompress with `python -c "import gzip,pathlib; pathlib.Path('research/v2/validation_raw.json').write_bytes(gzip.decompress(pathlib.Path('research/v2/validation_raw.json.gz').read_bytes()))"`. Raw SHA-256 c8ad36fbb27b03139147c7b4d1a2e02cff32cb35e4a655d354d246307092e9f2; summary SHA-256 3b62d0177006306d401111801f054064fa6742770decece405548336e681bfc7; protocol before run SHA-256 7618e7d91bc7a3310b238b4701617910f758f1f329c9db7bfd924af10888c023. Actual package versions: Python 3.13.5, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, sklearn 1.8.0, statsmodels 0.14.6, plotnine 0.15.3. Platform-level numerical differences possible. The static [validation explorer](../../site/validation.html) displays recorded summary, not live training.

## 5. Publication gate and next research question

This validation fails to establish that the frozen disagreement/support score beats loss-quantile stratification or LURE. Do not optimize the score on these ten tasks then call the same tasks confirmatory. A defensible next hypothesis is whether a **source-only residual-variance model trained on held-out corruption groups, combined with label-budget allocation and predeclared abstention under proxy mismatch**, improves finite-pool precision relative to full adaptive PPAT, StratPPI and LURE. This is a candidate extension, not a novelty claim (PPAT and Pro-Active Inference already study residual-aware acquisition). Develop it on the original eight tasks, perform a systematic search including 2026 work, reserve new untouched tasks and real delayed-label data, compare author implementations at equal budget, and use a predeclared primary endpoint, practical effect threshold, dataset-level inference and appropriate interval calibration. An empirical benchmark/negative-results paper might be viable after independent replication and a stronger differentiated research question; no acceptance guarantee. A professor's review, human author contributions, dataset license review, reproducibility and applicable disclosure are necessary before submission.

## 6. Literature and official code

1. Kossen J., Farquhar S., Gal Y., Rainforth T. (2021). Active Testing: Sample-Efficient Model Evaluation. ICML. https://proceedings.mlr.press/v139/kossen21a.html
2. Farquhar S., Gal Y., Rainforth T. (2021). On Statistical Bias in Active Learning: How and When to Fix It. ICLR. https://arxiv.org/abs/2101.11665
3. Angelopoulos A. N., Bates S., Fannjiang C., Jordan M. I., Zrnic T. (2023). Prediction-powered inference. Science. https://doi.org/10.1126/science.adi6000
4. Angelopoulos A. N., Duchi J. C., Zrnic T. (2023). PPI++: Efficient Prediction-Powered Inference. https://arxiv.org/abs/2311.01453
5. Fisch A. et al. (2024). Stratified Prediction-Powered Inference for Effective Hybrid Evaluation of Language Models. NeurIPS. https://proceedings.neurips.cc/paper_files/paper/2024/hash/c9fcd02e6445c7dfbad6986abee53d0d-Abstract.html
6. Ashouritaklimi K., Kilian V., Huang D., Rainforth T., Caron F. (2026). Prediction-Powered Active Testing. NeurIPS 2026, accepted 2026-09-16. https://arxiv.org/abs/2607.08347 and https://ora.ox.ac.uk/objects/uuid%3Ab6883514-fe6e-4899-a9c7-61b3cd052089
7. Wu S., Nair Y., Maechler A., Candes E. J. (2026). Pro-Active Inference. Preprint. https://arxiv.org/abs/2610.34681
8. Official Active Testing implementation: https://github.com/jlko/active-testing (MIT).
9. Official PPI package and documentation: https://github.com/aangelopoulos/ppi_py and https://ppi-py.readthedocs.io/en/latest/ppi.html (MIT).
10. Dataset documentation: https://plotnine.org/reference/ and https://www.statsmodels.org/stable/datasets/index.html; individual dataset URLs in JSON.
