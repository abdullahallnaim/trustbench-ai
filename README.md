# TrustBench AI

### A reproducible, stress-aware evaluation framework for tabular regression reliability

[![Version](https://img.shields.io/badge/version-0.1.0-0D9488)](./README.md) [![Python](https://img.shields.io/badge/Python-3.13-3776AB)](https://www.python.org/) [![License](https://img.shields.io/badge/License-MIT-0D9488)](./LICENSE)

**Status:** Working research-portfolio prototype (v0.1.0; December 2026). Not a published or peer-reviewed paper. The results below are computed by the included source code, not illustrative or invented. The methods build on prior research; the original contribution claimed here is an integrated empirical evaluation artifact, not a novel learning algorithm.

**Quick demo:** Open [`site/index.html`](site/index.html) in a browser after cloning or extracting the project. No backend, network, API key, or additional JavaScript libraries are necessary to inspect the measured results. To publish a browser-accessible link, follow [deployment instructions](#10-running-and-deploying-the-project).

![TrustBench AI dashboard: clean model comparison, reliability frontier and measured metrics](docs/dashboard-overview.png)

**Keywords:** trustworthy machine learning; regression; robustness; distribution shift; split conformal prediction; model reliance; reproducibility; machine learning systems; educational data mining.

## Abstract

Predictive models are frequently compared using a single clean-test error metric, even though real software systems can encounter corrupted measurements, missing values, outliers, and changes in input distributions. A model's high clean-test performance may therefore obscure its failure modes and the deterioration of its predictive uncertainty. TrustBench AI is an open-source, CPU-compatible research prototype that integrates paired stress testing, model-agnostic feature reliance, uncertainty quantification, and feature-distribution auditing for supervised tabular regression. The benchmark evaluates a mean predictor, ridge regression, random forest regression, and histogram gradient boosting on two real public research datasets (Diabetes: 442 observations; STAR98: 303 school districts). Five deterministic repeated holdout splits partition data into independent-within-split training, calibration and test subsets; twelve artificial stress conditions and a clean control yield 520 model-condition-split evaluations. Every model receives the same perturbed test matrix within each split. Clean-calibrated 90% split conformal intervals, root mean squared error (RMSE), mean absolute error (MAE), coefficient of determination (R²), and Jensen–Shannon divergence are evaluated without refitting on stressed data. Ridge achieves the lowest mean clean RMSE on both datasets (57.94 and 15.08), whereas random forests achieve the lowest maximum scenario-mean stressed RMSE (77.82 and 17.21, respectively). The clean winner changes in six of twelve conditions on Diabetes and four of twelve on STAR98. Ridge's minimum mean empirical interval coverage falls to 64.7% and 78.0%, respectively, under the stress suite. These descriptive findings motivate joint analysis of performance, robustness, coverage and distribution drift rather than ranking solely by clean error. TrustBench AI packages the implementation, individual split metrics, aggregate estimates, provenance fingerprints, an interactive dashboard, API and reproducibility tests. The small historical datasets and synthetic perturbations limit external validity; the results should not be interpreted as clinical or educational recommendations or as evidence of universal model superiority.

## 1. Introduction

### 1.1 Motivation and problem statement

A regression model is useful only insofar as its behavior is understood in the environment in which predictions will be used. Measurement errors and incomplete input records are routine in deployed data pipelines. Reproducibility and leakage issues can also invalidate apparently strong performance estimates [1–5]. A deployment decision made exclusively on a clean test score risks selecting a model that is brittle outside the original evaluation conditions. This issue is particularly relevant when data support consequential decisions in education, engineering, healthcare or public services. Here these domains motivate methodological evaluation, not deployment.

Reliability is multidimensional. A model can retain reasonable point-prediction accuracy while its prediction intervals become poorly calibrated; a model can be stable yet systematically inaccurate; a data distribution can change without inducing substantial predictive error. Treating these dimensions separately makes trade-offs visible. A defensible evaluation should preserve a baseline, compare models under paired conditions, quantify uncertainty, document experimental provenance, and communicate limitations.

### 1.2 Research gap and scope

The literature already provides algorithms for supervised learning, interpretability, predictive intervals and drift detection. Production observability frameworks also implement many of these capabilities. The gap targeted in this project is narrower and practical: a compact, inspectable teaching and research artifact that exposes **how clean-error model rankings change under a fixed suite of paired tabular perturbations, how clean-calibrated interval coverage degrades, and how marginal input divergence relates to error degradation** in the same experimental record. This is a scoped engineering and empirical objective, not a claim that such evaluations have never been combined elsewhere. No systematic review or head-to-head superiority test of existing frameworks was performed.

### 1.3 Research questions

| ID | Research question | Evidence used |
|---|---|---|
| RQ1 | Does the lowest-clean-RMSE model also minimize the maximum mean RMSE across predefined stress conditions? | Clean comparison, reliability frontier, ranking changes |
| RQ2 | How does empirical coverage of clean-calibrated nominal 90% intervals change under input corruption? | Coverage by scenario, minimum coverage, interval width |
| RQ3 | Is greater marginal input divergence associated with greater prediction loss in this designed stress suite? | Mean Jensen–Shannon divergence versus paired RMSE change; Spearman association |
| RQ4 | Which input features are models most reliant on under clean held-out evaluation? | Repeated permutation importance and across-seed SD |

Hypotheses are exploratory: (H1) clean rankings can reverse under stress; (H2) clean-calibrated intervals can under-cover when corruption breaks exchangeability; (H3) the relationship between marginal drift and error is model- and scenario-dependent. No significance test or preregistered confirmatory hypothesis test is claimed.

## 2. Literature review

### 2.1 Regression baselines and evaluation validity

Ridge regression regularizes the least-squares problem to stabilize coefficient estimates when predictors are correlated [7]. Random forests aggregate randomized trees, providing a contrasting nonlinear inductive bias [8]. Gradient boosting builds an additive predictor by iteratively improving an objective [9]. These established model families, together with a constant mean baseline, create interpretable comparisons rather than assuming a complicated learner must be better. Scikit-learn offers consistent estimator and pipeline abstractions for these methods [6]; statsmodels provides the historical STAR98 dataset and a widely used statistical computing environment [11, 30]. The Diabetes dataset is also associated with the least angle regression work of Efron et al. [10, 29].

Evaluation design is at least as important as algorithm choice. Cawley and Talbot [4] show why optimizing model selection on evaluation estimates can bias reported performance. Kapoor and Narayanan [3] discuss leakage and its implications for scientific reproducibility. Consequently TrustBench uses fixed hyperparameters, training-only preprocessing, an independent-within-split calibration set, and held-out evaluation. Repeated splits reveal sensitivity to sampling but are not independent replications; the reported standard deviations are descriptive. No model is subsequently tuned using the reported test results. Hyperparameter optimization, if added, should use nested training-only validation.

### 2.2 Robustness and data shift

Dataset shift encompasses differences between development and deployment distributions [12]. Hendrycks and Dietterich [15] demonstrate the value of standardized common-corruption suites in image recognition; that work motivates explicit perturbation families, although this project uses tabular regression and is not an implementation of ImageNet-C. Goel et al. [26] unify several evaluation paradigms for NLP, illustrating why a shared evaluation interface is useful across conditions. Rabanser et al. [14] empirically investigate shift detection and the problem of failures that go unnoticed; their work emphasizes that detecting a difference and measuring its consequences are distinct tasks. Ovadia et al. [13] show that uncertainty quality in classification can deteriorate under shift. TrustBench adapts the *evaluation question*, not their exact algorithms, to tabular regression.

The implemented perturbations are additive noise, random cell missingness, extreme signed cell outliers and a single-feature additive shift. They are controlled measurement perturbations of a fixed test set, not samples from validated deployment processes. Holding the labels fixed creates a measurement-corruption experiment; it does not establish that the resulting joint distribution satisfies the mathematical covariate-shift assumption P(Y|X) unchanged. Identifying real covariate shift, label shift or concept drift requires appropriately collected external data.

Input divergence is measured using Jensen–Shannon divergence, an information-theoretic discrepancy developed in work by Lin [16]. Unlike raw differences of means, histograms can reveal several distributional differences. Binning can discard information, and a feature-wise approach cannot detect every change in joint dependencies. We therefore report continuous divergence estimates alongside actual prediction errors when labels are available, not a universal threshold or automatic alarm.

### 2.3 Predictive uncertainty and conformal inference

Lei et al. [17] develop distribution-free regression prediction methods, including split conformal inference. Angelopoulos and Bates [18] provide a general introduction to the finite-sample guarantees and exchangeability conditions of conformal prediction. Calibration residuals on a distinct data partition allow an interval to be attached to each point predictor without a parametric residual distribution assumption. The nominal coverage is marginal over an exchangeable new example and calibration sample; it is not a promise of 90% conditional coverage for every subgroup or observation.

Romano et al. [19] propose conformalized quantile regression to adapt interval lengths to heteroskedasticity. Tibshirani et al. [20] study weighted conformal prediction under a specific covariate-shift model when density ratios are known or estimable. Neither adaptive nor weighted conformal methods is implemented in v0.1.0. A constant-radius split conformal baseline is retained deliberately so that the effects of corrupting inputs *after clean calibration* can be measured. Coverage under arbitrary perturbation is not guaranteed, and interval width must be examined with coverage to avoid rewarding trivially wide intervals.

### 2.4 Explainability and model reliance

Ribeiro et al. [21] develop local surrogate explanations (LIME), while Lundberg and Lee [22] formulate an additive feature-attribution framework (SHAP). Fisher et al. [23] connect permutation-based measures to model reliance and the variability of importance across acceptable predictors. TrustBench uses global held-out permutation importance: a simple model-agnostic estimate of the change in MAE when a feature is shuffled. The same estimator interface supports all four models. It is not SHAP, not a local explanation, and not an estimate of a causal effect. Correlations, interactions and small sample size can complicate interpretation. Negative importance can occur when shuffling happens to improve measured prediction error. The observed variation across seeds is included to temper overinterpretation.

### 2.5 Reproducibility, documentation and responsible ML

Sculley et al. [1] describe maintenance risks in ML systems, including complex data dependencies. Sambasivan et al. [2] document the consequences of neglected data work. Gebru et al. [25] propose documenting dataset context, and Mitchell et al. [24] recommend structured disclosure of model performance and intended uses. Pineau et al. [5] emphasize reproducibility practices that enable independent verification. NIST's AI RMF 1.0 [27] offers a broader voluntary risk-management perspective; TrustBench is not a certification or implementation of the entire framework.

These principles motivate explicit dataset provenance, a fixed randomization protocol, retained per-seed records, version metadata, test coverage, visible limitations, and exportable metrics. The dashboard is deliberately deployable without a Python service so reviewers can inspect results without reconstructing the environment. The Python CLI remains the source of scientific computation.

### 2.6 Positioning relative to existing tools

| Existing work or tool | Relevant capability | TrustBench's position |
|---|---|---|
| Scikit-learn [6] | Models, pipelines, evaluation, inspection | Uses these primitives; adds a paired experimental protocol and artifact reporting. |
| Common-corruption benchmarks [15] | Standardized corruption evaluation for vision | Adopts the evaluation philosophy for a small tabular regression suite. |
| Robustness Gym [26] | Extensible NLP evaluation interface | Focuses on continuous regression, paired stress and interval coverage. |
| Split conformal research [17–20] | Prediction interval construction and theoretical guarantees | Implements basic split conformal, evaluates empirical coverage after stress. |
| SHAP/LIME [21, 22] | Feature attribution or local explanations | Uses different, global permutation importance; no SHAP/LIME implementation claimed. |
| Evidently [28] | Broad ML/LLM evaluation, reporting and production monitoring | A focused, offline, academic benchmark with fixed datasets, model training, rank reversals and uncertainty analysis. Not a replacement or demonstrated improvement over Evidently. |

This comparison is conceptual, based on the referenced publications/documentation. It is not an exhaustive feature matrix or an experimental benchmark against those tools.

## 3. System architecture and implementation

```mermaid
flowchart TD
  A[Bundled research datasets or authorized numeric CSV] --> B[Fixed repeated train / calibration / test split]
  B --> C[Train-only imputation and model fit]
  B --> D[Separate calibration data]
  C --> E[Split conformal radius]
  D --> E
  B --> F[Paired clean and stressed test inputs]
  C --> G[Prediction and evaluation]
  F --> G
  E --> G
  F --> H[Feature divergence]
  G --> I[Per-seed metrics and permutation importance]
  H --> I
  I --> J[Versioned JSON report]
  J --> K[Standalone HTML dashboard]
  J --> L[Read-only FastAPI endpoints]
```

**Core design:** numerical work is separated from presentation. `trustbench/benchmark.py` generates a JSON artifact; `trustbench/build_site.py` embeds that artifact into `site/template.html`. The browser filters measured results rather than training a model or fabricating values. FastAPI provides optional programmatic access and Swagger documentation. All computation is local, CPU-only, without external AI services.

| Layer | Technology |
|---|---|
| Numerical and data processing | NumPy, pandas, SciPy |
| Model training and evaluation | scikit-learn |
| Educational dataset | statsmodels |
| Frontend | HTML5, CSS, native JavaScript and SVG (self-contained, responsive) |
| Optional backend | FastAPI and Uvicorn |
| Quality and delivery | pytest, Dockerfile, GitHub Actions and Pages configuration |

## 4. Materials and methods

### 4.1 Datasets

| Dataset | Rows | Included predictors | Target and unit | Split sizes (train/cal/test) |
|---|---:|---:|---|---|
| [Diabetes (scikit-learn)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html) [29] | 442 | 9 | One-year disease progression; original target units | 265 / 88 / 89 |
| [STAR98 (statsmodels)](https://www.statsmodels.org/stable/datasets/generated/star98.html) [30] | 303 | 7 | Percentage of district ninth graders scoring above national mathematics median; percentage points | 181 / 61 / 61 |

Diabetes predictors are loaded with `scaled=False` to avoid using full-dataset standardization. The original `sex` feature is excluded; the remaining predictors are `age`, `bmi`, `bp`, `s1`, `s2`, `s3`, `s4`, `s5`, and `s6`. STAR98 is an aggregate-level, historical California education dataset, not an individual student dataset. Its target is `100 × NABOVE / (NABOVE + NBELOW)`, with equal weight per district. The predictors are `AVYRSEXP`, `AVSALK`, `PERSPENK`, `PTRATIO`, `PCTAF`, `PCTCHRT`, and `PCTYRRND`. Target counts, demographic/low-income features and engineered interaction terms are excluded. Removing selected sensitive attributes does not establish fairness, since proxies and inequities can remain. The source package documentation describes the data and variable names. Raw data are loaded from the original packages and are not separately republished; code licensing does not change dataset rights. A third construction use case (UCI Concrete Compressive Strength [31]) is a proposed extension, **not a completed experiment**: network access for the original dataset was unavailable in the build environment. The CLI accepts an authorized numeric CSV to extend the protocol.

### 4.2 Experimental design

- Five predefined seeds: `11, 23, 37, 53, 71`.
- For each seed, `train_test_split` randomly partitions row indices into approximately 60% training, 20% calibration and 20% test. Indices are disjoint within a split, but repeated splits may overlap. No test observations are used for fitting preprocessing or learning parameters within that split.
- Fit median imputation using training data only. Ridge additionally uses training-only standardization. No tuning on the calibration or test partition.
- Fit point predictors on clean training data; compute split conformal radii on clean calibration data.
- Apply each scenario once per dataset and seed to a copy of the same held-out test matrix. Reuse that exact perturbed matrix for every model. Labels are unchanged. Random seeds are family-specific; the random mask or latent noise is shared across severities within a family.
- Compute metrics on each paired model/condition/seed and summarize by arithmetic mean and sample standard deviation across the five seeds. Keep the raw metric records in the report. These metrics are not row-level data.

The 40 fitted model instances (2 × 4 × 5) are each evaluated under 13 conditions (one clean plus 12 stress conditions), producing 520 evaluations; this count is not 520 independent datasets or 520 trained models.

### 4.3 Candidate models and fixed parameters

| Model | Parameters |
|---|---|
| Mean baseline | `DummyRegressor(strategy="mean")` |
| Ridge | `alpha=1.0`, standardized input |
| Random forest | `n_estimators=100`, `min_samples_leaf=3`, seed-specific `random_state`, one worker |
| Histogram gradient boosting | `max_iter=100`, `max_leaf_nodes=15`, `l2_regularization=1.0`, `early_stopping=False`, seed-specific `random_state` |

The models are not optimized for state-of-the-art accuracy. Fixed parameters are used for transparent comparison. The constant baseline helps reveal that corruption-invariant predictions can still be inaccurate.

### 4.4 Stress suite

Let `x_ij` denote a held-out feature cell, and `s_j` the population standard deviation of that feature estimated from the training subset. Each perturbation family is evaluated separately.

| Family | Severity levels | Transformation |
|---|---|---|
| Clean | 0 | No change |
| Gaussian noise | 0.25, 0.5, 1.0 | `x_ij + severity × s_j × Z_ij`, `Z ~ N(0,1)` |
| Missingness | 5%, 15%, 30% | Independently mask cells when fixed uniform draw is below severity; use train-fitted median imputer |
| Outliers | 2%, 5%, 10% | Select cells by fixed uniform draw; add `±5 × s_j` with fixed random sign |
| Feature shift | 0.5, 1.0, 2.0 SD | Add `severity × s_j` to every test row in one preselected feature: BMI or AVYRSEXP |

Artificial changes may violate plausible ranges (e.g., percentages) or create unrealistic combinations. No clipping is performed. This intentionally probes numerical robustness; it is not a simulation validated by domain experts. No simultaneous corruption combinations, adversarial attacks, time-series shift or outcome/label shift are tested.

### 4.5 Metrics and aggregation

For true values `y_i` and predictions `p_i`, with `n` test rows:

- **RMSE:** `sqrt(mean((y_i - p_i)^2))`; sensitive to large errors, in target units.
- **MAE:** `mean(abs(y_i - p_i))`; in target units.
- **R²:** `1 - sum((y_i - p_i)^2) / sum((y_i - mean(y))^2)`. May be negative.
- **Paired RMSE change:** `100 × (RMSE_stress / RMSE_clean - 1)` within each seed; then mean across seeds. A negative value indicates an observed improvement. It is generally not equal to the percentage change of two aggregate means.
- **Worst observed stressed RMSE:** maximum across the twelve stress-condition *mean* RMSE values, not the maximum individual error or a guarantee about future data.
- **Minimum stressed coverage:** minimum of the twelve stress-condition mean empirical coverages. It may occur in a different condition than worst RMSE.
- **Reliability frontier:** mark a model as Pareto non-dominated if no other candidate is no worse on both clean mean RMSE and maximum stress-condition mean RMSE and strictly better on at least one. Both quantities are minimized; coverage is reported separately rather than hidden in an arbitrary composite trust score.

### 4.6 Split conformal prediction

On calibration set of size `m`, compute nonconformity scores `r_i = |y_i - f(x_i)|`. For `alpha=0.10`, choose `q` as the `ceil((m+1)(1-alpha))`-th smallest score. The interval for test prediction `p` is `[p-q, p+q]`. Test coverage is the fraction of observed labels inside intervals; mean width is `2q` (constant for a fitted model/split). For the default calibration sizes the finite order statistic exists. No recalibration is performed using stressed test labels. The nominal 90% marginal guarantee requires exchangeability; coverage on any particular finite split may vary and no arbitrary-stress guarantee is asserted. STAR98 intervals are not clipped to `[0,100]` and should not be interpreted as actionable probabilities.

### 4.7 Drift and feature reliance

For each feature, define decile cut points from finite training values, remove duplicate edges, use infinite outer edges, and retain a separate nonfinite/missing bin. Let `P` and `Q` be the normalized train and test histograms and `M=(P+Q)/2`. Report `JSD(P,Q) = 0.5 KL(P||M) + 0.5 KL(Q||M)` with logarithms base 2; SciPy's Jensen–Shannon distance is squared to obtain divergence. `JSD` lies between zero and one bit. Mean divergence averages feature estimates; ordinary sampling variation may yield nonzero clean divergence. We do not use a data-dependent pass/fail threshold. For each model compute descriptive Spearman rank correlation between the twelve condition-mean JSD values and condition-mean paired RMSE changes. The mean predictor's loss is constant, so its coefficient is undefined, not zero.

Global permutation importance is computed on clean held-out test rows using negative MAE as the scoring function, with five permutations per feature per seed. Report mean change in MAE and across-seed SD. The metric reveals model reliance under the selected scoring rule, not causal relationships or fair treatment. We do not select features or refit using the resulting held-out importance scores.

## 5. Results

All numbers below come from [`site/results.json`](site/results.json), generated by the provided benchmark. Values rounded for readability. Full unrounded condition and seed metrics are exportable from the dashboard. Metrics in different target units must not be directly compared across datasets.

### 5.1 Diabetes progression (target units)

| Model | Clean RMSE mean ± SD | Clean MAE | Clean R² | Clean coverage | Max stress mean RMSE | Min stress mean coverage |
|---|---:|---:|---:|---:|---:|---:|
| Mean baseline | 79.90 ± 3.02 | 67.93 | -0.021 | 90.8% | 79.90 | 90.8% |
| Ridge | **57.94 ± 4.14** | 47.37 | 0.463 | 88.1% | 107.87 | 64.7% |
| Random forest | 60.74 ± 2.68 | 49.69 | 0.409 | 87.0% | **77.82** | 78.0% |
| Hist gradient boosting | 64.12 ± 1.92 | 51.32 | 0.342 | 86.3% | 80.82 | 79.3% |

Ridge has the lowest clean mean RMSE but the largest maximum stressed RMSE. At 10% outlier corruption, its mean paired RMSE increase is 88.4%. The random forest's worst condition is the 2-SD BMI measurement shift (mean RMSE 77.82, mean paired increase 28.4%). Random forest wins six stressed scenarios; ridge wins the remaining six. Ridge and random forest are non-dominated in the two-objective frontier. The mean predictor's fixed predictions explain its unchanged performance and coverage, despite low clean accuracy.

### 5.2 STAR98 school district outcomes (percentage points)

| Model | Clean RMSE mean ± SD | Clean MAE | Clean R² | Clean coverage | Max stress mean RMSE | Min stress mean coverage |
|---|---:|---:|---:|---:|---:|---:|
| Mean baseline | 18.11 ± 1.85 | 15.00 | -0.026 | 87.5% | 18.11 | 87.5% |
| Ridge | **15.08 ± 1.56** | 12.15 | 0.286 | 90.2% | 21.88 | 78.0% |
| Random forest | 15.49 ± 1.82 | 12.23 | 0.246 | 88.2% | **17.21** | 83.3% |
| Hist gradient boosting | 16.03 ± 1.50 | 12.89 | 0.189 | 89.2% | 17.82 | 86.6% |

Ridge again has the lowest clean mean RMSE. Random forest wins the highest Gaussian-noise condition and all three outlier conditions, changing the winning model in four of twelve scenarios. The worst ridge condition is 10% outliers (45.9% mean paired error increase), compared with 11.7% for random forest under its worst condition, also 10% outliers. Both models are non-dominated. The differences are descriptive and not established to be statistically significant. Historical district-level associations cannot be interpreted as student-level predictors or as evidence about current school policy.

### 5.3 Uncertainty under stress

| Dataset | Model | Mean clean interval width | Clean coverage | Minimum stressed coverage |
|---|---|---:|---:|---:|
| Diabetes | Ridge | 184.86 | 88.1% | 64.7% |
| Diabetes | Random forest | 194.99 | 87.0% | 78.0% |
| STAR98 | Ridge | 51.97 | 90.2% | 78.0% |
| STAR98 | Random forest | 51.66 | 88.2% | 83.3% |

The minimum coverages are empirical and averaged across the five seeds. The observed clean results do not need to be exactly 90%, particularly with small calibration/test partitions. Keeping the radius fixed under perturbation reveals how the usefulness of the clean-calibrated intervals can deteriorate. Wider intervals can increase coverage; coverage alone is not a sufficient quality objective.

### 5.4 Drift and model reliance

| Dataset | Ridge Spearman ρ | Random forest ρ | Hist gradient boosting ρ |
|---|---:|---:|---:|
| Diabetes | -0.133 | 0.594 | 0.399 |
| STAR98 | -0.161 | 0.112 | 0.357 |

These rank correlations are computed over the twelve engineered conditions, not independent samples. The small, heterogeneous suite and designed severity structure preclude inferential interpretation. Ridge's weak negative coefficients and other models' positive coefficients illustrate that a marginal distribution metric need not have a stable mapping to loss across model families. On Diabetes, `s5` and `bmi` have the two largest mean ridge permutation importances (MAE increases approximately 11.47 and 9.61); the `s5` result has substantial across-seed variation. On STAR98, `PCTAF` is the largest mean ridge reliance measure (3.28 percentage points). These are exploratory predictive reliance observations only; the source documentation cautions that interpretation of certain Diabetes feature names is uncertain.

![Stress lab showing measured degradation under outliers](docs/dashboard-stress.png)

## 6. Discussion

**RQ1 — clean accuracy versus robustness.** Both datasets show a trade-off: ridge is the best clean mean RMSE candidate and random forest minimizes the worst observed stressed mean RMSE. The rank changes support H1 within this experiment. They do not establish that forests are robust to every kind of corruption or that ridge is generally inferior. Tree models may be less sensitive to extreme feature magnitudes in some situations because predictions are piecewise constant; this is a plausible explanation, not a tested causal mechanism.

**RQ2 — uncertainty.** The drop in ridge interval coverage supports the concern expressed in H2. Calibration and evaluation should be considered distinct processes; a valid clean-data conformal procedure cannot be assumed valid after arbitrary changes to the input distribution. Fixed-width intervals are intentionally simple and could be improved by evaluating adaptive and shift-aware methods using appropriate additional data.

**RQ3 — divergence versus predictive loss.** The exploratory correlations vary across models and datasets, consistent with H3. A single drift metric is therefore insufficient to certify predictive reliability. Production monitoring would additionally need label availability, alert thresholds, change context and human validation; the current artifact does not provide these operational controls.

**RQ4 — explanation.** Feature permutation highlights the model-specific predictors on which accuracy depends. Correlation, proxies and the use of historical data limit interpretation. Explanation cannot substitute for measuring reliability or justify a causal claim.

## 7. Project-specific contributions and novelty

**Novelty is claimed at the system and empirical-artifact level.** These are the implemented contributions of this project and possible research extensions, not proof of first-of-its-kind scientific inventions. No original contribution is claimed for ridge, forests, boosting, conformal prediction, permutation importance, JSD or the concept of a Pareto frontier.

| Contribution | What is implemented here | Evidence / differentiation |
|---|---|---|
| C1. Paired, severity-aware regression stress protocol | Same held-out rows and identical perturbation realizations per seed and condition for every model; family-specific nested masks/noise. | `perturb`, `evaluate`; 520 paired evaluations; deterministic split and corruption tests. Enables fair within-seed comparisons rather than mixing different random corruptions across models. |
| C2. Explicit clean–stress reliability frontier | Two-objective non-dominated model comparison and scenario-specific winner changes. | Ridge/forest rank reversals in 6/12 and 4/12 conditions; interactive Pareto chart. Avoids an opaque composite reliability score. |
| C3. Joint error and uncertainty stress audit | The same stress matrices evaluate point prediction error and coverage of independently clean-calibrated conformal intervals without test-time refitting. | Ridge minimum mean coverage 64.7% and 78.0%; error and coverage tables with nominal target. Separates clean coverage from stressed coverage. |
| C4. Drift–degradation diagnostic | Training-referenced JSD with missing-value bin, feature-level estimates, and exploratory rank association with paired RMSE change. | Model-dependent Spearman coefficients; visible per-feature drift. Distinguishes detecting input change from demonstrating predictive harm. |
| C5. Transparent multi-domain artifact | One protocol runs on two documented, publicly available research datasets; source versions, data and split fingerprints, per-seed records and summary exported. | Diabetes and STAR98 results, numeric CSV adapter, reproducibility tests and JSON manifest. |
| C6. Low-friction research dissemination | Self-contained browser dashboard plus optional REST API and reproducible CLI; charts derived from measured JSON, no paid APIs or external frontend dependencies. | Six functional research views, downloadable report, static hosting workflow. Enables a reviewer to explore evidence before running Python. |

**Potential follow-up scientific novelty, not yet implemented or validated:** (i) an independently validated drift-to-error surrogate that accounts for feature reliance and interaction drift; (ii) adaptive conformal recalibration under realistic sensor corruption, evaluated against weighted or quantile conformal baselines; (iii) a task-specific tabular corruption benchmark across larger multi-domain datasets with group/time-aware splits; (iv) a severity-integrated robustness measure with uncertainty and formal comparison. A stronger future novelty claim requires an expanded literature search, experimental baselines and independent replication.

## 8. Threats to validity, ethics and limitations

- **Internal validity:** random row splits may not reflect data collection clusters, duplicates or temporal dependencies. There is no automatic leakage audit for arbitrary CSVs; the user must remove proxies, IDs and inappropriate predictors. Fixed model parameters avoid tuning bias here but may disadvantage individual model families.
- **Statistical validity:** only five overlapping repeated holdout splits and two small datasets. Standard deviations are not independent-trial standard errors or confidence intervals. No formal significance tests, bootstrap intervals, or independent replication. A clean rank may change with model tuning or additional seeds. Worst-case selection over a finite suite is itself exploratory.
- **Construct validity:** synthetic perturbations approximate some data quality problems; may generate impossible values or alter dependencies. Single-feature marginal JSD misses multivariate shifts and does not distinguish all shift mechanisms. Mean divergence weights features equally. Stress severity values are chosen for demonstration, not validated deployment frequencies.
- **External validity:** datasets are historical and limited to regression; no external construction, medical or school deployment data. Real-world temporal/label drift and larger-scale workloads remain untested. STAR98 is aggregated and cannot be used to make individual education decisions. Diabetes target is not a clinical decision threshold.
- **Uncertainty and interpretability:** constant-radius split conformal may be inefficient for heterogeneous errors. The exchangeability guarantee does not apply to arbitrary shift; no conditional coverage or fairness certification. Permutation importance is not a causal or local explanation. Sensitive feature removal is not fairness testing. No SHAP, XGBoost, automatic training in the browser, live production monitoring, or enterprise access control in this release.
- **Software validity:** local automated tests and Chromium-based interaction checks were performed; fresh dependency installation, hosted GitHub Actions, Docker image build and public deployment require network/account access and have not been executed in this environment. Environment pins aid reproduction but exact bitwise results across BLAS, CPUs and library builds are not guaranteed. Browser dashboard displays precomputed results; rerun the CLI to obtain new experimental values. A public release must review rights, contributor attribution, security and data disclosure.

See [dataset notes](data/README.md) and [reproducibility notes](docs/REPRODUCIBILITY.md). This software is not an AI risk certification, medical device, school ranking tool or production decision engine.

## 9. Repository structure

```text
trustbench-ai/
├── README.md                      # Research-style report and setup
├── LICENSE                        # MIT, original project code
├── CITATION.cff                   # Software citation metadata (review authors)
├── requirements.txt
├── requirements-dev.txt
├── Dockerfile
├── trustbench/
│   ├── __init__.py
│   ├── benchmark.py              # Training, stress tests, metrics and provenance
│   ├── build_site.py             # Generate self-contained HTML from results
│   └── api.py                    # Optional read-only REST endpoints
├── site/
│   ├── template.html             # Dashboard UI source
│   ├── results.json              # Actual benchmark results and metadata
│   └── index.html                # Standalone interactive dashboard
├── data/README.md                # Dataset attribution and extension guidance
├── docs/
│   ├── dashboard-overview.png
│   ├── dashboard-stress.png
│   └── REPRODUCIBILITY.md
├── tests/test_benchmark.py
└── .github/workflows/
    ├── ci.yml                    # Python checks and smoke experiment
    └── pages.yml                 # Static dashboard deployment
```

## 10. Running and deploying the project

### 10.1 Inspect the finished dashboard offline

Open `site/index.html` with any modern browser. Choose either dataset, explore **Overview**, **Stress lab**, **Uncertainty**, **Explainability**, **Data drift**, and **Research notes**. Change model and perturbation severity; download the raw JSON report. No separate frontend install is needed. All charts are generated from the embedded report, not placeholders.

### 10.2 Reproduce experiments locally

Use Python 3.13, with pip and a virtual environment. In the project root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
python -m trustbench.benchmark
python -m trustbench.build_site
```

The first install requires internet access to obtain dependencies. The default benchmark itself does not require internet after installation. The report records versions and hashes. For a one-seed smoke run without overwriting the main report:

```bash
python -m trustbench.benchmark --seeds 11 --out smoke-results.json
python -m trustbench.build_site --report smoke-results.json --out smoke-dashboard.html
```

For a new, authorized numeric dataset (e.g., construction materials), clean it, ensure an appropriate independent-row split, specify the numeric target, and explicitly choose a shift feature. Example column names are illustrative:

```bash
python -m trustbench.benchmark --csv data/concrete.csv --target strength --shift-feature cement --out custom-results.json
python -m trustbench.build_site --report custom-results.json --out custom-dashboard.html
```

The adapter requires at least 50 rows with finite targets, numeric predictors, at least one nonconstant target and no globally all-missing predictor. Review custom results for possible disclosure and leakage before publishing. Use a separate report so the shipped dataset results and tests stay intact.

### 10.3 Optional REST API

```bash
python -m uvicorn trustbench.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` for the dashboard; `/docs` for Swagger UI (Swagger assets may require internet); `/api/health`, `/api/datasets`, `/api/datasets/diabetes`, `/api/datasets/star98` and `/api/results` for JSON. The API reads the default report only and does not accept uploads or execute arbitrary training jobs. For Docker, use `docker build -t trustbench-ai .` followed by `docker run --rm -p 127.0.0.1:8000:8000 trustbench-ai`. The image configuration runs the service as a non-root user; the container build was not performed in the restricted environment.

### 10.4 Publish the professor-facing demo on GitHub Pages

1. Create an empty **public** repository named `trustbench-ai` in your GitHub account (review data licensing and contributor metadata before public release). Copy/extract all project files into it, including `.github/workflows/`. If using GitHub's web interface, use a local Git push rather than accidentally omitting dot-directories.
2. In repository **Settings → Pages → Build and deployment → Source**, choose **GitHub Actions**.
3. Commit/push to `main`, then open **Actions → Publish dashboard** and run the workflow manually if necessary. It publishes only the self-contained `site/index.html`; check the deploy job and displayed URL.
4. On success, use the Pages URL with the GitHub source repository and paper-style README in your application. The expected pattern for a project site is `https://<username>.github.io/trustbench-ai/`, not a currently verified live deployment.

Example local Git commands for an empty newly created repository, from the project folder:

```bash
git init
git add .
git commit -m "Release TrustBench AI v0.1.0 benchmark and dashboard"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/trustbench-ai.git
git push -u origin main
```

The included GitHub Actions CI tests the code and builds a one-seed smoke report. The Pages workflow publishes the already-computed dashboard; it does not run a full training job. Re-run and commit `site/results.json` and `site/index.html` together when experiments change. See [official GitHub Pages documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

## 11. Conclusion and future work

TrustBench AI provides a working, inspectable example of stress-aware evaluation of tabular regression systems. On the two included real datasets, clean-error model selection and worst-observed stress performance select different models, and interval coverage can decline substantially after artificial corruption. The artifact integrates reproducible experimental generation, explicit limitations, and interactive communication of results. Future work should expand to construction datasets, broader benchmarks, group/temporal splits, realistic corruptions, adaptive uncertainty, multivariate drift detection, repeated external evaluation and formal statistical comparison. Before claiming a new scientific method, establish a specific baseline comparison and demonstrate an improvement on independent evidence.

## 12. References

Numbered academic references and primary documentation used in the narrative review. DOI and publisher links are preferred where known. This is a targeted narrative review of foundational work and relevant systems, not a systematic or exhaustive survey.

1. Sculley, D., Holt, G., Golovin, D., et al. (2015). Hidden technical debt in machine learning systems. *Advances in Neural Information Processing Systems*, 28. [Publication](https://research.google/pubs/hidden-technical-debt-in-machine-learning-systems/).
2. Sambasivan, N., Kapania, S., Highfill, H., Akrong, D., Paritosh, P., & Aroyo, L. M. (2021). “Everyone wants to do the model work, not the data work”: Data cascades in high-stakes AI. *CHI 2021*. [Publication](https://research.google/pubs/everyone-wants-to-do-the-model-work-not-the-data-work-data-cascades-in-high-stakes-ai/).
3. Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804. [DOI](https://doi.org/10.1016/j.patter.2023.100804).
4. Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *JMLR*, 11, 2079–2107. [Article](https://jmlr.org/papers/v11/cawley10a.html).
5. Pineau, J., Vincent-Lamarre, P., Sinha, K., et al. (2021). Improving reproducibility in machine learning research: A report from the NeurIPS 2019 reproducibility program. *JMLR*, 22(164), 1–20. [Article](https://jmlr.org/papers/v22/20-303.html).
6. Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830. [Article](https://jmlr.org/papers/v12/pedregosa11a.html).
7. Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67. [DOI](https://doi.org/10.1080/00401706.1970.10488634).
8. Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32. [DOI](https://doi.org/10.1023/A:1010933404324).
9. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, 29(5), 1189–1232. [DOI](https://doi.org/10.1214/aos/1013203451).
10. Efron, B., Hastie, T., Johnstone, I., & Tibshirani, R. (2004). Least angle regression. *The Annals of Statistics*, 32(2), 407–499 (with discussion). [DOI](https://doi.org/10.1214/009053604000000067).
11. Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*, 92–96. [DOI](https://doi.org/10.25080/Majora-92bf1922-011).
12. Quiñonero-Candela, J., Sugiyama, M., Schwaighofer, A., & Lawrence, N. D. (Eds.). (2009). *Dataset Shift in Machine Learning*. MIT Press (hardcover released December 2008). [Publisher](https://mitpress.mit.edu/9780262545877/dataset-shift-in-machine-learning/).
13. Ovadia, Y., Fertig, E., Ren, J., et al. (2019). Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *NeurIPS 2019*. [Proceedings](https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html).
14. Rabanser, S., Günnemann, S., & Lipton, Z. (2019). Failing loudly: An empirical study of methods for detecting dataset shift. *NeurIPS 2019*. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html).
15. Hendrycks, D., & Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. *ICLR 2019*. [Paper and code](https://danhendrycks.com/robustness/).
16. Lin, J. (1991). Divergence measures based on the Shannon entropy. *IEEE Transactions on Information Theory*, 37(1), 145–151. [DOI](https://doi.org/10.1109/18.61115).
17. Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association*, 113(523), 1094–1111. [DOI](https://doi.org/10.1080/01621459.2017.1307116), [preprint](https://arxiv.org/abs/1604.04173).
18. Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning*, 16(4), 494–591. [DOI](https://doi.org/10.1561/2200000101), [preprint](https://arxiv.org/abs/2107.07511).
19. Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized quantile regression. *NeurIPS 2019*. [Proceedings](https://proceedings.neurips.cc/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html).
20. Tibshirani, R. J., Barber, R. F., Candès, E., & Ramdas, A. (2019). Conformal prediction under covariate shift. *NeurIPS 2019*. [Proceedings](https://papers.neurips.cc/paper_files/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html).
21. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). “Why should I trust you?” Explaining the predictions of any classifier. *KDD 2016*, 1135–1144. [DOI](https://doi.org/10.1145/2939672.2939778).
22. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 2017*. [Preprint](https://arxiv.org/abs/1705.07874).
23. Fisher, A., Rudin, C., & Dominici, F. (2019). All models are wrong, but many are useful: Learning a variable's importance by studying an entire class of prediction models simultaneously. *JMLR*, 20(177), 1–81. [Article](https://jmlr.org/papers/v20/18-760.html).
24. Mitchell, M., Wu, S., Zaldivar, A., et al. (2019). Model cards for model reporting. FAT* 2019, 220–229. [DOI](https://doi.org/10.1145/3287560.3287596), [preprint](https://arxiv.org/abs/1810.03993).
25. Gebru, T., Morgenstern, J., Vecchione, B., et al. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12), 86–92. [DOI](https://doi.org/10.1145/3458723), [preprint](https://arxiv.org/abs/1803.09010).
26. Goel, K., Rajani, N. F., Vig, J., Taschdjian, Z., Bansal, M., & Ré, C. (2021). Robustness Gym: Unifying the NLP evaluation landscape. *NAACL 2021 Demonstrations*, 42–55. [DOI](https://doi.org/10.18653/v1/2021.naacl-demos.6).
27. Tabassi, E. (2023). *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*. NIST AI 100-1. [DOI](https://doi.org/10.6028/NIST.AI.100-1).
28. Evidently AI. (Software documentation, accessed 2026). Evidently open-source ML/LLM evaluation and monitoring framework. [Repository](https://github.com/evidentlyai/evidently).
29. Scikit-learn. (Dataset documentation). `load_diabetes`. [Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html).
30. Statsmodels. (Dataset documentation). STAR98 educational dataset. [Documentation](https://www.statsmodels.org/stable/datasets/generated/star98.html).
31. Yeh, I.-C. (2007). Concrete Compressive Strength [dataset]. UCI Machine Learning Repository. [Dataset](https://archive.ics.uci.edu/dataset/165/concrete-compressive-strength). Proposed extension, not used in v0.1.0.

## 13. License, citation and contributor transparency

The project code is provided under the MIT license. Cite the original publications and datasets as appropriate and respect their separate terms. `CITATION.cff` is included with provisional contributor metadata; the repository owner should review the ownership, attribution and author list before publishing. This initial artifact was developed with AI assistance. Anyone presenting it as portfolio work should independently reproduce the experiments, understand the code and methodology, make and document personal contributions, and disclose assistance where required by the academic institution. It is not a peer-reviewed article and should not be listed as a publication. A transparent repository with personal experiment notes, commits and validated extensions is the appropriate portfolio representation.


## V2 exploratory research track

V2 investigates label-delayed regression error estimation (FARE). The candidate does not yet outperform the strongest tested baseline. See [research protocol and pilot results](research/v2/README.md) and [standalone dashboard](site/v2.html). V1 remains the original benchmark.


## V2 extension: FARE-Audit

See the [FARE-Audit research report](research/v2/AUDIT_RESULTS.md), [frozen exploratory protocol](research/v2/AUDIT_PROTOCOL.md), and [interactive results explorer](site/audit.html). The eight-dataset, 576-batch extension studies corruption-augmented loss estimation and limited-label audit designs. It changes the target statistic to normalized MSE. Results are exploratory, including negative results against loss-stratified sampling; no novelty or publication-readiness claim is made.


## V2 independent-dataset validation (2026-12-06)

The frozen FARE-Audit score was evaluated on **ten new datasets** (13,712 eligible records; seven chronological holdouts and one group-disjoint split), 240 model-batch outcomes, three matched nominal label budgets, and 96 sampling repeats per batch/budget. The study executes the upstream LURE estimator method with a local fixed acquisition proposal and verifies the upstream fixed-lambda PPI mean point estimate against uniform residual correction. StratPPI and PPAT are explicitly simplified adaptations, not full author implementations. At 20% budget the candidate did not establish superiority: paired FARE/loss-strata geometric RMSE ratio 1.014 (exploratory 95% dataset-block bootstrap interval 0.981–1.063; sign-test p=0.344). Nominal 95% approximate interval coverage was only 85.22%. Negative results are retained; no publication-ready novelty claim is made.

- [Prospective validation protocol](research/v2/VALIDATION_PROTOCOL.md)
- [Independent-task validation report and references](research/v2/VALIDATION_RESULTS.md)
- [Interactive validation explorer](site/validation.html)
- [Exact measured summary](research/v2/validation_summary.json) and [compressed raw batch records](research/v2/validation_raw.json.gz)
- [Validation runner](trustbench/validate_audit.py), [tests](tests/test_validate_audit.py), [LURE attribution](research/v2/THIRD_PARTY_LURE.md), [PPI attribution](research/v2/THIRD_PARTY_PPI.md)

Run `python -m pytest -q`, `python -m trustbench.validate_audit`, and `python -m trustbench.build_validation_site` with the pinned research environment. Local checks: 28 tests passed; 66 dashboard filter combinations and mobile width verified. GitHub-hosted CI and public deployment are not verified for this branch.
