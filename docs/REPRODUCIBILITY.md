# Reproducibility and quality checks

The canonical output is `site/results.json`. It contains schema version, project version, dependency versions, random seeds, perturbation definitions, data and split index SHA-256 fingerprints, all per-seed metrics, aggregate means and sample standard deviations, importance summaries, feature divergence, frontier and scenario rankings.

## Verified locally

- Default benchmark ran successfully on Python 3.13.5 / NumPy 2.3.5 / pandas 2.2.3 / SciPy 1.17.0 / scikit-learn 1.8.0 / statsmodels 0.14.6. 40 model fits; 520 scenario evaluations.
- 11 automated tests passed (disjoint deterministic splits, conformal order statistic, metric calculation, nested/repeatable missingness, single-feature shift, Jensen–Shannon bounds, train-only imputation, custom CSV validation, report aggregation, API, HTML generation).
- Chromium browser automation verified all six pages for both datasets, severity and model changes, theme switch, JSON export, and mobile width without script errors. Screenshots are captured from actual rendered dashboard content.

The `file://` navigation scheme was blocked by the sandbox browser policy, so browser QA loaded the standalone generated HTML directly into Chromium. The dashboard uses no runtime external assets; it is intended to be opened locally or through HTTP hosting. The FastAPI root was exercised with the test client.

## Repeat

```bash
python -m pytest -q
python -m trustbench.benchmark --out /tmp/repeat.json
python -m trustbench.build_site --report /tmp/repeat.json --out /tmp/repeat.html
```

On Windows replace `/tmp/` with a writable local path. Compare the canonical and repeat reports; platform/library differences may affect floating point values. Do not change the canonical report unless the experiment configuration or data intentionally changes. The tests explicitly distinguish metric validation from a full independent reproduction.

## Not verified here

Fresh dependency installation, Docker build, GitHub Actions execution, GitHub Pages deployment, clinical/educational real-world validation, UCI data download, full cross-platform support. Network DNS was unavailable for external dataset download, so the default datasets were chosen from installed research libraries. No live URL is claimed. README describes the current scope, not future functionality.

A second complete default run was performed in the same environment; the parsed JSON report matched the canonical report exactly, including all 520 per-condition metric records, summaries, and provenance fingerprints. This verifies deterministic repetition in this environment only.
