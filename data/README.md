# Dataset provenance

Raw input data are not redistributed in this repository. The default benchmark loads two datasets from pinned Python packages: scikit-learn Diabetes (raw features, sex excluded), and statsmodels STAR98 (district aggregate outcome, selected seven education resource/program predictors). See the main README for exact variable selection, official documentation and intended-use constraints. Original dataset rights and conditions are separate from the MIT code license.

For a new regression dataset, supply your own authorized numeric CSV with the target as one column. Remove identifiers, target proxies, sensitive data, and grouped or time-dependent records not appropriate for a random row split. No CSV is uploaded by the static dashboard or read-only API. The CLI processes locally and saves aggregate and per-seed metrics only, not row-level records. A custom CSV report must be reviewed for disclosure risk before publishing.

Example (schematic, not benchmark data): `python -m trustbench.benchmark --csv data/concrete.csv --target strength --shift-feature cement --out site/results.json`. Column names must match the CSV exactly. Then run `python -m trustbench.build_site`.
