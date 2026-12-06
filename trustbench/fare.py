"""Exploratory source-calibrated error estimation on held-out corruption families."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, wasserstein_distance
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .benchmark import datasets, split_indices, build_model, perturb, js_divergence

SEEDS = (101, 211, 307, 401, 503)
MODELS = ('Ridge', 'Random forest', 'Hist gradient boosting')
FAMILIES = {'noise': (.25, .5, 1.), 'missing': (.05, .15, .30),
            'outlier': (.02, .05, .10), 'shift': (.5, 1., 2.),
            'shuffle': (.25, .5, 1.)}
COLUMNS = {'mean_js': [0], 'weighted_js': [1], 'output_shift': [3],
           'fare_no_dependence': [0, 1, 3], 'fare': [0, 1, 2, 3]}


def corrupt(x, train, family, level, feature, seed):
    if family != 'shuffle':
        return perturb(x, train, family, level, feature, seed)
    # Swap a subset of values of one column, preserving its marginal exactly.
    rng = np.random.default_rng(seed + 900)
    out = x.copy()
    ids = rng.permutation(len(x))[:max(2, int(level * len(x)))]
    j = x.columns.get_loc(feature)
    out.iloc[ids, j] = x.iloc[ids, j].to_numpy()[rng.permutation(len(ids))]
    return out


def rank_corr(x, medians):
    a = x.fillna(medians).to_numpy(float)
    if a.shape[1] == 1:
        return np.ones((1, 1))
    r = rankdata(a, axis=0)
    r -= r.mean(axis=0)
    norms = np.linalg.norm(r, axis=0)
    r /= np.where(norms > 0, norms, 1)
    return r.T @ r


def response_weights(model, ref, seed):
    """Label-free source feature sensitivity: prediction RMS change after permutation."""
    base = model.predict(ref)
    rng = np.random.default_rng(seed)
    scores = []
    for f in ref.columns:
        altered = ref.copy()
        altered[f] = rng.permutation(ref[f].to_numpy())
        scores.append(float(np.sqrt(np.mean((model.predict(altered) - base)**2))))
    scores = np.asarray(scores)
    return scores / scores.sum() if scores.sum() > 1e-12 else np.full(len(scores), 1 / len(scores))


class Signature:
    """Fit on source features only; transform accepts target features, never target labels."""
    def __init__(self, model, reference, seed):
        self.model, self.ref = model, reference
        self.weights = response_weights(model, reference, seed)
        self.medians = reference.median().fillna(0)
        self.corr = rank_corr(reference, self.medians)
        self.pred = model.predict(reference)
        self.scale = max(float(np.std(self.pred)), 1e-8)
        p = np.sqrt(np.outer(self.weights, self.weights))
        self.pairs = np.triu(p, k=1)

    def transform(self, target):
        js = np.asarray([js_divergence(self.ref[c], target[c]) for c in self.ref])
        delta = np.abs(rank_corr(target, self.medians) - self.corr) / 2
        dep = float((self.pairs * delta).sum() / max(self.pairs.sum(), 1e-12))
        out = wasserstein_distance(self.pred, self.model.predict(target)) / self.scale
        return np.array([js.mean(), self.weights @ js, dep, out])


def rmse(y, pred):
    return float(np.sqrt(np.mean((np.asarray(y) - pred)**2)))


def run(seeds=SEEDS):
    rows = []
    with threadpool_limits(limits=1):
        for key, x, y, meta in datasets():
            for seed in seeds:
                ti, ci, vi = split_indices(len(x), seed)
                xt, xc, xv = x.iloc[ti], x.iloc[ci], x.iloc[vi]
                yt, yc, yv = y.iloc[ti], y.iloc[ci], y.iloc[vi]
                conditions = [(f, l) for f, levels in FAMILIES.items() for l in levels]
                # All models receive identical corruptions; calibration/test draws differ.
                cal = {q: corrupt(xc, xt, *q, meta['shift_feature'], seed+10000) for q in conditions}
                target = {q: corrupt(xv, xt, *q, meta['shift_feature'], seed+20000) for q in conditions}
                for name in MODELS:
                    model = build_model(name, seed).fit(xt, yt)
                    sig = Signature(model, xt, seed)
                    ref = max(rmse(yc, model.predict(xc)), 1e-8)
                    loss = (yc.to_numpy() - model.predict(xc))**2
                    med = xt.median().fillna(0)
                    dle = ExtraTreesRegressor(n_estimators=50, min_samples_leaf=5, random_state=seed, n_jobs=1).fit(xc.fillna(med), loss)
                    a = np.stack([sig.transform(cal[q]) for q in conditions])
                    b = np.stack([sig.transform(target[q]) for q in conditions])
                    labels = np.array([100*(rmse(yc, model.predict(cal[q]))/ref-1) for q in conditions])
                    for family in FAMILIES:
                        train = np.array([q[0] != family for q in conditions])
                        test = ~train
                        estimates = {}
                        for method, cols in COLUMNS.items():
                            fit = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(a[train][:, cols], labels[train])
                            estimates[method] = np.maximum(-100, fit.predict(b[test][:, cols]))
                        for i, j in enumerate(np.flatnonzero(test)):
                            q = conditions[j]
                            pred = {k: float(v[i]) for k, v in estimates.items()}
                            pred['no_change'] = 0.0
                            pred['direct_loss'] = float(100*(np.sqrt(np.maximum(0, dle.predict(target[q].fillna(med))).mean())/ref-1))
                            # Only now reveal target labels to compute the evaluation outcome.
                            actual = 100*(rmse(yv, model.predict(target[q]))/ref-1)
                            rows.append(dict(dataset=key, seed=seed, model=name, family=family, level=q[1], actual=actual, estimates=pred))
    methods = ['no_change', 'mean_js', 'weighted_js', 'output_shift', 'direct_loss', 'fare_no_dependence', 'fare']
    summary = []
    for group in ['all'] + sorted({r['dataset'] for r in rows}):
        subset = [r for r in rows if group == 'all' or r['dataset'] == group]
        for method in methods:
            err = np.array([r['estimates'][method]-r['actual'] for r in subset])
            summary.append(dict(dataset=group, method=method, n=len(err), mae=float(np.abs(err).mean()), bias=float(err.mean())))
    return dict(status='exploratory pilot; not confirmatory', seeds=list(seeds), methods=methods, summary=summary, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='research/v2/pilot.json', type=Path)
    args = p.parse_args()
    result = run()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
