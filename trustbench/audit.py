"""FARE-Audit: source-only loss proxies and randomized finite-batch correction."""
import argparse
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import statsmodels
import statsmodels.api as sm
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .benchmark import datasets, build_model, split_indices, fingerprint
from .fare import Signature, corrupt

SEEDS = (607, 701, 809)
MODELS = ('Ridge', 'Random forest')
FAMILIES = {'noise': (.25, 1.), 'missing': (.05, .30), 'outlier': (.02, .10),
            'shift': (.5, 2.), 'shuffle': (.25, 1.)}
FRACTIONS = (.10, .20, .40)
PROXIES = ('no_change', 'clean_dle', 'knn_loss', 'iw_loss', 'output_shift', 'fare', 'aug_dle')
DESIGNS = ('random_labels', 'uniform_residual', 'loss_strata', 'fare_audit')


def expanded_datasets():
    from plotnine import data
    for key, x, y, meta in datasets():
        yield key, x, y, meta['shift_feature'], None, meta['source']
    d = data.diamonds[['carat', 'depth', 'table', 'x', 'y', 'z', 'price']].copy()
    d = d[(d[['x', 'y', 'z']] > 0).all(axis=1)].drop_duplicates().sample(n=1800, random_state=2026).reset_index(drop=True)
    yield 'diamonds', d.drop(columns='price'), d.price, 'carat', None, 'https://plotnine.org/reference/diamonds.html'
    d = data.mpg.copy(); g = d.manufacturer.astype(str) + '/' + d.model.astype(str)
    yield 'mpg', d[['displ', 'cyl', 'year']], d.hwy, 'displ', g, 'https://plotnine.org/reference/mpg.html'
    d = data.penguins[['bill_length_mm','bill_depth_mm','flipper_length_mm','body_mass_g']].dropna().reset_index(drop=True)
    yield 'penguins', d.drop(columns='body_mass_g'), d.body_mass_g, 'flipper_length_mm', None, 'https://plotnine.org/reference/penguins.html'
    d = data.faithful.copy()
    yield 'faithful', d[['eruptions']], d.waiting, 'eruptions', None, 'https://plotnine.org/reference/faithful.html'
    d = sm.datasets.engel.load_pandas().data
    yield 'engel', d[['income']], d.foodexp, 'income', None, 'https://www.statsmodels.org/stable/datasets/generated/engel.html'
    d = sm.datasets.grunfeld.load_pandas().data
    yield 'grunfeld', d[['value','capital','year']], d.invest, 'value', d.firm, 'https://www.statsmodels.org/stable/datasets/generated/grunfeld.html'


def partitions(n, groups, seed):
    if groups is None:
        return split_indices(n, seed)
    g = np.asarray(groups)
    ix = np.arange(n)
    t, rem = next(GroupShuffleSplit(n_splits=1, test_size=.4, random_state=seed).split(ix, groups=g))
    c, v = next(GroupShuffleSplit(n_splits=1, test_size=.5, random_state=seed+1000).split(rem, groups=g[rem]))
    return t, rem[c], rem[v]


class Encoding:
    def __init__(self, train):
        self.med = train.median().fillna(0)
        self.scale = train.std(ddof=0).replace(0,1).fillna(1)

    def __call__(self, x):
        a = ((x.fillna(self.med) - self.med) / self.scale).to_numpy(float)
        return np.column_stack((a, x.isna().to_numpy(float)))


def loss_model(x, y, seed):
    return ExtraTreesRegressor(n_estimators=24, min_samples_leaf=5, random_state=seed, n_jobs=1).fit(x, y)


def importance_loss(ref, target, loss):
    xx = np.vstack((ref, target)); yy = np.r_[np.zeros(len(ref)), np.ones(len(target))]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(xx, yy)
    p = np.clip(model.predict_proba(ref)[:, 1], 1e-6, 1-1e-6)
    w = np.clip(p/(1-p)*len(ref)/len(target), .05, 20.)
    return float(np.average(loss, weights=w))


def design(score, budget, strata=3):
    """Fixed strata and positive sample sizes; scores must use no target labels."""
    score = np.asarray(score, float)
    n = len(score)
    if not np.isfinite(score).all() or not 1 <= budget <= n or strata < 1:
        raise ValueError('Invalid score or label budget')
    h = min(strata, n, max(1, budget//2))
    groups = np.array_split(np.argsort(score, kind='stable'), h)
    sizes = np.asarray([len(g) for g in groups]); counts = np.minimum(sizes, 2 if h > 1 else 1)
    target = budget*sizes/n
    while counts.sum() < budget:
        j = int(np.argmax(np.where(counts < sizes, target-counts, -np.inf)))
        counts[j] += 1
    return groups, counts


def sample_labels(groups, counts, rng):
    return [rng.choice(g, size=int(b), replace=False) for g,b in zip(groups,counts)]


def corrected_estimate(proxy, groups, samples, labels):
    """Only accepts losses on sampled rows; no unsampled labels are required."""
    p = np.asarray(proxy, float)
    if not (len(groups) == len(samples) == len(labels)):
        raise ValueError('One sample and observed loss vector per stratum required')
    correction = 0.
    for g, s, y in zip(groups, samples, labels):
        s = np.asarray(s, int); y = np.asarray(y, float)
        if len(s)==0 or len(s)!=len(y) or len(np.unique(s))!=len(s) or not np.isin(s,g).all():
            raise ValueError('Invalid within-stratum sample')
        correction += len(g)/len(p)*float(np.mean(y-p[s]))
    return float(p.mean()+correction)


def design_variance(residual, groups, counts):
    """Oracle diagnostic: full losses needed for evaluating a design, not for deploying it."""
    r = np.asarray(residual, float); n = len(r); var = 0.
    for g,b in zip(groups,counts):
        k = len(g)
        if b == k: continue
        if b <= 0: raise ValueError('Nonempty sample required')
        var += (k/n)**2*(1-b/k)*float(np.var(r[g],ddof=1))/b
    return float(var)


def audit_scores(clean, augmented, distance):
    n = len(clean)
    return (rankdata(np.abs(clean-augmented))/n + rankdata(distance)/n)/2


def audit_designs(clean, aug, distance, loss, budget):
    # Define all designs using only proxies and unlabeled support information.
    n = len(aug); zero = np.zeros(n)
    uniform = design(zero,budget,1)
    specs = {'random_labels': (zero,uniform), 'uniform_residual': (aug,uniform),
             'loss_strata': (aug,design(aug,budget)),
             'fare_audit': (aug,design(audit_scores(clean,aug,distance),budget))}
    # Reveal full loss ONLY to evaluate theoretical conditional sampling variance.
    return {name: 100*np.sqrt(design_variance(loss-proxy,*plan)) for name,(proxy,plan) in specs.items()}


def evaluate(selected=None,seeds=SEEDS):
    rows=[]; meta=[]
    conditions=[(f,l) for f,levels in FAMILIES.items() for l in levels]
    with threadpool_limits(limits=1):
        for key,x,y,shift,groups,source in expanded_datasets():
            if selected and key not in selected: continue
            x=x.astype(float).reset_index(drop=True); y=pd.Series(y,dtype=float).reset_index(drop=True)
            meta.append(dict(dataset=key,n=len(x),features=list(x),grouped=groups is not None,source=source,sha256=fingerprint(x,y)))
            for seed in seeds:
                ti,ci,vi=partitions(len(x),groups,seed)
                xt,xc,xv=x.iloc[ti],x.iloc[ci],x.iloc[vi]; yt,yc,yv=y.iloc[ti],y.iloc[ci],y.iloc[vi]
                enc=Encoding(xt); rc=enc(xc); tr=enc(xt)
                cal={q:corrupt(xc,xt,*q,shift,seed+10000) for q in conditions}
                target={q:corrupt(xv,xt,*q,shift,seed+20000) for q in conditions}
                cal[('clean',0.)]=xc; target[('clean',0.)]=xv; target[('concept',.75)]=xv
                for name in MODELS:
                    model=build_model(name,seed).fit(xt,yt); sig=Signature(model,xt,seed)
                    base=max(float(np.mean((yc-model.predict(xc))**2)),1e-12)
                    source_loss=np.asarray((yc-model.predict(xc))**2/base)
                    clean=loss_model(rc,source_loss,seed)
                    knn=KNeighborsRegressor(n_neighbors=min(10,len(xc)),weights='distance').fit(rc,source_loss)
                    w=np.sqrt(np.tile(sig.weights,2)); nn=NearestNeighbors(n_neighbors=1).fit(tr*w)
                    aa={q:enc(v) for q,v in cal.items()}; ll={q:np.asarray((yc-model.predict(v))**2/base) for q,v in cal.items()}
                    ss={q:sig.transform(v) for q,v in cal.items()}
                    for holdout in list(FAMILIES)+['clean']:
                        keep=[q for q in cal if q[0]!=holdout or q[0]=='clean']
                        aug=loss_model(np.concatenate([aa[q] for q in keep]),np.concatenate([ll[q] for q in keep]),seed)
                        sx=np.stack([ss[q] for q in keep]); sy=np.array([ll[q].mean() for q in keep])
                        out_meta=make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(sx[:,3:4],sy)
                        fare_meta=make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(sx,sy)
                        qs=[q for q in target if q[0]==holdout] if holdout!='clean' else [('clean',0.),('concept',.75)]
                        for q in qs:
                            v=target[q]; e=enc(v); s=sig.transform(v).reshape(1,-1)
                            clean_p=clean.predict(e); aug_p=aug.predict(e); dist=nn.kneighbors(e*w)[0].ravel()
                            pred={'no_change':1., 'clean_dle':float(clean_p.mean()), 'knn_loss':float(knn.predict(e).mean()),
                                  'iw_loss':importance_loss(rc,e,source_loss),'output_shift':max(0.,float(out_meta.predict(s[:,3:4])[0])),
                                  'fare':max(0.,float(fare_meta.predict(s)[0])),'aug_dle':float(aug_p.mean())}
                            # Target labels are revealed only after all proxy estimates.
                            observed=yv.to_numpy()+(.75*float(yt.std(ddof=0)) if q[0]=='concept' else 0.)
                            actual=(observed-model.predict(v))**2/base
                            audits=[]
                            for frac in FRACTIONS:
                                budget=min(len(v),max(6,int(np.ceil(frac*len(v)))))
                                audits.append(dict(fraction=frac,budget=budget,design_rmse=audit_designs(clean_p,aug_p,dist,actual,budget)))
                            rows.append(dict(dataset=key,seed=seed,model=name,family=q[0],level=q[1],n=len(v),actual=float(actual.mean()),estimates=pred,audits=audits))
            print('Completed',key,flush=True)
    import plotnine
    return dict(status='exploratory extension',seeds=list(seeds),datasets=meta,rows=rows,environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,statsmodels=statsmodels.__version__,plotnine=plotnine.__version__))


def summarize(report):
    rows=report['rows']; ids=[d['dataset'] for d in report['datasets']]
    def stats(rs):
        return dict(n=len(rs),proxy_mae={m:float(100*np.mean([abs(r['actual']-r['estimates'][m]) for r in rs])) for m in PROXIES},
                    audit_rmse={str(f):{m:float(np.mean([a['design_rmse'][m] for r in rs for a in r['audits'] if a['fraction']==f])) for m in DESIGNS} for f in FRACTIONS})
    stress=[r for r in rows if r['family'] in FAMILIES]
    by_dataset={d:stats([r for r in stress if r['dataset']==d]) for d in ids}
    macro=dict(n=len(stress),proxy_mae={m:float(np.mean([v['proxy_mae'][m] for v in by_dataset.values()])) for m in PROXIES},
               audit_rmse={str(f):{m:float(np.mean([v['audit_rmse'][str(f)][m] for v in by_dataset.values()])) for m in DESIGNS} for f in FRACTIONS})
    pairs={(r['dataset'],r['seed'],r['model']):r for r in rows if r['family']=='clean'}
    concept=[r for r in rows if r['family']=='concept']; clean=[r for r in rows if r['family']=='clean']
    max_delta=max(abs(r['estimates'][m]-pairs[r['dataset'],r['seed'],r['model']]['estimates'][m]) for r in concept for m in PROXIES)
    return dict(status=report['status'],n=len(rows),datasets=report['datasets'],seeds=report['seeds'],environment=report['environment'],macro=macro,by_dataset=by_dataset,by_family={f:stats([r for r in rows if r['family']==f]) for f in [*FAMILIES,'clean','concept']},concept_check=dict(pairs=len(concept),max_label_free_estimate_difference=float(max_delta),mean_absolute_realized_change_pp=float(100*np.mean([abs(r['actual']-pairs[r['dataset'],r['seed'],r['model']]['actual']) for r in concept]))))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--datasets',nargs='+'); p.add_argument('--seeds',type=int,nargs='+',default=SEEDS); p.add_argument('--out',type=Path,default=Path('research/v2/audit_raw.json'))
    args=p.parse_args(); r=evaluate(args.datasets,args.seeds); s=summarize(r)
    args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    args.out.with_name('audit_summary.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n',encoding='utf-8'); print(json.dumps(s['macro'],indent=2)); print(s['concept_check'])


if __name__=='__main__': main()
