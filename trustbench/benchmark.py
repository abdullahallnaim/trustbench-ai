"""Paired, leakage-conscious benchmark. No network or model API needed."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr
import sklearn
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import statsmodels.api as sm
import statsmodels
from . import __version__

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (11, 23, 37, 53, 71)
ALPHA = .10
SCENARIOS = [('clean', 0.)] + [(family, level) for family, levels in [
    ('noise', [.25, .5, 1.]), ('missing', [.05, .15, .30]),
    ('outlier', [.02, .05, .10]), ('shift', [.5, 1., 2.])
] for level in levels]
MODELS = ('Mean baseline', 'Ridge', 'Random forest', 'Hist gradient boosting')


def datasets():
    d = load_diabetes(as_frame=True, scaled=False)
    x = d.data.drop(columns='sex').astype(float)
    yield 'diabetes', x, d.target.astype(float), dict(name='Diabetes progression', unit='target units', description='442 baseline patient records; one-year disease progression measure. Sex excluded from predictors. Research benchmark only; no clinical use.', source='https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html', shift_feature='bmi')
    s = sm.datasets.star98.load_pandas()
    columns = ['AVYRSEXP','AVSALK','PERSPENK','PTRATIO','PCTAF','PCTCHRT','PCTYRRND']
    x = s.exog[columns].astype(float)
    y = (100 * s.endog.NABOVE / s.endog.sum(axis=1)).astype(float)
    yield 'star98', x, y, dict(name='STAR98 school districts', unit='percentage points', description='303 California school-district aggregates from 1998; percentage of ninth graders above the national mathematics median. Seven school-resource/program variables; target counts, demographic and interaction terms excluded. Equal weight per district.', source='https://www.statsmodels.org/stable/datasets/generated/star98.html', shift_feature='AVYRSEXP')


def custom_dataset(path, target, shift_feature=None):
    df = pd.read_csv(path)
    if target not in df: raise ValueError(f'Target {target!r} not found')
    y = pd.to_numeric(df.pop(target), errors='raise')
    x = df.apply(pd.to_numeric, errors='raise').astype(float)
    good = np.isfinite(y)
    x, y = x.loc[good].replace([np.inf,-np.inf],np.nan).reset_index(drop=True), y.loc[good].reset_index(drop=True)
    if len(x) < 50 or x.shape[1] == 0 or x.isna().all().any() or y.nunique() < 2:
        raise ValueError('Need >=50 finite targets, nonconstant target, and numeric predictors without all-missing columns.')
    f = shift_feature or str(x.columns[0])
    if f not in x: raise ValueError('Shift feature must be a predictor')
    return 'custom', x, y, dict(name=Path(path).stem,unit='target units',description='User-supplied numeric CSV; provenance, leakage, consent, license and random split suitability must be reviewed independently.',source='',shift_feature=f)


def split_indices(n, seed):
    train, remaining = train_test_split(np.arange(n), test_size=.4, random_state=seed)
    cal, test = train_test_split(remaining, test_size=.5, random_state=seed+1000)
    return train, cal, test


def build_model(name, seed):
    models = {'Mean baseline':DummyRegressor(strategy='mean'), 'Ridge':Ridge(alpha=1.),
              'Random forest':RandomForestRegressor(n_estimators=100,min_samples_leaf=3,random_state=seed,n_jobs=1),
              'Hist gradient boosting':HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,l2_regularization=1.,early_stopping=False,random_state=seed)}
    steps = [SimpleImputer(strategy='median',keep_empty_features=True)]
    if name == 'Ridge': steps.append(StandardScaler())
    return make_pipeline(*steps,models[name])


def conformal_radius(y, pred, alpha=ALPHA):
    scores = np.sort(np.abs(np.asarray(y)-np.asarray(pred)))
    if not 0 < alpha < 1 or len(scores)==0: raise ValueError('Invalid alpha or empty calibration data')
    k = int(np.ceil((len(scores)+1)*(1-alpha)))
    if k > len(scores): raise ValueError('Calibration set too small for requested finite interval')
    return float(scores[k-1])


def metrics(y, pred, radius):
    return dict(rmse=float(np.sqrt(mean_squared_error(y,pred))),mae=float(mean_absolute_error(y,pred)),
                r2=float(r2_score(y,pred)),coverage=float(np.mean(np.abs(np.asarray(y)-pred)<=radius)),width=float(2*radius))


def perturb(x, train, family, level, shift_feature, seed):
    """Same latent masks/noise for all models and levels within a family/seed."""
    out=x.copy(deep=True)
    if family=='clean' or level==0: return out
    rng=np.random.default_rng(seed+{'noise':100,'missing':200,'outlier':300,'shift':400}[family])
    std=train.std(ddof=0).fillna(0).to_numpy()
    arr=out.to_numpy(copy=True)
    if family=='noise': arr += rng.standard_normal(arr.shape)*std*level
    elif family=='missing': arr[rng.random(arr.shape)<level]=np.nan
    elif family=='outlier':
        mask=rng.random(arr.shape)<level
        direction=rng.choice([-1.,1.],size=arr.shape)
        arr += mask*direction*std*5
    elif family=='shift':
        i=x.columns.get_loc(shift_feature); arr[:,i]+=level*std[i]
    else: raise ValueError('Unknown scenario')
    return pd.DataFrame(arr,columns=x.columns,index=x.index)


def js_divergence(reference, current):
    """Jensen-Shannon divergence in bits, quantile bins from training only; missing bin."""
    a,b=np.asarray(reference,float),np.asarray(current,float)
    valid=a[np.isfinite(a)]
    if len(valid)==0: edges=np.array([-np.inf,np.inf])
    else:
        cut=np.unique(np.quantile(valid,np.linspace(.1,.9,9)))
        edges=np.r_[-np.inf,cut,np.inf]
    def hist(v):
        f=np.isfinite(v); return np.r_[np.histogram(v[f],bins=edges)[0],(~f).sum()]
    return float(jensenshannon(hist(a),hist(b),base=2.)**2)


def summarize(values):
    a=np.asarray(values,float)
    return dict(mean=float(a.mean()),sd=float(a.std(ddof=1)) if len(a)>1 else 0.)


def fingerprint(x,y):
    return hashlib.sha256(pd.util.hash_pandas_object(x.assign(__target__=np.asarray(y)),index=False).values.tobytes()).hexdigest()


def evaluate(dataset, seeds=SEEDS):
    key,x,y,meta=dataset
    records=[]; drift_records=[]; importance_records=[]; split_records=[]
    for seed in seeds:
        ti,ci,vi=split_indices(len(x),seed)
        xt,xc,xv=x.iloc[ti],x.iloc[ci],x.iloc[vi]
        yt,yc,yv=y.iloc[ti],y.iloc[ci],y.iloc[vi]
        split_records.append(dict(seed=seed,train=len(ti),calibration=len(ci),test=len(vi),index_sha256=hashlib.sha256(np.concatenate([ti,ci,vi]).astype('<i8').tobytes()).hexdigest()))
        stress={}
        for family,level in SCENARIOS:
            v=perturb(xv,xt,family,level,meta['shift_feature'],seed)
            stress[family,level]=v
            drift_records.append(dict(seed=seed,family=family,level=level,features={c:js_divergence(xt[c],v[c]) for c in x.columns}))
        for name in MODELS:
            model=build_model(name,seed).fit(xt,yt)
            radius=conformal_radius(yc,model.predict(xc))
            clean=metrics(yv,model.predict(xv),radius)
            for (family,level),v in stress.items():
                met=metrics(yv,model.predict(v),radius)
                records.append(dict(seed=seed,model=name,family=family,level=level,**met,rmse_change_pct=100*(met['rmse']/max(clean['rmse'],1e-12)-1)))
            imp=permutation_importance(model,xv,yv,scoring='neg_mean_absolute_error',n_repeats=5,random_state=seed,n_jobs=1)
            for f,v in zip(x.columns,imp.importances_mean): importance_records.append(dict(seed=seed,model=name,feature=f,mae_increase=float(v)))
    summary=[]
    metric_names=('rmse','mae','r2','coverage','width','rmse_change_pct')
    for model in MODELS:
        for family,level in SCENARIOS:
            rs=[r for r in records if r['model']==model and r['family']==family and r['level']==level]
            summary.append(dict(model=model,family=family,level=level,**{m:summarize([r[m] for r in rs]) for m in metric_names}))
    importance={model:[dict(feature=f,**summarize([r['mae_increase'] for r in importance_records if r['model']==model and r['feature']==f])) for f in x.columns] for model in MODELS}
    drift=[]
    for family,level in SCENARIOS:
        rows=[r['features'] for r in drift_records if r['family']==family and r['level']==level]
        drift.append(dict(family=family,level=level,features={f:summarize([r[f] for r in rows]) for f in x.columns},mean_js=summarize([np.mean(list(r.values())) for r in rows])))
    worst=[]; correlation=[]
    for model in MODELS:
        s=[r for r in summary if r['model']==model]
        w=max(s[1:],key=lambda r:r['rmse']['mean'])
        worst.append(dict(model=model,clean_rmse=s[0]['rmse']['mean'],worst_rmse=w['rmse']['mean'],worst_family=w['family'],worst_level=w['level'],worst_coverage=min(r['coverage']['mean'] for r in s[1:])))
        loss=[r['rmse_change_pct']['mean'] for r in s[1:]]; shift=[r['mean_js']['mean'] for r in drift[1:]]
        rho=float(spearmanr(shift,loss).statistic) if np.std(loss)>1e-10 and np.std(shift)>0 else None
        correlation.append(dict(model=model,spearman_rho=rho))
    for row in worst:
        row['pareto']=not any(other['clean_rmse']<=row['clean_rmse'] and other['worst_rmse']<=row['worst_rmse'] and (other['clean_rmse']<row['clean_rmse'] or other['worst_rmse']<row['worst_rmse']) for other in worst)
    ranking=[]
    clean_order=sorted(MODELS,key=lambda m:next(r['rmse']['mean'] for r in summary if r['model']==m and r['family']=='clean'))
    for family,level in SCENARIOS:
        order=sorted(MODELS,key=lambda m:next(r['rmse']['mean'] for r in summary if r['model']==m and r['family']==family and r['level']==level))
        ranking.append(dict(family=family,level=level,order=order,winner_changed=order[0]!=clean_order[0]))
    return dict(id=key,**meta,n_samples=len(x),n_features=x.shape[1],features=list(x.columns),data_sha256=fingerprint(x,y),splits=split_records,summary=summary,permutation_importance=importance,drift=drift,frontier=worst,ranking=ranking,drift_loss_correlation=correlation,raw=records)


def run(selected=None,seeds=SEEDS):
    with threadpool_limits(limits=1):
        results=[evaluate(d,seeds) for d in (list(datasets()) if selected is None else selected)]
    return dict(schema_version=1,project_version=__version__,alpha=ALPHA,seeds=list(seeds),models=list(MODELS),scenarios=[dict(family=f,level=l) for f,l in SCENARIOS],environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,scikit_learn=sklearn.__version__,statsmodels=statsmodels.__version__),datasets=results)


def write_report(report,out):
    out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,default=ROOT/'site'/'results.json'); p.add_argument('--csv',type=Path); p.add_argument('--target'); p.add_argument('--shift-feature'); p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS)); args=p.parse_args()
    if args.csv and not args.target: p.error('--csv requires --target')
    if len(set(args.seeds))!=len(args.seeds) or any(not 0<=s<2**32-1000 for s in args.seeds): p.error('Use distinct nonnegative seeds below 2^32-1000')
    selected=[custom_dataset(args.csv,args.target,args.shift_feature)] if args.csv else None
    report=run(selected,args.seeds); write_report(report,args.out)
    for d in report['datasets']:
        print(d['name'],d['n_samples'],'rows;',len(d['raw']),'evaluations')
        for r in d['frontier']: print(f"  {r['model']:23s} clean RMSE={r['clean_rmse']:.3f}; worst={r['worst_rmse']:.3f}; min stressed coverage={r['worst_coverage']:.1%}")
    print('Saved',args.out)

if __name__=='__main__': main()
