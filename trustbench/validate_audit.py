"""Frozen V2 independent-dataset audit validation, with upstream LURE estimator."""
import argparse
import json
import platform
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
import statsmodels.api as sm
from scipy.stats import binomtest
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from .benchmark import build_model, fingerprint, split_indices
from .fare import corrupt, response_weights
from .audit import Encoding, partitions, loss_model, design, audit_scores
from .upstream_lure import FancyUnbiasedRiskEstimator

SEEDS = (1103, 1217)
MODELS = ('Ridge', 'Random forest')
FAMILIES = {'noise': (.25, 1.), 'missing': (.05, .30), 'outlier': (.02, .10), 'shift': (.5, 2.), 'shuffle': (.25, 1.)}
FRACTIONS = (.10, .20, .40)
METHODS = ('random_labels', 'uniform_residual', 'loss_strata', 'fare_audit', 'lure', 'ppat_fixed')
LABEL_FREE = ('no_change', 'clean_dle', 'aug_dle')
REPS = 96


def seasonal(t, period):
    t = np.asarray(t, float)
    return pd.DataFrame({'time': t, 'sin': np.sin(2*np.pi*t/period), 'cos': np.cos(2*np.pi*t/period)})


def new_datasets():
    from plotnine import data as p
    d = p.midwest
    yield 'midwest', d[['area','poptotal','perchsd','percollege','inmetro']], d.percbelowpoverty, 'group', d.state, 'https://plotnine.org/reference/midwest.html'
    d = sm.datasets.fertility.load_pandas().data
    yield 'fertility', d[['1970','1980','1990','2000']], d['2010'], 'random', None, 'https://www.statsmodels.org/stable/datasets/generated/fertility.html'
    d = p.msleep
    yield 'msleep', np.log1p(d[['bodywt','brainwt']]), d.sleep_total, 'random', None, 'https://plotnine.org/reference/msleep.html'
    d = sm.datasets.macrodata.load_pandas().data
    x = d[['year','quarter','unemp','infl','tbilrate','realint']]
    yield 'macrodata', x, 100*d.realgdp.pct_change(), 'time', d.year*4+d.quarter, 'https://www.statsmodels.org/stable/datasets/generated/macrodata.html'
    d = sm.datasets.co2.load_pandas().data
    t = np.arange(len(d))/52.1775
    yield 'co2', seasonal(t,1), d.co2, 'time', t, 'https://www.statsmodels.org/stable/datasets/generated/co2.html'
    d = sm.datasets.elnino.load_pandas().data
    y = d.iloc[:,1:].to_numpy().ravel(); t = np.arange(len(y))/12
    yield 'elnino', seasonal(t,1), y, 'time', t, 'https://www.statsmodels.org/stable/datasets/generated/elnino.html'
    d = p.economics.sort_values('date')
    x = d[['pce','pop','psavert','unemploy']].assign(month=d.date.dt.month, time=np.arange(len(d)))
    yield 'economics', x, d.uempmed, 'time', d.date, 'https://plotnine.org/reference/economics.html'
    d = p.txhousing.sort_values(['year','month','city'])
    x = d[['year','month','sales','listings','inventory']]
    yield 'txhousing', x, np.log(d['median'].where(d['median']>0)), 'time', d.year*12+d.month, 'https://plotnine.org/reference/txhousing.html'
    d = p.meat.sort_values('date')
    x = d[['veal','pork','lamb_and_mutton']].assign(month=d.date.dt.month,time=np.arange(len(d)))
    yield 'meat', x, d.beef, 'time', d.date, 'https://plotnine.org/reference/meat.html'
    d = sm.datasets.sunspots.load_pandas().data
    yield 'sunspots', seasonal(d.YEAR.to_numpy(),11), d.SUNACTIVITY, 'time', d.YEAR, 'https://www.statsmodels.org/stable/datasets/generated/sunspots.html'


def prepared(item):
    key,x,y,kind,axis,source=item
    x=pd.DataFrame(x).astype(float).reset_index(drop=True).replace([np.inf,-np.inf],np.nan)
    y=pd.Series(np.asarray(y,float)); valid=np.isfinite(y)
    axis=None if axis is None else np.asarray(axis)[valid]
    x=x.loc[valid].reset_index(drop=True); y=y.loc[valid].reset_index(drop=True)
    if len(x)<50 or x.shape[1]==0: raise ValueError(key)
    return key,x,y,kind,axis,source


def split(n, kind, axis, seed):
    if kind=='time':
        u=np.unique(axis); a=u[int(.6*len(u))]; b=u[int(.8*len(u))]
        ix=np.arange(n); parts=(ix[axis<a],ix[(axis>=a)&(axis<b)],ix[axis>=b])
    elif kind=='group': parts=partitions(n,axis,seed)
    else: parts=split_indices(n,seed)
    rng=np.random.default_rng(seed+41000)
    return tuple(np.sort(rng.choice(p,cap,replace=False)) if len(p)>cap else np.sort(p) for p,cap in zip(parts,(1000,350,240)))


def srs_indices(n,b,reps,rng):
    return np.argsort(rng.random((reps,n)),axis=1)[:,:b]


def stratified_mc(loss,proxy,groups,counts,reps,rng,draws=None):
    n=len(loss); residual=loss-proxy; est=np.full(reps,float(proxy.mean())); var=np.zeros(reps)
    for j,(g,b) in enumerate(zip(groups,counts)):
        idx=g[srs_indices(len(g),int(b),reps,rng)] if draws is None else draws[j]
        sample=residual[idx]; w=len(g)/n
        est+=w*sample.mean(axis=1)
        if b<len(g):
            if b<2: raise ValueError('Need two labels per non-census stratum')
            var+=w*w*(1-b/len(g))*sample.var(axis=1,ddof=1)/b
    half=1.959963984540054*np.sqrt(var); truth=float(loss.mean())
    return est,float(np.mean(np.abs(est-truth)<=half)),float(np.mean(2*half))


def pps_indices(scores,b,reps,rng):
    s=np.maximum(np.asarray(scores,float),0); s+=max(.05*float(s.mean()),1e-12)
    order=np.argsort(-(rng.gumbel(size=(reps,len(s)))+np.log(s)),axis=1)[:,:b]
    w=s[order]; denom=s.sum()-np.cumsum(w,axis=1)+w
    return order,w/denom


def lure_mc(loss,center,score,b,reps,rng):
    ix,q=pps_indices(score,b,reps,rng)
    estimator=FancyUnbiasedRiskEstimator(None,SimpleNamespace(test_idxs=np.arange(len(loss))))
    # Execute the upstream estimator for each draw, using centered or raw losses.
    return np.array([estimator.estimate(np.zeros(b),loss[i]-center[i],p) for i,p in zip(ix,q)])


def audit_batch(loss,clean,aug,second,distance,b,reps,seed):
    rng=np.random.default_rng(seed); n=len(loss); truth=float(loss.mean()); zero=np.zeros(n)
    uniform=design(zero,b,1); ix=[srs_indices(n,b,reps,rng)]
    plans={'random_labels':(zero,uniform),'uniform_residual':(aug,uniform),
           'loss_strata':(aug,design(aug,b)),'fare_audit':(aug,design(audit_scores(clean,aug,distance),b))}
    out={}
    for name,(p,(g,k)) in plans.items():
        est,c,w=stratified_mc(loss,p,g,k,reps,rng,ix if name in ('random_labels','uniform_residual') else None)
        out[name]=dict(rmse=float(100*np.sqrt(np.mean((est-truth)**2))),bias=float(100*np.mean(est-truth)),coverage=c,width=float(100*w))
    centered=aug-aug.mean()
    for name,c,score in [('lure',zero,np.sqrt(np.maximum(second,0))),('ppat_fixed',centered,np.sqrt(np.maximum(second-2*centered*aug+centered**2,0)))]:
        est=lure_mc(loss,c,score,b,reps,rng)
        out[name]=dict(rmse=float(100*np.sqrt(np.mean((est-truth)**2))),bias=float(100*np.mean(est-truth)),coverage=None,width=None)
    return out


def run(selected=None,reps=REPS):
    rows=[]; meta=[]
    conditions=[(f,l) for f,levels in FAMILIES.items() for l in levels]; targets=[('clean',0.)]+[(f,l[-1]) for f,l in FAMILIES.items()]
    with threadpool_limits(limits=1):
        for di,item in enumerate(new_datasets()):
            key,x,y,kind,axis,source=prepared(item)
            if selected and key not in selected: continue
            md=dict(dataset=key,n=len(x),features=list(x),split=kind,source=source,sha256=fingerprint(x,y),splits=[]);meta.append(md)
            for seed in SEEDS:
                ti,ci,vi=split(len(x),kind,axis,seed); xt,xc,xv=x.iloc[ti],x.iloc[ci],x.iloc[vi]; yt,yc,yv=y.iloc[ti],y.iloc[ci],y.iloc[vi]
                if min(len(ti),len(ci),len(vi))<6: raise ValueError(f'Insufficient rows {key}')
                md['splits'].append(dict(seed=seed,train=len(ti),calibration=len(ci),target=len(vi),indices=[a.tolist() for a in (ti,ci,vi)]))
                enc=Encoding(xt); tr,rc=enc(xt),enc(xc); shift=str(x.columns[0]); cal={q:corrupt(xc,xt,*q,shift,seed+10000) for q in conditions};cal[('clean',0.)]=xc
                target={q:corrupt(xv,xt,*q,shift,seed+20000) for q in targets}; aa={q:enc(v) for q,v in cal.items()}
                for mi,name in enumerate(MODELS):
                    model=build_model(name,seed).fit(xt,yt); base=max(float(np.mean((yc-model.predict(xc))**2)),1e-12)
                    ll={q:np.asarray((yc-model.predict(v))**2/base) for q,v in cal.items()}; clean=loss_model(rc,ll['clean',0.],seed)
                    w=np.sqrt(np.tile(response_weights(model,xt,seed),2)); nn=NearestNeighbors(n_neighbors=1).fit(tr*w)
                    for fi,q in enumerate(targets):
                        keep=[k for k in cal if k[0]!=q[0] or k[0]=='clean']; z=np.concatenate([aa[k] for k in keep]); l=np.concatenate([ll[k] for k in keep])
                        aug=loss_model(z,l,seed); second=loss_model(z,l**2,seed); v=target[q]; e=enc(v)
                        cp,ap,sp=clean.predict(e),aug.predict(e),second.predict(e); dist=nn.kneighbors(e*w)[0].ravel()
                        # Reveal outcomes only after fitting all predictors and defining acquisition scores.
                        loss=np.asarray((yv-model.predict(v))**2/base)
                        budgets=[]
                        for bi,frac in enumerate(FRACTIONS):
                            b=min(len(v),max(6,int(np.ceil(frac*len(v)))))
                            metrics=audit_batch(loss,cp,ap,sp,dist,b,reps,seed+100000*di+10000*mi+1000*fi+bi)
                            budgets.append(dict(fraction=frac,budget=b,methods=metrics))
                        rows.append(dict(dataset=key,seed=seed,model=name,family=q[0],level=q[1],n=len(v),actual=float(loss.mean()),label_free=dict(no_change=1.,clean_dle=float(cp.mean()),aug_dle=float(ap.mean())),budgets=budgets))
            print('Completed',key,flush=True)
    import plotnine
    return dict(status='independent-dataset validation; convenience sample, not preregistered',datasets=meta,rows=rows,repetitions=reps,environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,statsmodels=statsmodels.__version__,plotnine=plotnine.__version__))


def paired_stats(candidate,baseline):
    a,b=np.asarray(candidate,float),np.asarray(baseline,float); log=np.log(np.maximum(a,1e-12)/np.maximum(b,1e-12)); rng=np.random.default_rng(20261206)
    boot=np.exp(log[rng.integers(0,len(log),size=(10000,len(log)))].mean(axis=1)); win=int((a<b-1e-10).sum()); loss=int((a>b+1e-10).sum())
    return dict(geometric_ratio=float(np.exp(log.mean())),bootstrap95=np.quantile(boot,[.025,.975]).tolist(),wins=win,losses=loss,ties=len(a)-win-loss,sign_p=float(binomtest(win,win+loss).pvalue) if win+loss else 1.)


def summary(report):
    rows=report['rows']; ids=[m['dataset'] for m in report['datasets']]
    def aggregate(sub):
        return dict(n=len(sub),label_free_mae={m:float(100*np.mean([abs(r['actual']-r['label_free'][m]) for r in sub])) for m in LABEL_FREE},budgets={str(f):{m:{k:float(np.mean([b['methods'][m][k] for r in sub for b in r['budgets'] if b['fraction']==f])) if not(m in ('lure','ppat_fixed') and k in ('coverage','width')) else None for k in ('rmse','bias','coverage','width')} for m in METHODS} for f in FRACTIONS})
    groups={}; comparisons={}
    for mode,sub in [('stress',[r for r in rows if r['family']!='clean']),('natural',[r for r in rows if r['family']=='clean'])]:
        by={d:aggregate([r for r in sub if r['dataset']==d]) for d in ids}
        macro=dict(n=len(sub),label_free_mae={m:float(np.mean([x['label_free_mae'][m] for x in by.values()])) for m in LABEL_FREE},budgets={str(f):{m:{k:float(np.mean([x['budgets'][str(f)][m][k] for x in by.values()])) if not(m in ('lure','ppat_fixed') and k in ('coverage','width')) else None for k in ('rmse','bias','coverage','width')} for m in METHODS} for f in FRACTIONS})
        groups[mode]=dict(macro=macro,by_dataset=by)
        comparisons[mode]={str(f):{m:paired_stats([by[d]['budgets'][str(f)]['fare_audit']['rmse'] for d in ids],[by[d]['budgets'][str(f)][m]['rmse'] for d in ids]) for m in METHODS if m!='fare_audit'} for f in FRACTIONS}
    return dict(status=report['status'],n=len(rows),datasets=[{k:v for k,v in d.items() if k!='splits'} for d in report['datasets']],repetitions=report['repetitions'],environment=report['environment'],groups=groups,comparisons=comparisons)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--datasets',nargs='+');p.add_argument('--reps',type=int,default=REPS);p.add_argument('--out',type=Path,default=Path('research/v2/validation_raw.json'));args=p.parse_args()
    r=run(args.datasets,args.reps); s=summary(r);args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n');args.out.with_name('validation_summary.json').write_text(json.dumps(s,allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps({'n':s['n'],'stress':s['groups']['stress']['macro'],'natural':s['groups']['natural']['macro'],'primary':s['comparisons']['stress']['0.2']},indent=2))

if __name__=='__main__':main()
