import itertools
import numpy as np
from trustbench.audit import design
from trustbench.validate_audit import pps_indices, lure_mc, stratified_mc, split, paired_stats, new_datasets, prepared
from trustbench.upstream_lure import FancyUnbiasedRiskEstimator
from types import SimpleNamespace


def test_lure_exact_enumeration():
    n=4; b=2; loss=np.array([1.,4.,2.,8.]); w=np.array([1.,2.,3.,4.]); center=np.array([1.,0.,-1.,0.]); e=FancyUnbiasedRiskEstimator(None,SimpleNamespace(test_idxs=np.arange(n)))
    for c in [np.zeros(n),center]:
        expectation=0.
        for i,j in itertools.permutations(range(n),2):
            ix=np.array([i,j]); q=np.array([w[i]/w.sum(),w[j]/(w.sum()-w[i])]); expectation+=q.prod()*e.estimate(np.zeros(b),loss[ix]-c[ix],q)
        assert np.isclose(expectation,loss.mean())


def test_pps_probabilities_and_census():
    w=np.arange(1.,8.);ix,q=pps_indices(w,5,20,np.random.default_rng(1)); s=w+.05*w.mean()
    assert all(len(set(v))==5 for v in ix)
    assert np.allclose(q[:,0],s[ix[:,0]]/s.sum())
    assert np.all((q>0)&(q<=1+1e-10))
    l=np.arange(7.);center=l-l.mean(); assert np.allclose(lure_mc(l,center,w,7,10,np.random.default_rng(2)),l.mean())


def test_strata_census_and_perfect_proxy():
    y=np.arange(12.);g,b=design(y,6);e,c,w=stratified_mc(y,y,g,b,12,np.random.default_rng(3)); assert np.allclose(e,y.mean()) and c==1 and w==0


def test_temporal_group_splits():
    a=np.repeat(np.arange(20),5);t,c,v=split(len(a),'time',a,1103);assert a[t].max()<a[c].min() and a[c].max()<a[v].min()
    t,c,v=split(len(a),'group',a,1103);assert not(set(a[t])&set(a[c]) or set(a[t])&set(a[v]) or set(a[c])&set(a[v]))


def test_new_tasks_and_paired_stats():
    tasks=[prepared(x) for x in new_datasets()];assert len(tasks)==10 and len({x[0] for x in tasks})==10
    assert sum(x[3]=='time' for x in tasks)==7
    s=paired_stats([1,2,3],[2,4,6]);assert np.isclose(s['geometric_ratio'],.5) and s['wins']==3 and s['sign_p']==.25


def test_upstream_ppi_fixed_lambda_parity():
    from trustbench.upstream_ppi import ppi_mean_fixed_lambda
    rng=np.random.default_rng(123); loss=rng.lognormal(size=60); proxy=rng.lognormal(size=60)
    ix=np.stack([rng.choice(60,12,replace=False) for _ in range(24)])
    g,b=design(np.zeros(60),12,1)
    est,_,_=stratified_mc(loss,proxy,g,b,len(ix),rng,[ix])
    author=np.array([float(ppi_mean_fixed_lambda(loss[i],proxy[i],proxy,lam=1.)[0]) for i in ix])
    assert np.allclose(est,author,rtol=1e-12,atol=1e-12)
