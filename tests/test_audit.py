import itertools
import numpy as np
import pandas as pd
from trustbench.audit import design, sample_labels, corrected_estimate, design_variance, audit_scores, audit_designs, partitions, Encoding


def test_design_budget_and_partition():
    for n in [6,7,23,100]:
        for b in range(1,n+1):
            g,k=design(np.arange(n),b)
            assert sum(k)==b and np.all(k>=1)
            assert np.array_equal(np.sort(np.concatenate(g)),np.arange(n))
            assert all(c<=len(a) for a,c in zip(g,k))


def test_unbiased_and_exact_variance_by_enumeration():
    p=np.array([1.,3.,4.,2.,5.,6.,7.,8.,9.]); y=np.array([2.,1.,9.,3.,7.,2.,5.,0.,9.])
    groups,k=design(p,6)
    outcomes=[]
    for s in itertools.product(*(list(itertools.combinations(g,int(b))) for g,b in zip(groups,k))):
        samples=[np.asarray(v) for v in s]
        outcomes.append(corrected_estimate(p,groups,samples,[y[v] for v in samples]))
    assert np.isclose(np.mean(outcomes),y.mean())
    assert np.isclose(np.var(outcomes),design_variance(y-p,groups,k))


def test_census_and_perfect_proxy():
    y=np.arange(12.)
    assert design_variance(y,*design(y,len(y)))==0.
    assert design_variance(np.zeros(12),*design(y,6))==0.
    g,k=design(y,6); s=sample_labels(g,k,np.random.default_rng(3))
    assert corrected_estimate(y,g,s,[y[v] for v in s])==y.mean()


def test_stratification_never_needs_labels():
    clean=np.linspace(0,1,24); aug=clean**2; dist=clean[::-1]
    score=audit_scores(clean,aug,dist); assert len(score)==len(clean)
    g,k=design(score,8); assert sum(k)==8
    d=audit_designs(clean,aug,dist,np.zeros(24),8)
    assert all(v>=0 and np.isfinite(v) for v in d.values())


def test_group_split_and_encoding():
    g=np.repeat(np.arange(20),3)
    t,c,v=partitions(len(g),g,607)
    assert not (set(g[t]) & set(g[c]) or set(g[t]) & set(g[v]) or set(g[c]) & set(g[v]))
    a=pd.DataFrame({'a':[1.,2.,3.],'b':[1.,1.,1.]}); enc=Encoding(a)
    z=enc(pd.DataFrame({'a':[np.nan],'b':[3.]})); assert np.all(np.isfinite(z)) and z[0,2]==1
