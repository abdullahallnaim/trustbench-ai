import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from trustbench.benchmark import (ALPHA,MODELS,SCENARIOS,SEEDS,build_model,conformal_radius,datasets,js_divergence,metrics,perturb,split_indices,custom_dataset)
from trustbench.api import app
from trustbench.build_site import build
ROOT=Path(__file__).resolve().parents[1]

def test_splits_disjoint_complete_repeatable():
    a=split_indices(442,11); b=split_indices(442,11)
    assert len(set(np.concatenate(a)))==442
    assert all(np.array_equal(x,y) for x,y in zip(a,b))
    assert [len(x) for x in a]==[265,88,89]

def test_conformal_order_statistic():
    assert conformal_radius(np.arange(1,11),np.zeros(10),.2)==9
    with pytest.raises(ValueError): conformal_radius([1],[0],.1)

def test_metrics():
    r=metrics([1,2,3],np.array([1,2,3]),.5)
    assert r=={'rmse':0.,'mae':0.,'r2':1.,'coverage':1.,'width':1.}

def test_no_mutation_and_nested_masks():
    x=pd.DataFrame({'a':np.arange(100.),'b':np.arange(100.)}); copy=x.copy()
    lo=perturb(x,x,'missing',.05,'a',11); hi=perturb(x,x,'missing',.30,'a',11)
    assert np.all(~lo.isna().to_numpy()|hi.isna().to_numpy())
    pd.testing.assert_frame_equal(x,copy)
    pd.testing.assert_frame_equal(lo,perturb(x,x,'missing',.05,'a',11))

def test_shift_single_feature():
    x=pd.DataFrame({'a':[1.,2.,3.],'b':[4.,5.,6.]}); y=perturb(x,x,'shift',2.,'a',11)
    np.testing.assert_allclose(y.a-x.a,2*x.a.std(ddof=0)); np.testing.assert_array_equal(y.b.to_numpy(),x.b.to_numpy())

def test_drift_bounds_and_missing():
    x=np.arange(20.)
    assert js_divergence(x,x)==pytest.approx(0)
    assert 0<js_divergence(x,x+10)<=1
    assert js_divergence(x,np.full(20,np.nan))==pytest.approx(1)

def test_data_and_train_only_preprocessing():
    for _,x,y,_ in datasets():
        assert len(x)==len(y) and np.isfinite(y).all()
        assert not {'NABOVE','NBELOW','sex'} & set(x.columns)
    x=pd.DataFrame({'x':[0.,2.,np.nan]}); model=build_model('Ridge',11).fit(x,[0.,1.,2.]); assert model.steps[0][1].statistics_[0]==1

def test_custom_csv(tmp_path):
    file=tmp_path/'test.csv';pd.DataFrame({'a':range(60),'target':range(60)}).to_csv(file,index=False)
    key,x,y,meta=custom_dataset(file,'target','a');assert key=='custom' and list(x.columns)==['a'] and len(y)==60
    with pytest.raises(ValueError):custom_dataset(file,'not_found')

def test_report_consistency():
    r=json.loads((ROOT/'site/results.json').read_text());assert r['alpha']==ALPHA and r['seeds']==list(SEEDS)
    for d in r['datasets']:
        assert len(d['raw'])==len(MODELS)*len(SCENARIOS)*len(SEEDS)
        assert len(d['summary'])==len(MODELS)*len(SCENARIOS)
        assert len({(x['model'],x['seed'],x['family'],x['level']) for x in d['raw']})==len(d['raw'])
        for s in d['summary']:
            raw=[x['rmse'] for x in d['raw'] if (x['model'],x['family'],x['level'])==(s['model'],s['family'],s['level'])]
            assert s['rmse']['mean']==pytest.approx(np.mean(raw))
            assert 0<=s['coverage']['mean']<=1
            if s['family']=='clean':assert s['rmse_change_pct']['mean']==pytest.approx(0)
        for row in d['frontier']:
            assert row['worst_rmse']==max(s['rmse']['mean'] for s in d['summary'] if s['model']==row['model'] and s['family']!='clean')

def test_api():
    client=TestClient(app);assert client.get('/api/health').json()['report_available'];assert len(client.get('/api/datasets').json())==2
    assert client.get('/api/datasets/diabetes').status_code==200
    assert client.get('/api/datasets/unknown').status_code==404
    assert 'TrustBench AI' in client.get('/').text
    assert client.get('/docs').status_code==200

def test_site_build(tmp_path):
    path=build(output=tmp_path/'index.html'); html=path.read_text(); assert '__REPORT_JSON__' not in html and 'benchmark-data' in html
