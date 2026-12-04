import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from trustbench.fare import corrupt, rank_corr, response_weights, Signature, rmse
from trustbench.benchmark import split_indices


def sample():
    rng = np.random.default_rng(7)
    x = pd.DataFrame(rng.normal(size=(100, 3)), columns=['a', 'b', 'c'])
    x['b'] = x['a'] + .05 * x['b']
    return x


def test_shuffle_preserves_marginal_and_changes_dependence():
    x = sample()
    y = corrupt(x, x, 'shuffle', 1., 'a', 11)
    assert np.array_equal(np.sort(x['a']), np.sort(y['a']))
    assert x[['b', 'c']].equals(y[['b', 'c']])
    assert abs(y.corr().loc['a', 'b']) < .6
    assert not x.equals(y)
    assert y.equals(corrupt(x, x, 'shuffle', 1., 'a', 11))


def test_constant_model_weights_uniform():
    x = sample()
    model = DummyRegressor().fit(x, np.ones(len(x)))
    assert np.allclose(response_weights(model, x, 7), np.ones(3) / 3)


def test_response_weights_are_normalized():
    x = sample()
    model = Ridge().fit(x, x['a'] * 5)
    weights = response_weights(model, x, 7)
    assert np.all(weights >= 0)
    assert np.isclose(weights.sum(), 1)


def test_signature_clean_identity_and_label_free():
    x = sample()
    model = Ridge().fit(x, x['a'] * 5)
    sig = Signature(model, x, 7)
    assert np.allclose(sig.transform(x), np.zeros(4), atol=1e-10)
    shifted = corrupt(x, x, 'shuffle', 1., 'a', 7)
    s = sig.transform(shifted)
    assert np.allclose(s[:2], 0, atol=1e-10)
    assert s[2] > 0
    assert np.all(np.isfinite(s))


def test_rank_corr_constant_and_missing():
    x = sample()
    x['c'] = 1.
    x.loc[0:3, 'a'] = np.nan
    a = rank_corr(x, x.median())
    assert np.all(np.isfinite(a))
    assert np.allclose(a, a.T)
    assert np.all(np.abs(a) <= 1+1e-12)


def test_source_target_split_disjoint():
    train, calibration, test = map(set, split_indices(100, 101))
    assert not (train & calibration or train & test or calibration & test)
    assert len(train | calibration | test) == 100
    assert rmse(np.array([0, 2]), np.array([1, 1])) == 1
