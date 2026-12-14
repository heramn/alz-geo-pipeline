"""Fast checks that need no GEO download.

Synthetic-data tests cover the train-only floor, probe masks, rank transform
and the select-then-fit model. The results tests confirm that the committed
results files hold the numbers reported in the manuscript.
"""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import analysis as A  # noqa: E402

RESULTS = os.path.join(ROOT, "results")


# ------------------------------------------------------------ synthetic data
def synthetic(n=80, n_bg=600, n_hi=200, seed=0):
    """Background probes near 6, expressed probes near 11, weak signal in a few dim probes."""
    rs = np.random.RandomState(seed)
    y = np.repeat([0, 1], n // 2)
    bg = rs.normal(6.0, 0.3, size=n_bg) + rs.normal(0.0, 0.05, size=(n, n_bg))
    bg[:, :20] += 0.05 * y[:, None]
    hi = rs.normal(11.0, 1.0, size=(n, n_hi))
    return np.hstack([bg, hi]), y


def test_floor_sits_between_background_and_expressed():
    X, _ = synthetic()
    T = A.floor_of(X)
    assert 6.0 < T < 11.0


def test_floor_is_deterministic():
    X, _ = synthetic()
    T1 = A.floor_of(X[:40])
    T2 = A.floor_of(X[:40])
    assert T1 == T2


def test_masks_are_disjoint_and_ranked_rows_are_bounded():
    X, _ = synthetic()
    T = A.floor_of(X)
    dim = A.RULES["STRICT-100"](X, T)
    bright = A.RULES["DETECTED"](X, T)
    assert dim.sum() > 0 and bright.sum() > 0
    assert not np.any(dim & bright)
    Xtr, Xte, k = A.prep(X[:40], X[40:], "STRICT-100", T)
    assert k > 0
    assert Xtr.shape[1] == Xte.shape[1] == k
    assert Xtr.min() > 0 and Xtr.max() <= 1


def test_rank_transform_ignores_per_sample_shift():
    X, _ = synthetic()
    np.testing.assert_allclose(A.rank_rows(X[:5]), A.rank_rows(X[:5] + 3.0))


def test_fit_score_returns_probabilities_and_is_deterministic():
    X, y = synthetic()
    tr = np.r_[0:30, 40:70]
    te = np.r_[30:40, 70:80]
    p1 = A.fit_score(X[tr], y[tr], X[te])
    p2 = A.fit_score(X[tr], y[tr], X[te])
    assert p1.shape == (len(te),)
    assert np.all((p1 >= 0) & (p1 <= 1))
    np.testing.assert_array_equal(p1, p2)


# ------------------------------------------------- committed results files
def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def test_cohort_sizes():
    d = load("results_anm.json")["A1"]
    assert d["60->61|STRICT-100"]["n_probes"] == 11850
    assert d["61->60|STRICT-100"]["n_probes"] == 13460
    assert d["60->61|DETECTED"]["n_probes"] == 7998
    assert d["61->60|DETECTED"]["n_probes"] == 8176


@pytest.mark.parametrize("key,expected", [
    ("60->61|STRICT-100", 0.758),
    ("61->60|STRICT-100", 0.723),
    ("60->61|DETECTED", 0.886),
    ("61->60|DETECTED", 0.864),
    ("60->61|DET_minus_DARK", 0.128),
    ("61->60|DET_minus_DARK", 0.140),
])
def test_headline_cross_cohort_auroc(key, expected):
    assert round(load("results_anm.json")["A1"][key]["obs"], 3) == expected


@pytest.mark.parametrize("key,null_mean,null_max", [
    ("60->61|STRICT-100", 0.497, 0.672),
    ("61->60|STRICT-100", 0.498, 0.636),
])
def test_permutation_null(key, null_mean, null_max):
    t = load("results_anm.json")["T1"][key]
    assert t["n_perm"] == 1000
    assert round(t["null_mean"], 3) == null_mean
    assert round(t["null_max"], 3) == null_max
    assert t["p_value"] == pytest.approx(1 / 1001)
