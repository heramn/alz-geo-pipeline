#!/usr/bin/env python3
"""Age and chip confound checks for the dim-probe paper (C1-C6).

C1 cross-cohort age+sex baseline       C4 age-matched test subsets
C2 probe ranks with age+sex removed    C5 BeadChip x diagnosis balance
C3 dim score beyond age+sex (LR test)  C6 whole BeadChips held out in CV

Reuses analysis.py, so floor, mask, rank transform, F-test top-500 and XGBoost
settings are identical. AddNeuroMed centres only (DCR excluded).

Usage (from the repo root):
    python checks/confounds.py [OUT_JSON] [--nseeds N]   # default output/confounds.json
"""
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
args = [x for x in sys.argv[1:] if not x.startswith("--")]
NSEEDS = int(sys.argv[sys.argv.index("--nseeds") + 1]) if "--nseeds" in sys.argv else 10
if "--nseeds" in sys.argv:
    args = [x for x in args if x != sys.argv[sys.argv.index("--nseeds") + 1]]
out_path = args[0] if args else os.path.join(ROOT, "output", "confounds.json")
import analysis as A  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

A.CONFIG["EXCLUDE_SITES"] = ["DCR"]
os.makedirs(os.path.dirname(out_path), exist_ok=True)
D, info = A.load_data()
OUT = dict(data=info)
SEEDS = [A.CONFIG["SEED"]] + [s for s in range(NSEEDS) if s != A.CONFIG["SEED"]][:NSEEDS - 1]


def P(*a):
    print(*a, flush=True)


def save():
    with open(out_path, "w") as f:
        json.dump(OUT, f, indent=2, default=A._jsonable)


def covmat(g):
    age = np.nan_to_num(D[g]["age"], nan=float(np.nanmedian(D[g]["age"])))
    return np.column_stack([age, D[g]["sex"]]).astype(float)


def residualize(R, C):
    """Remove the linear effect of covariates C from every column of R (label-free)."""
    Z = np.column_stack([np.ones(len(C)), C])
    beta, *_ = np.linalg.lstsq(Z, R, rcond=None)
    return R - Z @ beta + R.mean(axis=0)


def scores(a, b, rule="STRICT-100", seed=None, resid=False):
    Xa, ya, Xb = D[a]["X"], D[a]["y"], D[b]["X"]
    T = A.floor_of(Xa)
    Ra, Rb, n = A.prep(Xa, Xb, rule, T)
    if resid:
        Ra, Rb = residualize(Ra, covmat(a)), residualize(Rb, covmat(b))
    return A.fit_score(Ra, ya, Rb, seed=seed), n


DIRS = A.directions()

# C1 fair age+sex baseline: trained on one cohort, scored on the other
P("C1 cross-cohort age+sex baseline")
for a, b in DIRS:
    m = LogisticRegression(max_iter=1000).fit(covmat(a), D[a]["y"])
    auc = roc_auc_score(D[b]["y"], m.predict_proba(covmat(b))[:, 1])
    auc_age = roc_auc_score(D[b]["y"], D[b]["age"])
    OUT[f"C1|{a[-2:]}->{b[-2:]}"] = dict(agesex_logreg=float(auc), age_alone_raw=float(auc_age))
    P(f"  {a[-2:]}->{b[-2:]} age+sex {auc:.3f}  raw age {auc_age:.3f}")
save()

# C2 dim-probe AUROC after removing age+sex from every probe rank, seed mean and seed 42
P("C2 age/sex-residualised probe ranks")
for a, b in DIRS:
    yb = D[b]["y"]
    for rule in ("STRICT-100", "DETECTED"):
        res = {}
        for tag, rz in (("raw", False), ("resid", True)):
            v = [roc_auc_score(yb, scores(a, b, rule, seed=s, resid=rz)[0]) for s in SEEDS]
            res[tag] = dict(seed42=float(v[0]), mean=float(np.mean(v)),
                            min=float(np.min(v)), max=float(np.max(v)))
        OUT[f"C2|{a[-2:]}->{b[-2:]}|{rule}"] = res
        P(f"  {a[-2:]}->{b[-2:]} {rule:<11} raw {res['raw']['seed42']:.3f} (mean {res['raw']['mean']:.3f})"
          f"  resid {res['resid']['seed42']:.3f} (mean {res['resid']['mean']:.3f})")
save()

# C3 does the dim score add to age+sex in the test cohort? (logistic, LR test)
P("C3 dim score beyond age+sex in the test cohort")
for a, b in DIRS:
    s, _ = scores(a, b)
    yb, C = D[b]["y"], covmat(b)
    z = (s - s.mean()) / s.std()
    def ll(X):
        m = LogisticRegression(C=1e6, max_iter=5000).fit(X, yb)
        p = np.clip(m.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
        return float(np.sum(yb * np.log(p) + (1 - yb) * np.log(1 - p))), m, p
    l0, _, p0 = ll(C)
    l1, m1, p1 = ll(np.column_stack([C, z]))
    lr = 2 * (l1 - l0)
    OUT[f"C3|{a[-2:]}->{b[-2:]}"] = dict(
        LR=float(lr), p=float(stats.chi2.sf(lr, 1)),
        OR_per_SD=float(np.exp(m1.coef_[0][-1])),
        auc_agesex_insample=float(roc_auc_score(yb, p0)),
        auc_agesex_plus_dim_insample=float(roc_auc_score(yb, p1)),
        spearman_score_age_CTL=[float(x) for x in stats.spearmanr(s[yb == 0], C[yb == 0, 0])],
        spearman_score_age_AD=[float(x) for x in stats.spearmanr(s[yb == 1], C[yb == 1, 0])])
    r = OUT[f"C3|{a[-2:]}->{b[-2:]}"]
    P(f"  {a[-2:]}->{b[-2:]} OR/SD {r['OR_per_SD']:.2f} p={r['p']:.2g}  rho(age) CTL {r['spearman_score_age_CTL'][0]:.2f}")
save()

# C4 age-matched test subsets: 1:1 nearest-age AD-CTL pairs within 2 years, 200 random orders
P("C4 age-matched test subsets")
rs = np.random.RandomState(0)
for a, b in DIRS:
    s, _ = scores(a, b)
    yb, age = D[b]["y"], covmat(b)[:, 0]
    ad, ct = np.where(yb == 1)[0], np.where(yb == 0)[0]
    aucs, ns, gaps = [], [], []
    for _ in range(200):
        used, pairs = set(), []
        for c in rs.permutation(ct):
            cand = [i for i in ad if i not in used and abs(age[i] - age[c]) <= 2]
            if cand:
                i = min(cand, key=lambda j: abs(age[j] - age[c]))
                used.add(i); pairs += [i, c]
        idx = np.array(pairs)
        aucs.append(roc_auc_score(yb[idx], s[idx])); ns.append(len(idx) // 2)
        gaps.append(age[idx][yb[idx] == 1].mean() - age[idx][yb[idx] == 0].mean())
    OUT[f"C4|{a[-2:]}->{b[-2:]}"] = dict(auc_mean=float(np.mean(aucs)), auc_2_5=float(np.percentile(aucs, 2.5)),
                                         auc_97_5=float(np.percentile(aucs, 97.5)), pairs_mean=float(np.mean(ns)),
                                         age_gap_mean=float(np.mean(gaps)))
    P(f"  {a[-2:]}->{b[-2:]} matched AUROC {np.mean(aucs):.3f} pairs~{np.mean(ns):.0f} age gap {np.mean(gaps):.2f}")
save()

# C5 chip x diagnosis balance (exact-ish: permutation chi2)
P("C5 chip balance")
for g in A.CONFIG["SERIES"]:
    v, y = np.asarray(D[g]["chip"]), D[g]["y"]
    lev = sorted(set(v))
    tab = np.array([[np.sum((v == L) & (y == c)) for L in lev] for c in (1, 0)])
    chi2 = stats.chi2_contingency(tab)[0]
    rs2 = np.random.RandomState(1)
    null = []
    for _ in range(5000):
        yp = rs2.permutation(y)
        t2 = np.array([[np.sum((v == L) & (yp == c)) for L in lev] for c in (1, 0)])
        null.append(stats.chi2_contingency(t2)[0])
    pperm = (np.sum(np.array(null) >= chi2) + 1) / 5001
    OUT[f"C5|{g}"] = dict(n_chips=len(lev), chi2=float(chi2), p_perm=float(pperm),
                          single_dx_chips=int((tab == 0).any(axis=0).sum()),
                          samples_on_single_dx_chips=int(tab[:, (tab == 0).any(axis=0)].sum()))
    P(f"  {g} chips {len(lev)} chi2 {chi2:.1f} perm p {pperm:.3g}")
save()

# C6 chip-blocked CV: whole BeadChips held out (5 group folds), floor/mask/selection inside folds
P("C6 leave-chips-out CV")
for g in A.CONFIG["SERIES"]:
    X, y, grp = D[g]["X"], D[g]["y"], np.asarray(D[g]["chip"])
    for rule in ("STRICT-100", "DETECTED"):
        oof = np.full(len(y), np.nan)
        for tr, te in GroupKFold(5).split(X, y, grp):
            T = A.floor_of(X[tr])
            cols = np.where(A.RULES[rule](X[tr], T))[0]
            Ra, Rb = A.rank_rows(X[np.ix_(tr, cols)]), A.rank_rows(X[np.ix_(te, cols)])
            oof[te] = A.fit_score(Ra, y[tr], Rb)
        bs = [roc_auc_score(y[i], oof[i]) for i in A.boot_indices(y, 1000, A.CONFIG["BOOT_SEED"])]
        OUT[f"C6|{g}|{rule}"] = dict(pooled_auc=float(roc_auc_score(y, oof)), ci=A.ci(bs))
        P(f"  {g} {rule:<11} {roc_auc_score(y, oof):.3f} {A.ci(bs)}")
save()
OUT["versions"] = A.versions()
save()
P("done")
