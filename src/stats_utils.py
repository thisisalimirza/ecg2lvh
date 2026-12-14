"""Statistical helpers: fast DeLong (Sun & Xu 2014), Holm, Wilson, exact McNemar, calibration, likelihood-ratio CIs."""
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score

def midrank(x):
    o = np.argsort(x, kind='mergesort'); z = x[o]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]: j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1; i = j
    out = np.empty(n); out[o] = t; return out

def delong_comps(y, scores):
    y = np.asarray(y).astype(int); pos = y == 1; m = pos.sum(); n = (~pos).sum()
    k = len(scores); aucs = np.zeros(k); V10 = np.zeros((k, m)); V01 = np.zeros((k, n))
    for r, s in enumerate(scores):
        s = np.asarray(s, float); x = s[pos]; z = s[~pos]
        tx = midrank(x); tz = midrank(z); txz = midrank(np.r_[x, z])
        aucs[r] = (txz[:m].sum() - m * (m + 1) / 2) / (m * n)
        V10[r] = (txz[:m] - tx) / n; V01[r] = 1 - (txz[m:] - tz) / m
    S = np.atleast_2d(np.cov(V10)) / m + np.atleast_2d(np.cov(V01)) / n
    return aucs, S

def auc_ci(y, s):
    a, S = delong_comps(y, [s]); se = float(np.sqrt(S[0, 0]))
    return dict(auc=float(a[0]), lo=float(a[0] - 1.96 * se), hi=float(a[0] + 1.96 * se), se=se, n=int(len(y)), n_pos=int(np.sum(y)))

def delong_test(y, s1, s2):
    a, S = delong_comps(y, [s1, s2]); d = a[0] - a[1]; se = np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    return dict(auc1=float(a[0]), auc2=float(a[1]), diff=float(d), lo=float(d - 1.96 * se), hi=float(d + 1.96 * se),
                se=float(se), p=float(2 * stats.norm.sf(abs(d / se))), n=int(len(y)), n_pos=int(np.sum(y)))

def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj

def wilson(k, n):
    if n == 0: return [float('nan'), float('nan')]
    z = 1.96; p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]

def mcnemar_exact(a, b):
    n = a + b
    return float(min(1.0, 2 * stats.binom.cdf(min(a, b), n, 0.5))) if n else 1.0

logit = lambda q: np.log(np.clip(q, 1e-7, 1 - 1e-7) / (1 - np.clip(q, 1e-7, 1 - 1e-7)))

def f1_threshold(yy, pp):
    best = (-1, None)
    for t in np.unique(pp):
        pr = pp >= t; tp = (pr & (yy == 1)).sum(); fp = (pr & (yy == 0)).sum(); fn = (~pr & (yy == 1)).sum()
        f1 = 2 * tp / (2 * tp + fp + fn)
        if f1 > best[0]: best = (f1, t)
    return float(best[1]), float(best[0])

def lr_ci(k1, n1, k2, n2):
    """ratio of proportions (k1/n1)/(k2/n2) with log-method 95% CI (Simel et al. 1991)"""
    if k1 == 0 or k2 == 0: return [float('nan')] * 3
    r = (k1 / n1) / (k2 / n2); se = np.sqrt(1 / k1 - 1 / n1 + 1 / k2 - 1 / n2)
    return [float(r), float(r * np.exp(-1.96 * se)), float(r * np.exp(1.96 * se))]

def op(pred, yy):
    pred = np.asarray(pred, bool); yy = np.asarray(yy).astype(int)
    tp = int((pred & (yy == 1)).sum()); fn = int((~pred & (yy == 1)).sum()); fp = int((pred & (yy == 0)).sum()); tn = int((~pred & (yy == 0)).sum())
    se = tp / (tp + fn); sp = tn / (tn + fp)
    o = dict(tp=tp, fn=fn, fp=fp, tn=tn, sens=se, sens_ci=wilson(tp, tp + fn), spec=sp, spec_ci=wilson(tn, tn + fp),
             ppv=tp / (tp + fp) if tp + fp else float('nan'), ppv_ci=wilson(tp, tp + fp), npv=tn / (tn + fn), npv_ci=wilson(tn, tn + fn),
             f1=2 * tp / (2 * tp + fp + fn), bal_acc=(se + sp) / 2)
    o['lr_pos'] = lr_ci(tp, tp + fn, fp, fp + tn); o['lr_neg'] = lr_ci(fn, tp + fn, tn, fp + tn)
    return o

def cal(yy, pp):
    import statsmodels.api as sm
    l = logit(pp); m = LogisticRegression(C=1e9, max_iter=1000).fit(l.reshape(-1, 1), yy)
    citl = sm.GLM(yy, np.ones((len(yy), 1)), family=sm.families.Binomial(), offset=l).fit().params[0]
    return dict(brier=float(brier_score_loss(yy, pp)), mean_pred=float(pp.mean()), prevalence=float(np.mean(yy)),
                slope=float(m.coef_[0][0]), citl=float(citl), brier_null=float(brier_score_loss(yy, np.full(len(yy), np.mean(yy)))))

def cal_boot(yy, pp, B=1000, seed=42, idx=None):
    """bootstrap CIs; idx: precomputed (patient-cluster) resamples, otherwise ECG-level resampling"""
    rng = np.random.default_rng(seed); n = len(yy); s = []; c = []; b = []
    import statsmodels.api as sm
    draws = idx if idx is not None else (rng.integers(0, n, n) for _ in range(B))
    if idx is not None: B = len(idx)
    for i in draws:
        n = len(i)
        if yy[i].min() == yy[i].max(): continue
        l = logit(pp[i]); s.append(LogisticRegression(C=1e9, max_iter=1000).fit(l.reshape(-1, 1), yy[i]).coef_[0][0])
        c.append(sm.GLM(yy[i], np.ones((n, 1)), family=sm.families.Binomial(), offset=l).fit().params[0]); b.append(brier_score_loss(yy[i], pp[i]))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return dict(slope_ci=q(s), citl_ci=q(c), brier_ci=q(b), B=B)

def deciles(yy, pp, k=10):
    import pandas as pd
    g = pd.qcut(pp, k, labels=False, duplicates='drop'); out = []
    for b in sorted(set(g)):
        mk = g == b; kk = int(yy[mk].sum()); nn = int(mk.sum())
        out.append(dict(mean_pred=float(pp[mk].mean()), obs=kk / nn, obs_ci=wilson(kk, nn), n=nn))
    return out

def ap_boot(yy, pp, B=2000, seed=42, idx=None):
    rng = np.random.default_rng(seed); n = len(yy); v = []
    draws = idx if idx is not None else (rng.integers(0, n, n) for _ in range(B))
    if idx is not None: B = len(idx)
    for i in draws:
        if yy[i].min() != yy[i].max(): v.append(average_precision_score(yy[i], pp[i]))
    return dict(ap=float(average_precision_score(yy, pp)), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)), B=B)

def heterogeneity(aucs, ses):
    a = np.asarray(aucs); v = np.asarray(ses) ** 2; w = 1 / v; m = (w * a).sum() / w.sum(); Q = float((w * (a - m) ** 2).sum()); df = len(a) - 1
    return dict(Q=Q, df=df, p=float(stats.chi2.sf(Q, df)))
