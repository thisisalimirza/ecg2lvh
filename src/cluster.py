"""Patient-cluster bootstrap for the PTB-XL test fold (patients resampled with replacement, all ECGs of a drawn patient kept).
One fixed set of B resamples (seed 20261213) is shared by every analysis, so all intervals and tests use the same draws.
Intervals: 2.5th and 97.5th percentiles. Tests: two-sided Wald test of the point estimate with the bootstrap standard error.
Subsets (strata, label definitions, subgroups) are evaluated inside each resample, so their sizes vary across resamples."""
import numpy as np
from scipy import stats
from scipy.stats import rankdata

def fauc(y, s):
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def _pc(a):
    a = np.asarray(a, float); a = a[~np.isnan(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

def _wald(est, series):
    s = np.asarray(series, float); s = s[~np.isnan(s)]; se = float(np.std(s, ddof=1))
    return se, (float(2 * stats.norm.sf(abs(est / se))) if se > 0 else float('nan'))

class ClusterBoot:
    def __init__(self, pid, B=2000, seed=20261213):
        up, inv = np.unique(pid, return_inverse=True)
        members = [np.where(inv == i)[0] for i in range(len(up))]
        rng = np.random.default_rng(seed)
        self.idx = [np.concatenate([members[i] for i in rng.integers(0, len(up), len(up))]) for _ in range(B)]
        self.B, self.seed, self.n_patients = B, seed, len(up)
        self.patients_multi = int(sum(len(m) > 1 for m in members)); self.n = len(pid)

    def series(self, fn):
        return np.array([fn(ix) for ix in self.idx], float)

    def auc_series(self, y, s, mask=None):
        out = np.empty(self.B)
        for b, ix in enumerate(self.idx):
            if mask is not None: ix = ix[mask[ix]]
            out[b] = fauc(y[ix], s[ix])
        return out

    def auc_ci(self, y, s, mask=None):
        m = np.ones(len(y), bool) if mask is None else mask
        a = float(fauc(y[m], s[m])); ser = self.auc_series(y, s, mask); lo, hi = _pc(ser)
        return dict(auc=a, lo=lo, hi=hi, se=float(np.nanstd(ser, ddof=1)), n=int(m.sum()), n_pos=int(y[m].sum()), method='patient-cluster bootstrap')

    def test(self, y, s1, s2, mask=None):
        m = np.ones(len(y), bool) if mask is None else mask
        a1, a2 = float(fauc(y[m], s1[m])), float(fauc(y[m], s2[m])); d = a1 - a2
        dd = self.auc_series(y, s1, mask) - self.auc_series(y, s2, mask); lo, hi = _pc(dd); se, p = _wald(d, dd)
        return dict(auc1=a1, auc2=a2, diff=d, lo=lo, hi=hi, se=se, p=p, n=int(m.sum()), n_pos=int(y[m].sum()), method='patient-cluster bootstrap')

    def diff_of(self, est, series):
        lo, hi = _pc(series); se, p = _wald(est, series)
        return dict(diff=float(est), lo=lo, hi=hi, se=se, p=p)

    @staticmethod
    def _rates(pred, y):
        tp = (pred & (y == 1)).sum(); fn = (~pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum(); tn = (~pred & (y == 0)).sum()
        sens = tp / (tp + fn) if tp + fn else np.nan; spec = tn / (tn + fp) if tn + fp else np.nan
        ppv = tp / (tp + fp) if tp + fp else np.nan; npv = tn / (tn + fn) if tn + fn else np.nan
        lrp = sens / (1 - spec) if spec < 1 else np.nan; lrn = (1 - sens) / spec if spec > 0 else np.nan
        return np.array([sens, spec, ppv, npv, lrp, lrn], float), (int(tp), int(fn), int(fp), int(tn))

    def op(self, pred, y, mask=None):
        pred = np.asarray(pred, bool); y = np.asarray(y).astype(int)
        m = np.ones(len(y), bool) if mask is None else mask
        r0, (tp, fn, fp, tn) = self._rates(pred[m], y[m])
        S = np.array([self._rates(pred[ix], y[ix])[0] for ix in (self.idx if mask is None else [i[m[i]] for i in self.idx])])
        o = dict(tp=tp, fn=fn, fp=fp, tn=tn, ci_method='patient-cluster bootstrap')
        for j, k in enumerate(['sens', 'spec', 'ppv', 'npv']): o[k] = float(r0[j]); o[k + '_ci'] = _pc(S[:, j])
        o['f1'] = 2 * tp / (2 * tp + fp + fn); o['bal_acc'] = (o['sens'] + o['spec']) / 2
        o['lr_pos'] = [float(r0[4])] + _pc(S[:, 4]); o['lr_neg'] = [float(r0[5])] + _pc(S[:, 5])
        o['_series'] = S
        return o

    def prop(self, num, den):
        """proportion num/den (boolean masks, num subset of den) with cluster CI"""
        k = int((num & den).sum()); n = int(den.sum())
        ser = self.series(lambda ix: (num[ix] & den[ix]).sum() / max(den[ix].sum(), 1))
        return dict(k=k, n=n, p=k / n if n else float('nan'), ci=_pc(ser), _series=ser)

    def paired_rate_diff(self, pa, pb, y, cls, mask=None):
        """difference in the rate of positive calls (pa minus pb) among ECGs of class cls (1: sensitivity, 0: false-positive rate)"""
        m = (y == cls) if mask is None else (y == cls) & mask
        est = pa[m].mean() - pb[m].mean()
        ser = self.series(lambda ix: pa[ix][m[ix]].mean() - pb[ix][m[ix]].mean())
        return self.diff_of(est, ser)
