"""Step 3b. External label sensitivity analysis -> results/external_label_sensitivity.json.
The primary external label is SNOMED CT 164873001 (left ventricular hypertrophy). Ningbo and Chapman reports also use
55827005 (left ventricular high voltage, LVHV), which the primary analysis counts as LVH-negative; Georgia uses 266249003
(ventricular hypertrophy) in a few records. This script quantifies how the CNN treats those records and repeats the
CNN-versus-Sokolow-Lyon comparison (a) excluding them and (b) counting LVHV as LVH."""
import sys, os, glob, re, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import *
from stats_utils import auc_ci, delong_test, wilson
R = json.load(open(os.path.join(RES, 'stats_v5.json'))); THR = R['threshold']['value']
LVHV, VH = '55827005', '266249003'
def dx_of(h):
    t = open(h).read().replace('\r', ''); m = re.search(r'#\s*Dx:\s*(.*)', t)
    return set(x.strip() for x in m.group(1).split(',')) if m else set()
heads = {'ningbo': glob.glob(os.path.join(NINGBO_DIR, '*', '*', 'JS*.hea')), 'chapman': glob.glob(os.path.join(NINGBO_DIR, '*', '*', 'JS*.hea')),
         'georgia': glob.glob(os.path.join(GEORGIA_DIR, 'g*', 'E*.hea'))}
out = {}
for coh in ['ningbo', 'georgia', 'chapman']:
    dx = {os.path.basename(h)[:-4]: dx_of(h) for h in heads[coh]}
    D = pd.read_csv(os.path.join(RES, f'pred_external_{coh}.csv'), low_memory=False)
    E = D[(D.status == 'ok') & D.sex.isin(['Male', 'Female']) & D.SL.notna()].copy()        # the paired set used in Table 3
    assert all(int(SNOMED_LVH in dx[r]) == l for r, l in zip(E.record, E.lvh.astype(int)))
    y = E.lvh.values.astype(int); p = E.prob_s42.values; sl = E.SL.values; neg = y == 0; flag = p >= THR
    lvhv = np.array([LVHV in dx[r] for r in E.record]); vh = np.array([VH in dx[r] for r in E.record])
    o = dict(n=int(len(E)), n_lvh=int(y.sum()), n_lvhv=int(lvhv.sum()), n_lvhv_with_lvh=int((lvhv & ~neg).sum()), n_vh=int(vh.sum()), n_vh_without_lvh=int((vh & neg).sum()))
    if (lvhv & neg).sum():
        a = lvhv & neg; b = neg & ~lvhv
        o['flag_lvhv'] = dict(k=int((flag & a).sum()), n=int(a.sum()), rate=float((flag & a).mean() / a.mean()), ci=wilson(int((flag & a).sum()), int(a.sum())))
        o['flag_other_nonlvh'] = dict(k=int((flag & b).sum()), n=int(b.sum()), rate=float((flag & b).sum() / b.sum()))
        o['fp_share_lvhv'] = float((flag & a).sum() / (flag & neg).sum()); o['n_fp'] = int((flag & neg).sum())
        o['sl35_rate_lvhv'] = float((sl[a] >= 3.5).mean())
        k = ~a
        o['excl_lvhv'] = dict(n=int(k.sum()), n_lvh=int(y[k].sum()), model=auc_ci(y[k], p[k]), SL=auc_ci(y[k], sl[k]), vs_SL=delong_test(y[k], p[k], sl[k]),
                              spec=float((~flag[k & neg]).mean()), sens=float(flag[k & ~neg].mean()))
        y2 = (~neg | lvhv).astype(int)
        o['lvhv_as_lvh'] = dict(n=int(len(y2)), n_pos=int(y2.sum()), model=auc_ci(y2, p), SL=auc_ci(y2, sl), vs_SL=delong_test(y2, p, sl))
    if (vh & neg).sum():
        k = ~(vh & neg); o['excl_vh'] = dict(n=int(k.sum()), model=auc_ci(y[k], p[k]), vs_SL=delong_test(y[k], p[k], sl[k]))
    out[coh] = o
json.dump(out, open(os.path.join(RES, 'external_label_sensitivity.json'), 'w'), indent=1, default=float)
print(json.dumps({c: {k: v for k, v in o.items() if not isinstance(v, dict)} for c, o in out.items()}, indent=1))
