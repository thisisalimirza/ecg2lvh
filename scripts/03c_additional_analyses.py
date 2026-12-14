"""Step 3c. Additional analyses -> results/additional_analyses.json (inference outputs only; no training).
(1) selection of the input configuration by validation-fold AUC; (2) label-likelihood sensitivity; (3) patient-cluster bootstrap
and one-ECG-per-patient analyses; (4) Ningbo high-voltage-code records also coded LVH; (5) external predictive values,
false-positive burden and decision curves; (6) agreement of in-house and GE 12SL voltage measurements."""
import sys, os, json, re, glob
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, '03_stats.py')).read()
exec(src[:src.index("R['criteria'] = {")])          # data, predictions, comparators (identical code to step 3)
from scipy.stats import rankdata, pearsonr, spearmanr
S5 = json.load(open(os.path.join(RES, 'stats_v5.json'))); THR = S5['threshold']['value']
O = {}
def fauc(yy, ss):
    r = rankdata(ss); n1 = yy.sum(); n0 = len(yy) - n1
    return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
# ---------------- (1) selection by validation AUC ----------------
arms = ['raw_mv', 'zlead_amp', 'global', 'zlead']
sel = {}
for sd in (42, 1, 2):
    av = {a: R['runs'][f'folds_{a}_s{sd}']['val_auc'] for a in arms if f'folds_{a}_s{sd}' in R['runs']}
    best = max(av, key=av.get); second = sorted(av, key=av.get)[-2]
    dv = delong_test(yv, P[f'folds_{best}_s{sd}'][1].prob.values, P[f'folds_{second}_s{sd}'][1].prob.values)
    sel[f's{sd}'] = dict(val_auc=av, selected=best, runner_up=second, vs_runner_up=dv, test_auc={a: R['runs'][f'folds_{a}_s{sd}']['auc'] for a in av})
O['selection'] = sel
# ---------------- (2) label-likelihood sensitivity ----------------
lik = db.loc[ids, 'lvh_lik'].values
O['lik_counts'] = {str(int(k)): int(v) for k, v in pd.Series(lik[y == 1]).value_counts().items()}
def lab_set(yy, mask):
    o = dict(n=int(mask.sum()), n_pos=int(yy[mask].sum()), model=CB.auc_ci(yy, p, mask), criteria=compare(p, yy, crit, mask))
    o['prev'] = float(yy[mask].mean()); o['n_excluded'] = int((~mask).sum())
    o['max_p_holm'] = float(max(v['p_holm'] for v in o['criteria'].values()))
    o['min_diff'] = float(min(v['diff'] for v in o['criteria'].values()))
    return o
O['lik'] = {}
for nm, cut in [('100', 100), ('ge80', 80), ('any', 0)]:
    strong = (y == 1) & (lik >= cut); weak = (y == 1) & ~strong
    O['lik'][nm] = dict(exclude=lab_set(strong.astype(int), ~weak), as_negative=lab_set(strong.astype(int), np.ones(len(y), bool)))
# ---------------- (3) patient-cluster bootstrap ----------------
pid = db.loc[ids, 'patient_id'].values; up, inv = np.unique(pid, return_inverse=True)
members = [np.where(inv == i)[0] for i in range(len(up))]
B = 2000; rng = np.random.default_rng(20261213)
seeds = {sd: pr[sd] for sd in (42, 1, 2)}; ks = list(crit)
okm = {k: ~np.isnan(crit[k][0]) for k in ks}
boot = {f'm{sd}': [] for sd in seeds}; boot.update({k: [] for k in ks}); bop = []
for b in range(B):
    ix = np.concatenate([members[i] for i in rng.integers(0, len(up), len(up))]); yb = y[ix]
    for sd in seeds: boot[f'm{sd}'].append([fauc(yb[okm[k][ix]], seeds[sd][ix][okm[k][ix]]) for k in ks] + [fauc(yb, seeds[sd][ix])])
    for k in ks: boot[k].append(fauc(yb[okm[k][ix]], crit[k][0][ix][okm[k][ix]]))
    mb = p[ix] >= THR; tp = (mb & (yb == 1)).sum(); fp = (mb & (yb == 0)).sum(); fn = (~mb & (yb == 1)).sum(); tn = (~mb & (yb == 0)).sum()
    bop.append([tp / (tp + fn), tn / (tn + fp), tp / (tp + fp), tn / (tn + fn)])
pc = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
cl = dict(B=B, seed=20261213, n_patients=int(len(up)), n_ecgs=int(len(y)), max_ecgs_per_patient=int(max(len(m_) for m_ in members)),
          patients_multi=int(sum(len(m_) > 1 for m_ in members)), lvh_patients=int(len(np.unique(pid[y == 1]))))
_c = pc(np.array(boot['m42'])[:, -1]); cl['model'] = dict(auc=float(fauc(y, p)), lo=_c[0], hi=_c[1], se=float(np.std(np.array(boot['m42'])[:, -1], ddof=1)))
cl['models'] = {f's{sd}': dict(zip(['auc', 'lo', 'hi'], [float(fauc(y, seeds[sd]))] + pc(np.array(boot[f'm{sd}'])[:, -1]))) for sd in seeds}
cl['model_delong_ci'] = [S5['runs'][PRIMARY]['delong']['lo'], S5['runs'][PRIMARY]['delong']['hi']]   # ECG-level reference
cl['criteria'] = {}
for sd in seeds:
    M = np.array(boot[f'm{sd}']); res = {}
    for j, k in enumerate(ks):
        ok = okm[k]; d0 = fauc(y[ok], seeds[sd][ok]) - fauc(y[ok], crit[k][0][ok]); dd = M[:, j] - np.array(boot[k])
        se = float(np.std(dd, ddof=1)); z = d0 / se
        cc = pc(dd); ca = pc(np.array(boot[k])); res[k] = dict(diff=float(d0), lo=cc[0], hi=cc[1], se=se, p=float(2 * stats.norm.sf(abs(z))), crit_auc=dict(auc=float(fauc(y[ok], crit[k][0][ok])), lo=ca[0], hi=ca[1]))
    for k, a in zip(ks, holm([res[k]['p'] for k in ks])): res[k]['p_holm'] = float(a)
    cl['criteria'][f's{sd}'] = res
cl['max_p_holm'] = float(max(v['p_holm'] for sd in cl['criteria'] for v in cl['criteria'][sd].values()))
BO = np.array(bop); o0 = S5['op_model']
cl['op'] = {}
for j, k in enumerate(['sens', 'spec', 'ppv', 'npv']): cl['op'][k] = float(o0[k]); cl['op'][k + '_ci'] = pc(BO[:, j])
cl['width_ratio_auc'] = float((cl['model']['hi'] - cl['model']['lo']) / (cl['model_delong_ci'][1] - cl['model_delong_ci'][0]))
cl['width_ratio_sl'] = float((cl['criteria']['s42']['Sokolow-Lyon, in-house']['hi'] - cl['criteria']['s42']['Sokolow-Lyon, in-house']['lo']) / (S5['criteria_delong']['s42']['Sokolow-Lyon, in-house']['hi'] - S5['criteria_delong']['s42']['Sokolow-Lyon, in-house']['lo']))
O['cluster'] = cl
# one ECG per patient
dates = pd.to_datetime(db.loc[ids, 'recording_date']).values
first = np.zeros(len(y), bool); rnd = np.zeros(len(y), bool); r2 = np.random.default_rng(20261213)
for m_ in members:
    first[m_[np.argmin(dates[m_])]] = True; rnd[r2.choice(m_)] = True
def one(mask):
    o = dict(n=int(mask.sum()), n_pos=int(y[mask].sum()), model=auc_ci(y[mask], p[mask]), criteria=compare(p, y, crit, mask, method='delong'), op=op(p[mask] >= THR, y[mask]))   # one ECG per patient: independent observations, DeLong and Wilson
    o['max_p_holm'] = float(max(v['p_holm'] for v in o['criteria'].values())); return o
O['one_per_patient'] = dict(random=one(rnd), first=one(first))
# ---------------- (4) Ningbo: records coded both high voltage and LVH ----------------
def dx_of(h):
    t = open(h).read().replace('\r', ''); m = re.search(r'#\s*Dx:\s*(.*)', t)
    return set(x.strip() for x in m.group(1).split(',')) if m else set()
D = pd.read_csv(os.path.join(RES, 'pred_external_ningbo.csv'), low_memory=False)
E = D[(D.status == 'ok') & D.sex.isin(['Male', 'Female']) & D.SL.notna()]
hd = {os.path.basename(h)[:-4]: h for h in glob.glob(os.path.join(NINGBO_DIR, '*', '*', 'JS*.hea'))}
both = [r for r in E.record if {'55827005', SNOMED_LVH} <= dx_of(hd[r])]
O['ningbo_lvhv_and_lvh'] = dict(n=len(both))   # counts only; record identifiers are not written
_e = json.load(open(os.path.join(RES, 'external_label_sensitivity.json')))['ningbo']
O['ningbo_lvhv_and_lvh'].update(n_lvhv_total=_e['n_lvhv'], n_lvhv_only=_e['flag_lvhv']['n'])
assert _e['n_lvhv'] - len(both) == _e['flag_lvhv']['n'] == _e['n'] - _e['excl_lvhv']['n']
# ---------------- (5) external utility; decision curves ----------------
# Decision curves use probabilities only after recalibration fitted on separate data: PTB-XL, Platt on fold 9 evaluated on fold 10;
# external cohorts (exploratory), logistic recalibration fitted on a random half and evaluated on the other half (fixed seed).
from sklearn.linear_model import LogisticRegression as _LR
pa, pb = S5['platt']['a'], S5['platt']['b']
lg = lambda q: np.log(np.clip(q, 1e-7, 1 - 1e-7) / (1 - np.clip(q, 1e-7, 1 - 1e-7)))
platt_ = lambda q: 1 / (1 + np.exp(-(pa + pb * lg(q))))
pts = np.round(np.arange(0.01, 0.301, 0.01), 2)
def nb(yy, pos, t): n = len(yy); tp = (pos & (yy == 1)).sum(); fp = (pos & (yy == 0)).sum(); return float(tp / n - fp / n * t / (1 - t))
def curves(yy, prob, slpos):
    prev = yy.mean(); o = dict(pt=pts.tolist(), n=int(len(yy)), n_pos=int(yy.sum()), treat_all=[float(prev - (1 - prev) * t / (1 - t)) for t in pts],
                               model=[nb(yy, prob >= t, t) for t in pts], sl35=[nb(yy, slpos, t) for t in pts])
    o['model_best_pts'] = [float(t) for i, t in enumerate(pts) if o['model'][i] > max(o['sl35'][i], o['treat_all'][i], 0)]
    o['summary'] = {str(t): dict(model=o['model'][i], sl35=o['sl35'][i], treat_all=o['treat_all'][i]) for t, i in [(0.05, 4), (0.1, 9), (0.2, 19)]}
    return o
def util(yy, prob, slpos):
    n = len(yy); nn = int((yy == 0).sum()); m_ = prob >= THR
    return dict(n=n, n_nonlvh=nn, model=op(m_, yy), sl=op(slpos, yy),
                fp_per_1000_total=float(1000 * (m_ & (yy == 0)).sum() / n), fp_per_1000_nonlvh=float(1000 * (m_ & (yy == 0)).sum() / nn),
                sl_fp_per_1000_total=float(1000 * (slpos & (yy == 0)).sum() / n), sl_fp_per_1000_nonlvh=float(1000 * (slpos & (yy == 0)).sum() / nn),
                flags_per_1000_total=float(1000 * m_.sum() / n), tp_per_1000_total=float(1000 * (m_ & (yy == 1)).sum() / n), sl_tp_per_1000_total=float(1000 * (slpos & (yy == 1)).sum() / n))
O['utility'] = {}; O['dca'] = {}
slin = crit['Sokolow-Lyon, in-house'][0]
O['utility']['ptbxl'] = util(y, p, slin >= 3.5)
O['utility']['ptbxl'].update(model=strip(CB.op(p >= THR, y)), sl=strip(CB.op(slin >= 3.5, y)))   # test fold: patient-cluster CIs
O['dca']['ptbxl'] = curves(y, platt_(p), slin >= 3.5)
for c in ['ningbo', 'georgia']:
    D = pd.read_csv(os.path.join(RES, f'pred_external_{c}.csv'), low_memory=False)
    E = D[(D.status == 'ok') & D.sex.isin(['Male', 'Female']) & D.SL.notna()]
    ye = E.lvh.values.astype(int); pe = E.prob_s42.values; sp = E.SL.values >= 3.5
    O['utility'][c] = util(ye, pe, sp)
    rs = np.random.default_rng(20261213); half = np.zeros(len(ye), bool)
    for cls in (0, 1):
        idx = np.where(ye == cls)[0]; half[rs.choice(idx, len(idx) // 2, replace=False)] = True
    fit = _LR(C=1e9, max_iter=1000).fit(lg(pe[half]).reshape(-1, 1), ye[half])
    ev = ~half; pr_ev = fit.predict_proba(lg(pe[ev]).reshape(-1, 1))[:, 1]
    O['dca'][c + '_split'] = curves(ye[ev], pr_ev, sp[ev]); O['dca'][c + '_split']['recal'] = dict(a=float(fit.intercept_[0]), b=float(fit.coef_[0][0]), n_fit=int(half.sum()))
# ---------------- (6) agreement of in-house and 12SL measurements (test fold) ----------------
fem = db.loc[ids, 'sex'].values == 1
def agree(a, b, ca, cb):
    ok = ~np.isnan(a) & ~np.isnan(b); a, b, ca, cb = a[ok], b[ok], ca[ok], cb[ok]; d = a - b
    n = len(a); X = np.c_[a, b]; gm = X.mean(); ms_r = 2 * ((X.mean(1) - gm) ** 2).sum() / (n - 1); ms_c = n * ((X.mean(0) - gm) ** 2).sum() / 1
    ms_e = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum() / (n - 1)
    icc = (ms_r - ms_e) / (ms_r + ms_e + 2 * (ms_c - ms_e) / n)
    po = (ca == cb).mean(); pe_ = ca.mean() * cb.mean() + (1 - ca.mean()) * (1 - cb.mean()); kap = (po - pe_) / (1 - pe_)
    return dict(n=int(n), bias=float(d.mean()), sd=float(d.std(ddof=1)), loa=[float(d.mean() - 1.96 * d.std(ddof=1)), float(d.mean() + 1.96 * d.std(ddof=1))],
                pearson=float(pearsonr(a, b)[0]), spearman=float(spearmanr(a, b)[0]), icc_a1=float(icc), kappa=float(kap), agree_pct=float(po),
                ccc=float(2 * np.cov(a, b, ddof=0)[0, 1] / (a.var() + b.var() + (a.mean() - b.mean()) ** 2)), pos_inhouse=int(ca.sum()), pos_12sl=int(cb.sum()), both_pos=int((ca & cb).sum()))
SLin_, SL12_ = crit['Sokolow-Lyon, in-house'][0], crit['Sokolow-Lyon, 12SL'][0]
CVin_ = crit['Cornell voltage, in-house'][0] - np.where(fem, 0.8, 0); CV12_ = crit['Cornell voltage, 12SL'][0] - np.where(fem, 0.8, 0)
O['agreement'] = dict(SL=agree(SLin_, SL12_, SLin_ >= 3.5, SL12_ >= 3.5),
                      CV=agree(CVin_, CV12_, np.where(fem, CVin_ > 2.0, CVin_ > 2.8), np.where(fem, CV12_ > 2.0, CV12_ > 2.8)))
O['seed_thresholds'] = {k: v['threshold'] for k, v in S5['op_seeds'].items()}
json.dump(O, open(os.path.join(RES, 'additional_analyses.json'), 'w'), indent=1, default=float)
print('additional analyses written')
