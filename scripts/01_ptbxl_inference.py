"""Step 1. Inference with the three trained millivolt-input models on PTB-XL folds 9 (validation) and 10 (test).
(a) checks the millivolt cache against the raw WFDB records, (b) re-runs inference on CPU and compares with the
predictions saved at training time (MPS), (c) lead and segment occlusion for the primary model (seed 42).
No training. Output: results/ptbxl_repro.json, results/occlusion_primary.json, results/pred_ptbxl_box_<seed>.csv"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import *
from common import _b, _a
import torch, wfdb
from sklearn.metrics import roc_auc_score
torch.set_num_threads(8)
m = ptbxl_meta(); ids = m.index.tolist(); pos = {e: i for i, e in enumerate(ids)}
X = np.load(CACHE, mmap_mode='r')
assert X.shape == (len(ids), 12, 5000)
va = m.index[m.strat_fold == 9].tolist(); te = m.index[m.strat_fold == 10].tolist()
out = {}
# (a) cache integrity on 60 random fold-9/10 records
rng = np.random.default_rng(0); chk = rng.choice(va + te, 60, replace=False); md = 0.0
for e in chk:
    s = wfdb.rdrecord(os.path.join(PTBXL_WF, m.loc[e, 'filename_hr'])).p_signal
    x, _ = preprocess_mv(s); md = max(md, float(np.abs(x - X[pos[e]]).max()))
out['cache_check'] = dict(n_records=60, max_abs_diff_mV=md)
print('cache check max abs diff', md, flush=True)
def infer(net, idl, transform=None):
    P = []
    with torch.no_grad():
        for k in range(0, len(idl), 64):
            b = idl[k:k + 64]; x = np.stack([np.array(X[pos[e]]) for e in b])
            if transform is not None: x = np.stack([transform(e, xi.copy()) for e, xi in zip(b, x)])
            P.append(net(torch.from_numpy(x.astype(np.float32))).numpy().ravel())
    return np.concatenate(P)   # logits
out['repro'] = {}
nets = {}
for sd, run in RAW_MV_RUNS.items():
    net, ck = load_model(run); nets[sd] = net
    rows = []
    for split, idl in [('val', va), ('test', te)]:
        lg = infer(net, idl); p = 1 / (1 + np.exp(-lg))
        mac = pd.read_csv(os.path.join(RUNS, run, f'pred_{split}.csv')).set_index('ecg_id').loc[idl]
        out['repro'][f'{sd}_{split}'] = dict(n=len(idl), max_abs_prob_diff=float(np.abs(p - mac.prob.values).max()),
            auc_box=float(roc_auc_score(m.loc[idl, 'lvh'], p)), auc_saved=float(roc_auc_score(mac.label, mac.prob)),
            labels_identical=bool((mac.label.values.astype(int) == m.loc[idl, 'lvh'].values).all()), best_epoch=int(ck['epoch']))
        rows.append(pd.DataFrame(dict(ecg_id=idl, split=split, label=m.loc[idl, 'lvh'].values, prob_box=p)))
        print(sd, split, out['repro'][f'{sd}_{split}'], flush=True)
    pd.concat(rows).to_csv(os.path.join(RES, f'pred_ptbxl_box_{sd}.csv'), index=False)
json.dump(out, open(os.path.join(RES, 'ptbxl_repro.json'), 'w'), indent=1)
# (c) occlusion for the primary model on the test fold (descriptive)
net = nets['s42']; y = m.loc[te, 'lvh'].values
fid = {}
for e in te:   # QRS fiducials from the band-passed signal (lead II-refined), same rule as the voltage measurement
    s = np.array(X[pos[e]]).T; f = filtfilt(_b, _a, s, axis=0); en = np.abs(np.diff(f, axis=0)).sum(1)
    pk, _ = find_peaks(en, distance=int(0.25 * FS), height=0.35 * np.percentile(en, 99)); w = 25; ii = []
    for p_ in pk:
        lo, hi = max(0, p_ - w), min(len(f), p_ + w); ii.append(lo + int(np.argmax(np.abs(f[lo:hi, 1]))))
    fid[e] = np.array(sorted(set(ii)), int)
def ms(v): return int(round(v * FS / 1000))
SEG = {'P wave (-280 to -80 ms)': (-280, -80), 'QRS (-60 to +80 ms)': (-60, 80), 'ST-T (+80 to +440 ms)': (80, 440)}
def segmask(e, lo, hi):
    mk = np.zeros(5000, bool)
    for p_ in fid[e]: mk[max(0, p_ + ms(lo)):min(5000, p_ + ms(hi))] = True
    return mk
base = infer(net, te); auc0 = roc_auc_score(y, base)
O = dict(n=len(te), n_pos=int(y.sum()), baseline_auc=float(auc0), median_beats=float(np.median([len(v) for v in fid.values()])), conditions={})
def rec(name, kind, lg):
    a_ = roc_auc_score(y, lg)
    O['conditions'][name] = dict(kind=kind, auc=float(a_), delta_auc=float(a_ - auc0),
        mean_dlogit_pos=float((lg - base)[y == 1].mean()), mean_dlogit_neg=float((lg - base)[y == 0].mean()))
    print(name, round(a_, 4), flush=True)
def zl(idx):
    def f(e, x): x[idx] = 0; return x
    return f
for j, l in enumerate(LEADS): rec(f'Lead {l}', 'single lead', infer(net, te, zl([j])))
GR = {'Limb leads': LEADS[:6], 'Precordial leads': LEADS[6:], 'Lateral (I, aVL, V5, V6)': ['I', 'aVL', 'V5', 'V6'],
      'Sokolow-Lyon leads (V1, V5, V6)': ['V1', 'V5', 'V6'], 'Cornell leads (aVL, V3)': ['aVL', 'V3']}
for g, ls in GR.items(): rec(g, 'lead group', infer(net, te, zl([L[l] for l in ls])))
for nm, (lo, hi) in SEG.items():
    def f(e, x, lo=lo, hi=hi): x[:, segmask(e, lo, hi)] = 0; return x
    rec(nm, 'segment', infer(net, te, f))
def keepq(e, x): x[:, ~segmask(e, -60, 80)] = 0; return x
rec('QRS windows only (all else occluded)', 'segment', infer(net, te, keepq))
def half(e, x): return x * 0.5
rec('All leads scaled x0.5', 'amplitude', infer(net, te, half))
def dbl(e, x): return x * 2.0
rec('All leads scaled x2', 'amplitude', infer(net, te, dbl))
json.dump(O, open(os.path.join(RES, 'occlusion_primary.json'), 'w'), indent=1)
print('done')
