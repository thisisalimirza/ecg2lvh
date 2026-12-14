"""Step 2. External evaluation cohorts (inference only).
Ningbo:  PhysioNet 'ecg-arrhythmia' v1.0.0 records JS10647-JS45551 (= Challenge 2021 'ningbo' set, Ningbo First Hospital).
Chapman: same database, records JS00001-JS10646 (= Challenge 2021 'chapman_shaoxing'; supplementary, 15 LVH cases).
Georgia: PhysioNet/CinC Challenge 2021 v1.0.3 training/georgia (Emory, Atlanta), all records.
Label: SNOMED CT 164873001 (left ventricular hypertrophy) in the #Dx header line.
Signals: ADC values converted to mV with each lead's header gain and baseline; first 10 s at 500 Hz; per-lead mean removed
(identical to training); shorter records zero-padded (counted). Eligibility: 500 Hz, 12 leads in standard order, readable.
Records shorter than 1 s (500 samples) are excluded. Records with a flat (zero-variance) lead are kept and flagged.
Every exclusion is decided here from the record itself and written to the status column; no record list is supplied. Sokolow-Lyon and Cornell measured by common.amps().
usage: python 02_external_inference.py {ningbo|chapman|georgia}"""
import sys, os, glob, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import *
from multiprocessing import Pool
cohort = sys.argv[1]
if cohort in ('ningbo', 'chapman'):
    hs = sorted(glob.glob(os.path.join(NINGBO_DIR, '*', '*', 'JS*.hea')))
    num = lambda h: int(os.path.basename(h)[2:7])
    hs = [h for h in hs if (num(h) >= 10647) == (cohort == 'ningbo')]
else:
    hs = sorted(glob.glob(os.path.join(GEORGIA_DIR, 'g*', 'E*.hea')))
if os.environ.get('LIMIT_RECORDS'):   # smoke tests only: the first N records of the cohort
    hs = hs[:int(os.environ['LIMIT_RECORDS'])]
def work(h):
    r = dict(record=os.path.basename(h)[:-4], cohort=cohort)
    try: info = read_challenge(h)
    except Exception: r['status'] = 'unreadable header'; return r, None
    r.update(fs=info['fs'], nsamp=info['nsamp'], lvh=int(SNOMED_LVH in info['dx']), sex=info['sex'], age=info['age'],
             gain_all_1000=int(all(g == 1000 for g in info['gains'])))
    if info['fs'] != 500: r['status'] = 'sampling rate not 500 Hz'; return r, None
    if info['leads'] != LEADS: r['status'] = 'non-standard lead order'; return r, None
    try: s = load_challenge_signal(h, info)
    except Exception: r['status'] = 'unreadable signal'; return r, None
    if s.shape[1] != 12 or len(s) < 500: r['status'] = 'signal shape'; return r, None
    x, pad = preprocess_mv(s)
    r['padded'] = int(pad); r['flat_leads'] = int((s[:5000].std(0) == 0).sum()); r['status'] = 'ok'
    v = sl_cv(s[:5000]) if len(s) >= 1000 else None
    if v: r.update(v)
    return r, x
if __name__ == '__main__':
    import torch
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 4)))
    nets = {sd: load_model(run)[0] for sd, run in RAW_MV_RUNS.items()}
    rows = []; buf = []; idx = []; t0 = time.time()
    def flush():
        xb = torch.from_numpy(np.stack(buf))
        with torch.no_grad():
            for sd, net in nets.items():
                lg = net(xb).numpy().ravel()
                for i, v in zip(idx, lg): rows[i]['logit_' + sd] = float(v)
        buf.clear(); idx.clear()
    with Pool(int(os.environ.get('WORKERS', 4))) as pool:
        for b0 in range(0, len(hs), 512):   # bounded blocks keep memory flat (workers cannot run ahead of inference)
            for r, x in pool.map(work, hs[b0:b0 + 512], chunksize=16):
                rows.append(r)
                if x is not None: buf.append(x); idx.append(len(rows) - 1)
                if len(buf) == 64: flush()
            print(cohort, b0 + 512, len(hs), f'{time.time()-t0:.0f}s', flush=True)
    if buf: flush()
    D = pd.DataFrame(rows)
    for sd in RAW_MV_RUNS: D['prob_' + sd] = 1 / (1 + np.exp(-D['logit_' + sd]))
    D.to_csv(os.path.join(RES, f'pred_external_{cohort}.csv'), index=False)
    print('done', cohort, len(D), D.status.value_counts().to_dict(), int(D.lvh.sum()), flush=True)
