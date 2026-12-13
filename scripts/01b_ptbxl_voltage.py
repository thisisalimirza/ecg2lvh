"""Step 1b. In-house Sokolow-Lyon and Cornell voltage for every PTB-XL fold 9 and fold 10 ECG (raw WFDB p_signal, mV).
Writes results/voltage_folds910.csv and checks it against the measurement file used during model development."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import *
import wfdb
from multiprocessing import Pool
m = ptbxl_meta(); ids = m.index[m.strat_fold >= 9].tolist()
def f(e):
    v = sl_cv(wfdb.rdrecord(os.path.join(PTBXL_WF, m.loc[e, 'filename_hr'])).p_signal)
    return dict(ecg_id=e, ok=0) if v is None else dict(ecg_id=e, ok=1, **v)
if __name__ == '__main__':
    with Pool(3) as p: o = pd.DataFrame(p.map(f, ids, chunksize=50))
    o['strat_fold'] = m.loc[o.ecg_id, 'strat_fold'].values; o['sex'] = m.loc[o.ecg_id, 'sex'].values
    o.to_csv(os.path.join(RES, 'voltage_folds910.csv'), index=False)
    ref = os.environ.get('VOLTAGE_REFERENCE_CSV', '')   # optional earlier measurement file to compare with
    if not ref or not os.path.exists(ref):
        json.dump(dict(n=len(o), ok=int(o.ok.sum()), reference='none'), open(os.path.join(RES, 'voltage_folds910_check.json'), 'w'), indent=1)
    else:
        r = pd.read_csv(ref).set_index('ecg_id').loc[o.ecg_id]
        chk = dict(n=len(o), ok=int(o.ok.sum()), max_abs_diff_SL=float(np.nanmax(np.abs(o.SL.values - r.SL.values))),
                   max_abs_diff_CV=float(np.nanmax(np.abs(o.CV.values - r.CV.values))), ok_identical=bool((o.ok.values == r.ok.values).all()))
        json.dump(chk, open(os.path.join(RES, 'voltage_folds910_check.json'), 'w'), indent=1); print(chk)
