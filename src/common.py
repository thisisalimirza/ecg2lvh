"""Shared definitions for the LVH-ECG study (paths, data loading, preprocessing, model loading, voltage measurement).
All paths can be overridden with environment variables so the public repository runs on any machine."""
import os, ast, re, json
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('DATA_DIR', os.path.join(ROOT, 'data'))
PTBXL = os.environ.get('PTBXL_DIR', os.path.join(DATA, 'ptbxl'))
PTBXL_WF = os.environ.get('PTBXL_WF', os.path.join(DATA, 'ptbxl'))                 # directory that contains records500/
PTBXL_PLUS = os.environ.get('PTBXL_PLUS_DIR', os.path.join(DATA, 'ptbxlplus', 'features'))  # PTB-XL+ 12SL features/statements
CACHE = os.environ.get('MV_CACHE', os.path.join(ROOT, 'cache', 'ptbxl500_mv.f32'))
RUNS = os.environ.get('RUNS_DIR', os.path.join(ROOT, 'weights'))
NINGBO_DIR = os.environ.get('NINGBO_DIR', os.path.join(DATA, 'ecg-arrhythmia', 'WFDBRecords'))   # PhysioNet ecg-arrhythmia 1.0.0
GEORGIA_DIR = os.environ.get('GEORGIA_DIR', os.path.join(DATA, 'georgia'))            # Challenge 2021 v1.0.3 training/georgia
RES = os.path.join(ROOT, 'results'); FIG = os.path.join(ROOT, 'figures'); TAB = os.path.join(ROOT, 'tables')
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
L = {n: i for i, n in enumerate(LEADS)}
FS = 500
RAW_MV_RUNS = {'s42': 'folds_raw_mv_s42', 's1': 'folds_raw_mv_s1', 's2': 'folds_raw_mv_s2'}
PRIMARY = 'folds_raw_mv_s42'
SNOMED_LVH = '164873001'

def ptbxl_meta():
    d = pd.read_csv(os.path.join(PTBXL, 'ptbxl_database.csv'), index_col='ecg_id')
    d['scp_codes'] = d.scp_codes.apply(ast.literal_eval)
    d['lvh'] = d.scp_codes.apply(lambda x: int('LVH' in x))
    return d

def load_model(run):
    import torch, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from model import create_model
    ck = torch.load(os.path.join(RUNS, run, 'best_model.pt'), map_location='cpu', weights_only=False)
    assert ck['norm'] == 'raw_mv', ck['norm']
    net = create_model(model_size='medium', num_classes=1, dropout=0.3)
    sd = {k[5:] if k.startswith('base.') else k: v for k, v in ck['model_state_dict'].items()}  # train.py wraps the ResNet as Net.base
    net.load_state_dict(sd); net.eval()
    return net, ck

def preprocess_mv(sig_mv, n=5000):
    """Model input: calibrated millivolts, first 10 s at 500 Hz, per-lead mean removed (exactly as in training).
    Shorter recordings are zero-padded after mean removal. Returns (12, n) float32 and a padded flag."""
    s = np.asarray(sig_mv, dtype=np.float64)[:n]
    s = s - s.mean(0, keepdims=True); pad = len(s) < n
    if pad: s = np.vstack([s, np.zeros((n - len(s), s.shape[1]))])
    return s.T.astype(np.float32), pad

# ---- in-house voltage measurement (Sokolow-Lyon, Cornell) used identically on PTB-XL and external ECGs
_b, _a = butter(2, [0.5 / (FS / 2), 40 / (FS / 2)], 'band')
def amps(sig):
    """Median R and S amplitudes (mV) per lead. Band-pass 0.5-40 Hz; beats from the summed absolute derivative;
    baseline = median of 100-60 ms before the R peak; QRS window -60..+80 ms. Returns (R, S, n_beats) or None."""
    x = filtfilt(_b, _a, sig, axis=0)
    env = np.sum(np.abs(np.diff(x, axis=0)), axis=1)
    pk, _ = find_peaks(env, distance=int(0.3 * FS), height=np.percentile(env, 99) * 0.35)
    pk = [p for p in pk if 60 < p < len(x) - 60]
    rows = []
    for p in pk:
        w = x[max(0, p - 50):p + 50]; p = max(0, p - 50) + int(np.argmax(np.abs(w[:, L['II']] - np.median(w[:, L['II']]))))
        if p < 60 or p > len(x) - 45: continue
        base = np.median(x[p - 50:p - 30], axis=0); q = x[p - 30:p + 40] - base
        rows.append((q.max(0), -q.min(0)))
    if len(rows) < 3: return None
    return np.median([r[0] for r in rows], 0), np.median([r[1] for r in rows], 0), len(rows)

def sl_cv(sig):
    a = amps(sig)
    if a is None: return None
    R, S, nb = a
    return dict(SL=float(S[L['V1']] + max(R[L['V5']], R[L['V6']])), CV=float(R[L['aVL']] + S[L['V3']]), nbeats=int(nb))

# ---- PhysioNet/CinC 2021-format records (.hea + .mat)
def read_challenge(hea):
    t = open(hea).read(); lines = t.split('\n'); hd = lines[0].split()
    fs, n = int(hd[2]), int(hd[3]); sig = lines[1:13]
    leads = [l.split()[-1] for l in sig]
    gains = [float(re.match(r'([0-9.]+)', l.split()[2]).group(1)) for l in sig]
    base = [int(re.search(r'\((-?\d+)\)', l.split()[2]).group(1)) if '(' in l.split()[2] else 0 for l in sig]
    g = lambda k: (re.search(r'#\s*' + k + r':\s*(.*)', t).group(1).strip() if re.search(r'#\s*' + k + r':', t) else '')
    return dict(fs=fs, nsamp=n, leads=leads, gains=gains, base=base, dx=g('Dx').split(','), sex=g('Sex'), age=g('Age'))

def load_challenge_signal(hea, info):
    import scipy.io as sio
    v = sio.loadmat(hea[:-4] + '.mat')['val'].astype(np.float64)
    return ((v - np.array(info['base'])[:, None]) / np.array(info['gains'])[:, None]).T   # (n, 12) millivolts
