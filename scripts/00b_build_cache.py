"""Builds the millivolt cache used by training and inference (12 x 5000 float32 per ECG, per-lead mean removed;
about 5.2 GB). train.py builds the same cache automatically on its first run; this script lets inference-only users
build it without training."""
import sys, os, numpy as np, wfdb
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import *
m = ptbxl_meta(); ids = m.index.tolist()
X = np.lib.format.open_memmap(CACHE, mode='w+', dtype=np.float32, shape=(len(ids), 12, 5000)); SD = np.zeros((len(ids), 12), np.float32)
for i, e in enumerate(ids):
    s = wfdb.rdrecord(os.path.join(PTBXL_WF, m.loc[e, 'filename_hr'])).p_signal; s = s - s.mean(0, keepdims=True); X[i] = s.T; SD[i] = s.std(0)
    if i % 2000 == 0: print(i, len(ids), flush=True)
X.flush(); np.save(CACHE + '.sd.npy', SD); open(CACHE + '.done', 'w').write('ok')
