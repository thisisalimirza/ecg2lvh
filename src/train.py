"""LVH ECG-ResNet retraining for v4.1 (official PTB-XL folds, seeds, and the 4-arm input-normalization ablation).

Reproduces the original Feb-2026 training recipe exactly (medium ECGResNet from model.py, dropout 0.3, Adam lr 1e-3
wd 1e-4, cosine T_max=30 eta_min=1e-5, BCEWithLogits pos_weight = n_neg/n_pos of the training set, grad-clip 1.0,
batch 32, 30 epochs, same augmentation, best-validation-AUC checkpoint). Only the input normalization changes:

  --norm zlead      per-lead z-score (original; removes each lead's absolute amplitude)
  --norm raw_mv     raw millivolts, per-lead mean removed only (keeps absolute voltage and between-lead ratios)
  --norm global     one scale per recording (all 12 leads divided by the same SD; keeps between-lead ratios,
                    removes overall amplitude)
  --norm zlead_amp  per-lead z-score plus the 12 per-lead log-SDs fed to the classifier head (absolute amplitude
                    supplied as explicit features)

Augmentation is applied in millivolt space before normalization, with noise proportional to each lead's SD, so that
for --norm zlead it is mathematically identical to the original pipeline and comparable across arms.

--split folds      = PTB-XL recommended strat_fold 1-8 train / 9 val / 10 test (comparable with published benchmarks)
--split patient42  = the paper's original patient-level split (dataset.split_by_patient, random_state=42)

Usage: python train_v41.py --src <dir with dataset.py, model.py> --wf <dir containing records500/> \
         --split folds --norm zlead --seed 42 --out runs/folds_zlead_s42 --cache runs/ptbxl500_mv.f32
"""
import argparse, os, sys, json, time, random
import numpy as np, pandas as pd, torch, torch.nn as nn, wfdb
from sklearn.metrics import roc_auc_score, average_precision_score

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True); ap.add_argument('--wf', required=True)
ap.add_argument('--split', default='folds', choices=['folds', 'patient42'])
ap.add_argument('--norm', default='zlead', choices=['zlead', 'raw_mv', 'global', 'zlead_amp'])
ap.add_argument('--seed', type=int, default=42); ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--cache', default=None)
ap.add_argument('--predict_only', action='store_true', help='load best_model.pt from --out and write pred_val.csv / pred_test.csv only')
ap.add_argument('--device', default='auto'); ap.add_argument('--limit', type=int, default=0, help='smoke test only')
a = ap.parse_args()
sys.path.insert(0, a.src)
from dataset import load_and_prepare_metadata, split_by_patient
from model import create_model

if a.device == 'auto':
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
else:
    dev = torch.device(a.device)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

D = os.path.join(a.src, 'ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3')
m = load_and_prepare_metadata(D)
if a.split == 'patient42':
    tr, va, te = split_by_patient(m, random_state=42)
else:
    tr, va, te = [m.index[m.strat_fold.isin(f)].tolist() for f in ([1, 2, 3, 4, 5, 6, 7, 8], [9], [10])]
if a.limit:
    tr, va, te = tr[:a.limit], va[:a.limit // 2], te[:a.limit // 2]
lab = m.scp_codes.apply(lambda x: 1.0 if 'LVH' in x else 0.0)

# ---- millivolt cache (mean-centred per lead) + per-lead SD, built once and shared by all arms
cache = a.cache or os.path.join(os.path.dirname(a.out), 'ptbxl500_mv.f32')
ids = m.index.tolist(); pos = {e: i for i, e in enumerate(ids)}
if not os.path.exists(cache + '.done'):
    os.makedirs(os.path.dirname(cache) or '.', exist_ok=True)
    X = np.lib.format.open_memmap(cache, mode='w+', dtype=np.float32, shape=(len(ids), 12, 5000))
    SD = np.zeros((len(ids), 12), np.float32)
    t0 = time.time()
    need = set(tr + va + te) if a.limit else None
    for i, e in enumerate(ids):
        if need is not None and e not in need: continue
        s = wfdb.rdrecord(os.path.join(a.wf, m.loc[e, 'filename_hr'])).p_signal
        s = s - s.mean(0, keepdims=True); X[i] = s.T; SD[i] = s.std(0)
        if i % 2000 == 0: print(f'cache {i}/{len(ids)} {time.time()-t0:.0f}s', flush=True)
    X.flush(); np.save(cache + '.sd.npy', SD); open(cache + '.done', 'w').write('ok')
X = np.load(cache, mmap_mode='r'); SD = np.load(cache + '.sd.npy')
SDz = np.where(SD == 0, 1, SD)
amp_mu = np.log(SD[[pos[e] for e in tr]] + 1e-3).mean(0); amp_sd = np.log(SD[[pos[e] for e in tr]] + 1e-3).std(0) + 1e-6

def normalizer(k):
    if a.norm in ('zlead', 'zlead_amp'): return SDz[k][:, None]
    if a.norm == 'global':
        g = float(np.sqrt((SD[k] ** 2).mean())); return g if g > 0 else 1.0
    return 1.0  # raw_mv

def aug(s, sd):  # mV space; identical to dataset._augment_signal after per-lead z-scoring when norm=zlead
    if np.random.random() < 0.5: s = s * np.random.uniform(0.8, 1.2)
    if np.random.random() < 0.5: s = s + np.random.normal(0, 1, s.shape) * np.random.uniform(0.01, 0.05) * sd[:, None]
    if np.random.random() < 0.3: s = np.roll(s, np.random.randint(-s.shape[1] // 10, s.shape[1] // 10), axis=1)
    return s

def batches(idl, bs, train):
    idl = np.array(idl)
    if train: idl = idl[np.random.permutation(len(idl))]; n = len(idl) // bs * bs
    else: n = len(idl)
    for k0 in range(0, n, bs):
        b = idl[k0:k0 + bs]; xs = []; am = []
        for e in b:
            k = pos[e]; s = np.array(X[k], dtype=np.float32)
            if train: s = aug(s, SDz[k])
            xs.append(s / normalizer(k)); am.append((np.log(SD[k] + 1e-3) - amp_mu) / amp_sd)
        yield (torch.from_numpy(np.stack(xs).astype(np.float32)), torch.from_numpy(np.stack(am).astype(np.float32)),
               torch.tensor(lab.loc[b].values, dtype=torch.float32)[:, None], b)

class Net(nn.Module):
    def __init__(self, use_amp):
        super().__init__(); self.base = create_model(model_size='medium', num_classes=1, dropout=0.3); self.use_amp = use_amp
        if use_amp:
            self.base.fc = nn.Identity(); self.fc = nn.Linear(512 + 12, 1)
            nn.init.normal_(self.fc.weight, 0, 0.01); nn.init.zeros_(self.fc.bias)
    def forward(self, x, amp):
        h = self.base(x)
        return self.fc(torch.cat([h, amp], 1)) if self.use_amp else h

ytr = lab.loc[tr].values; pw = torch.tensor([(1 - ytr).sum() / ytr.sum()], dtype=torch.float32)
model = Net(a.norm == 'zlead_amp').to(dev)
crit = torch.nn.BCEWithLogitsLoss(pos_weight=pw.to(dev))
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-5)

def predict(idl):
    model.eval(); P = []; E = []
    with torch.no_grad():
        for x, am, y, b in batches(idl, 64, False):
            P += torch.sigmoid(model(x.to(dev), am.to(dev))).cpu().numpy().ravel().tolist(); E += list(b)
    return pd.DataFrame({'ecg_id': E, 'label': lab.loc[E].values, 'prob': P})

if a.predict_only:
    ck = torch.load(os.path.join(a.out, 'best_model.pt'), map_location=dev, weights_only=False); assert ck['norm'] == a.norm, ck['norm']
    model.load_state_dict(ck['model_state_dict']); pv = predict(va); pt = predict(te)
    pv.to_csv(os.path.join(a.out, 'pred_val.csv'), index=False); pt.to_csv(os.path.join(a.out, 'pred_test.csv'), index=False)
    print(dict(run=a.out, device=str(dev), val_auc=roc_auc_score(pv.label, pv.prob), test_auc=roc_auc_score(pt.label, pt.prob))); sys.exit(0)
os.makedirs(a.out, exist_ok=True); log = []; best = -1; T0 = time.time()
print(f'device {dev} split {a.split} norm {a.norm} seed {a.seed} n_train {len(tr)} n_val {len(va)} n_test {len(te)} '
      f'pos_weight {pw.item():.3f}', flush=True)
for ep in range(1, a.epochs + 1):
    t = time.time(); model.train(); L = 0; n = 0
    for x, am, y, _ in batches(tr, 32, True):
        x, am, y = x.to(dev), am.to(dev), y.to(dev); opt.zero_grad(); l = crit(model(x, am), y); l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); L += l.item(); n += 1
    pv = predict(va); auc = roc_auc_score(pv.label, pv.prob); sch.step()
    log.append(dict(epoch=ep, train_loss=L / max(n, 1), val_auc=auc, sec=round(time.time() - t, 1))); print(log[-1], flush=True)
    if auc > best:
        best = auc
        torch.save({'epoch': ep, 'best_val_auc': auc, 'model_state_dict': model.state_dict(), 'seed': a.seed,
                    'split': a.split, 'norm': a.norm}, os.path.join(a.out, 'best_model.pt'))
    json.dump(log, open(os.path.join(a.out, 'log.json'), 'w'), indent=1)
ck = torch.load(os.path.join(a.out, 'best_model.pt'), map_location=dev, weights_only=False); model.load_state_dict(ck['model_state_dict'])
pv = predict(va); pt = predict(te)
pv.to_csv(os.path.join(a.out, 'pred_val.csv'), index=False); pt.to_csv(os.path.join(a.out, 'pred_test.csv'), index=False)
r = dict(seed=a.seed, split=a.split, norm=a.norm, best_epoch=ck['epoch'], val_auc=roc_auc_score(pv.label, pv.prob),
         test_auc=roc_auc_score(pt.label, pt.prob), test_ap=average_precision_score(pt.label, pt.prob), n_test=len(pt),
         n_test_pos=int(pt.label.sum()), minutes=round((time.time() - T0) / 60, 1), device=str(dev))
json.dump(r, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1); print(r)
