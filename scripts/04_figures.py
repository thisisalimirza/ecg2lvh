"""Step 4. Figures (300-dpi PNG + PDF + SVG) from results/stats_v5.json and results/curves_v5.json only."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'legend.fontsize': 8,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
R = json.load(open(os.path.join(RES, 'stats_v5.json'))); C = json.load(open(os.path.join(RES, 'curves_v5.json')))
CLU = json.load(open(os.path.join(RES, 'additional_analyses.json')))['cluster']   # patient-cluster bootstrap (step 3c)
os.makedirs(FIG, exist_ok=True)
COL = dict(model='#1f4e79', SL='#c55a11', CV='#7f7f7f', CP='#548235', GE='#7030a0', platt='#2e75b6')
def save(fig, name, src):
    fig.text(0.01, -0.01, src, fontsize=7, color='#444444', ha='left', va='top')
    for ext in ('png', 'pdf', 'svg'): fig.savefig(os.path.join(FIG, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
f3 = lambda x: f'{x:.3f}'
def pfmt(p):
    if p >= 0.001: return f'P={p:.3f}'
    m, e = f'{p:.1e}'.split('e'); return f'P={m}$\\times$10$^{{{int(e)}}}$'
# ---------- Figure 1: study design ----------
c = R['cohort']; E = R.get('external', {})
fig, ax = plt.subplots(figsize=(7.2, 4.2)); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 5.2)
def box(x, y, w, h, t, fc='#eef3f8'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04', fc=fc, ec='#1f4e79', lw=0.8)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=7.5, linespacing=1.35)
box(2.4, 4.05, 5.2, 0.95, f"PTB-XL v1.0.3 (Germany, Schiller devices)\n{c['total_ecgs']:,} ECGs from {c['total_patients']:,} patients\nLVH label in {c['total_lvh_ecgs']:,} ECGs (from the ECG report)")
box(0.1, 2.15, 3.0, 1.25, f"Training: folds 1-8\n{c['train_ecgs']:,} ECGs ({c['train_lvh']:,} LVH)\nmodel weights")
box(3.5, 2.15, 3.0, 1.25, f"Validation: fold 9\n{c['val_ecgs']:,} ECGs ({c['val_lvh']} LVH)\ncheckpoint, threshold\nand Platt recalibration")
box(6.9, 2.15, 3.0, 1.25, f"Internal test: fold 10\n{c['test_ecgs']:,} ECGs ({c['test_lvh']} LVH)\nCNN and 8 comparators\non the same ECGs")
for x in (1.6, 5.0, 8.4): ax.annotate('', xy=(x, 3.45), xytext=(5.0, 4.0), arrowprops=dict(arrowstyle='->', lw=0.8, color='#1f4e79'))
ext_t = []
for k, nm in [('ningbo', 'Ningbo (China)'), ('georgia', 'Georgia (USA)')]:
    if k in E: ext_t.append(f"{nm}: {E[k]['n_eligible']:,} readable ECGs; {E[k]['n_paired']:,} analysed ({E[k]['n_paired_lvh']:,} LVH)")
box(1.0, 0.2, 8.0, 1.45, "External validation: frozen CNN, no retraining or recalibration\n" + '\n'.join(ext_t) + "\nComparator on the same ECGs: in-house Sokolow-Lyon and Cornell voltage", fc='#fbefe6')
ax.annotate('', xy=(5.0, 1.72), xytext=(8.4, 2.1), arrowprops=dict(arrowstyle='->', lw=0.8, color='#c55a11'))
save(fig, 'Figure1_study_design', 'Data: PTB-XL v1.0.3 (PhysioNet); PhysioNet ecg-arrhythmia v1.0.0 (Ningbo); PhysioNet/CinC Challenge 2021 v1.0.3 (Georgia).')
# ---------- Figure 2: ROC and PR, internal test ----------
cr = R['criteria']['s42']; m = R['runs'][PRIMARY]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 4.9))
fig.subplots_adjust(bottom=0.36, wspace=0.32)
ax = axs[0]
ax.plot(C['model']['fpr'], C['model']['tpr'], color=COL['model'], lw=1.8, label=f"CNN, millivolt input (this study): {f3(m['auc'])} ({f3(CLU['model']['lo'])}-{f3(CLU['model']['hi'])})")
for k, col, lab in [('Sokolow-Lyon, in-house', COL['SL'], 'Sokolow-Lyon (in-house algorithm)'), ('Cornell voltage, in-house', COL['CV'], 'Cornell voltage (in-house algorithm)'),
                    ('Cornell product, 12SL', COL['CP'], 'Cornell product (GE 12SL, PTB-XL+)'), ('GE 12SL LVH statement', COL['GE'], 'GE 12SL LVH statement (PTB-XL+)')]:
    a = dict(cr[k]['crit_auc'], lo=CLU['criteria']['s42'][k]['crit_auc']['lo'], hi=CLU['criteria']['s42'][k]['crit_auc']['hi']); ax.plot(C[k]['fpr'], C[k]['tpr'], color=col, lw=1.1, label=f"{lab}: {f3(a['auc'])} ({f3(a['lo'])}-{f3(a['hi'])})")
o = R['op_model']; s = R['op_criteria']['Sokolow-Lyon, in-house']
ax.plot(1 - o['spec'], o['sens'], 'o', color=COL['model'], ms=5, mec='white', zorder=5, label='CNN at validation-fold threshold 0.766')
ax.plot(1 - s['spec'], s['sens'], 's', color=COL['SL'], ms=5, mec='white', zorder=5, label='Sokolow-Lyon \u22653.5 mV')
ax.plot([0, 1], [0, 1], ':', color='#bbbbbb', lw=0.8); ax.set_xlabel('1 - specificity'); ax.set_ylabel('Sensitivity')
ax.set_title('A. ROC curves, PTB-XL test fold', loc='left'); ax.legend(loc='upper left', bbox_to_anchor=(-0.18, -0.17), frameon=False, fontsize=7.3, title='AUC (95% CI), PTB-XL test fold', title_fontsize=7.5)
ax = axs[1]; ap = m['ap']
ax.plot(C['model']['rec'], C['model']['prec'], color=COL['model'], lw=1.8, label=f"CNN, millivolt input (this study): AP {f3(ap['ap'])} ({f3(ap['lo'])}-{f3(ap['hi'])})")
ax.axhline(c['test_lvh'] / c['test_ecgs'], ls=':', color='#999999', lw=0.8, label=f"Prevalence {100*c['test_lvh']/c['test_ecgs']:.1f}%")
ax.plot(o['sens'], o['ppv'], 'o', color=COL['model'], ms=5, mec='white', label='CNN at validation-fold threshold'); ax.plot(s['sens'], s['ppv'], 's', color=COL['SL'], ms=5, mec='white', label='Sokolow-Lyon \u22653.5 mV (in-house)')
ax.set_xlabel('Sensitivity (recall)'); ax.set_ylabel('Positive predictive value (precision)'); ax.set_ylim(0, 1.02)
ax.set_title('B. Precision-recall, PTB-XL test fold', loc='left'); ax.legend(loc='upper left', bbox_to_anchor=(-0.18, -0.17), frameon=False, fontsize=7.3)
save(fig, 'Figure2_ROC_PR_internal', f"PTB-XL fold 10 (n={c['test_ecgs']:,}; {c['test_lvh']} LVH). AUC CIs: patient-cluster bootstrap (2,000 resamples of patients); AP CI: 2,000 bootstrap resamples. Model: seed 42.")
# ---------- Figure 3: calibration ----------
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3))
for ax, key, title, col in [(axs[0], 'cal_raw', 'A. CNN as trained (this study)', COL['model']), (axs[1], 'cal_platt', 'B. CNN after Platt recalibration\n(fitted on validation fold)', COL['platt'])]:
    d = R[key]['deciles']; x = [b['mean_pred'] for b in d]; yy = [b['obs'] for b in d]
    lo = [b['obs'] - b['obs_ci'][0] for b in d]; hi = [b['obs_ci'][1] - b['obs'] for b in d]
    ax.errorbar(x, yy, yerr=[lo, hi], fmt='o', color=col, ms=4, capsize=2, lw=0.8); ax.plot([0, 1], [0, 1], ':', color='#999999', lw=0.8)
    k = R[key]; ax.text(0.03, 0.97, f"Slope {k['slope']:.2f} ({k['slope_ci'][0]:.2f}-{k['slope_ci'][1]:.2f})\nCalibration-in-the-large {k['citl']:.2f} ({k['citl_ci'][0]:.2f} to {k['citl_ci'][1]:.2f})\nBrier {k['brier']:.3f} (prevalence-only {k['brier_null']:.3f})",
                        transform=ax.transAxes, va='top', fontsize=7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel('Mean predicted probability (decile)'); ax.set_ylabel('Observed LVH proportion'); ax.set_title(title, loc='left')
save(fig, 'Figure3_calibration', f"PTB-XL fold 10, deciles of predicted probability; error bars are Wilson 95% CIs; slope/intercept CIs from 1,000 bootstrap resamples.")
# ---------- Figure 4: external validation ROC ----------
ext = [(k, nm) for k, nm in [('ningbo', 'Ningbo'), ('georgia', 'Georgia')] if k in E]
if ext:
    fig, axs = plt.subplots(1, len(ext), figsize=(3.7 * len(ext), 3.8)); axs = np.atleast_1d(axs)
    for ax, (k, nm) in zip(axs, ext):
        e = E[k]; cc = C[f'ext_{k}']; d = e['vs_SL_s42']; d2 = e['vs_CV_s42']
        ax.plot(cc['fpr'], cc['tpr'], color=COL['model'], lw=1.8, label=f"CNN (this study): {f3(e['model_paired']['auc'])} ({f3(e['model_paired']['lo'])}-{f3(e['model_paired']['hi'])})")
        ax.plot(cc['sl_fpr'], cc['sl_tpr'], color=COL['SL'], lw=1.1, label=f"Sokolow-Lyon (in-house): {f3(e['SL']['auc'])} ({f3(e['SL']['lo'])}-{f3(e['SL']['hi'])})")
        ax.plot([0, 1], [0, 1], ':', color='#bbbbbb', lw=0.8)
        ax.set_title(f"{'AB'[ext.index((k, nm))]}. {nm} cohort: n={e['n_paired']:,}, {e['n_paired_lvh']:,} LVH", loc='left', fontsize=9.5)
        ax.text(0.98, 0.42, f"CNN minus Sokolow-Lyon\n{d['diff']:+.3f} (95% CI {d['lo']:.3f} to {d['hi']:.3f})\nHolm-adjusted {pfmt(d['p_holm'])}", transform=ax.transAxes, ha='right', fontsize=7.5)
        ax.set_xlabel('1 - specificity'); ax.set_ylabel('Sensitivity'); ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.02), frameon=False, fontsize=6.9, title='AUC (95% CI), same ECGs', title_fontsize=7.1, handlelength=1.2)
    save(fig, 'Figure6_external_validation', 'Data: Ningbo, PhysioNet ecg-arrhythmia v1.0.0; Georgia, PhysioNet/CinC Challenge 2021 v1.0.3. Label: SNOMED CT 164873001.\nCNN trained on PTB-XL (seed 42), applied without retraining or recalibration. DeLong tests, Holm-adjusted over 2 comparisons per cohort.')
# ---------- Figure 5: forest plot of AUC difference (model minus in-house Sokolow-Lyon) ----------
SHORT = {'Sex': 'Sex', 'Age': 'Age', 'Complete bundle branch block': 'Complete BBB', 'Recording device': 'Device', 'Signal-quality annotation': 'Signal quality'}
LVL = {'Absent': 'absent', 'Schiller AT-6/AT-60': 'Schiller AT-6/AT-60', 'Schiller CS-12/CS100': 'Schiller CS-12/CS100', 'None': 'no annotated problem', 'Any (drift, noise or electrode problem)': 'drift, noise or electrode problem'}
rows = [('PTB-XL test fold (this study)', None), ('All ECGs', dict(cr['Sokolow-Lyon, in-house'], lo=CLU['criteria']['s42']['Sokolow-Lyon, in-house']['lo'], hi=CLU['criteria']['s42']['Sokolow-Lyon, in-house']['hi']))]
rows.append(('Report written by cardiologist', R['prov_human']['Sokolow-Lyon, in-house']))
rows.append(('Report generated by device', R['prov_auto']['Sokolow-Lyon, in-house']))
rows.append(('PTB-XL subgroups (post hoc)', None))
for var, d in R['subgroups'].items():
    for lv, r in d['levels'].items():
        if 'vs_SLin' in r: rows.append((f"{SHORT[var]}: {LVL.get(lv, lv)}".replace('>=', '\u2265'), r['vs_SLin']))
rows.append(('External cohorts (frozen CNN)', None))
for k, nm in ext: rows.append((nm, E[k]['vs_SL_s42']))
fig, ax = plt.subplots(figsize=(8.6, 0.36 * len(rows) + 1.2))
labs = []
for i, (lab, d) in enumerate(rows[::-1]):
    labs.append(lab)
    if d is None: continue
    col = COL['SL'] if lab in [nm for _, nm in ext] else COL['model']
    ax.errorbar(d['diff'], i, xerr=[[d['diff'] - d['lo']], [d['hi'] - d['diff']]], fmt='o', color=col, ms=4, capsize=2.5, lw=1.1)
    ax.text(1.02, i, (f"{d['diff']:+.3f} ({d['lo']:+.3f} to {d['hi']:+.3f})   {d['n']:,}/{d['n_pos']:,}").replace('-', '\u2212'), transform=ax.get_yaxis_transform(), va='center', fontsize=10)
ax.text(1.02, len(rows) - 0.3, 'Difference (95% CI)   ECGs/LVH', transform=ax.get_yaxis_transform(), va='bottom', fontsize=10, fontweight='bold')
ax.set_yticks(range(len(rows))); ax.set_yticklabels(labs, fontsize=10.5)
for t, (lab, d) in zip(ax.get_yticklabels(), rows[::-1]):
    if d is None: t.set_fontweight('bold')
ax.axvline(0, color='#555555', lw=0.7); ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlabel('AUC difference, CNN minus in-house Sokolow-Lyon voltage (95% CI)', fontsize=10.5); ax.tick_params(axis='x', labelsize=10)
save(fig, 'Figure5_forest_auc_difference', 'Positive values favour the CNN. Same ECGs for both methods in every row. 95% CIs: patient-cluster bootstrap for PTB-XL rows; DeLong for external cohorts (no patient identifiers released). BBB, bundle branch block.\nData: PTB-XL v1.0.3 test fold; Ningbo, PhysioNet ecg-arrhythmia v1.0.0; Georgia, PhysioNet/CinC Challenge 2021 v1.0.3.')
# ---------- Supplementary figures ----------
oc = R['occlusion']['conditions']; ks = list(oc)
fig, ax = plt.subplots(figsize=(6.5, 0.22 * len(ks) + 0.8))
ax.barh(range(len(ks))[::-1], [oc[k]['delta_auc'] for k in ks], color=[COL['model'] if oc[k]['kind'] != 'amplitude' else COL['SL'] for k in ks])
ax.set_yticks(range(len(ks))[::-1]); ax.set_yticklabels(ks, fontsize=7); ax.axvline(0, color='k', lw=0.6)
ax.set_xlabel(f"Change in test AUC from unoccluded {R['occlusion']['baseline_auc']:.3f}"); ax.set_title('Occlusion and amplitude perturbation (descriptive)', loc='left')
save(fig, 'FigureS1_occlusion', 'PTB-XL fold 10; seed-42 model; occluded samples set to 0 mV after per-lead mean removal.')
fig, ax = plt.subplots(figsize=(4.8, 3.0))
arms = [('CNN, millivolt (seed 42)', 'folds_raw_mv_s42'), ('Millivolt, seed 1', 'folds_raw_mv_s1'), ('Millivolt, seed 2', 'folds_raw_mv_s2'),
        ('Per-lead z-score + amplitudes', 'folds_zlead_amp_s42'), ('Single global scale', 'folds_global_s42'),
        ('Per-lead z-score, seed 42', 'folds_zlead_s42'), ('Per-lead z-score, seed 1', 'folds_zlead_s1'), ('Per-lead z-score, seed 2', 'folds_zlead_s2')]
for i, (nm, r) in enumerate(arms[::-1]):
    a = R['runs'][r]; ax.errorbar(a['auc'], i, xerr=[[a['auc'] - a['lo']], [a['hi'] - a['auc']]], fmt='o', color=COL['model'], ms=3.5, capsize=2)
ax.set_yticks(range(len(arms))); ax.set_yticklabels([a[0] for a in arms[::-1]], fontsize=7); ax.set_xlabel('Test AUC (95% CI)')
ax.set_title('Input-normalization ablation and seeds', loc='left')
save(fig, 'FigureS4_ablation_seeds', 'PTB-XL fold 10; identical architecture and training recipe; only input normalization or seed differs.')
if ext:
    fig, axs = plt.subplots(1, len(ext), figsize=(3.6 * len(ext), 3.2)); axs = np.atleast_1d(axs)
    for ax, (k, nm) in zip(axs, ext):
        for key, col, lab in [('cal_raw', COL['model'], 'As trained'), ('cal_platt', COL['platt'], 'Platt (PTB-XL validation)')]:
            d = E[k][key]['deciles']; ax.plot([b['mean_pred'] for b in d], [b['obs'] for b in d], 'o-', color=col, ms=3, lw=0.8, label=f"{lab}: slope {E[k][key]['slope']:.2f}")
        ax.plot([0, 1], [0, 1], ':', color='#999999'); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_title(f'{nm}', loc='left')
        ax.set_xlabel('Mean predicted probability'); ax.set_ylabel('Observed LVH proportion'); ax.legend(frameon=False, fontsize=6.8, loc='upper left')
    save(fig, 'FigureS2_external_calibration', 'Deciles of predicted probability in each external cohort; no local recalibration.')
    fig, ax = plt.subplots(figsize=(5.0, 3.0)); labs = ['PTB-XL test'] + [nm for _, nm in ext]
    med = [R['SL_nonLVH_median_iqr_ptbxl_test']] + [E[k]['SL_nonLVH_median_iqr'] for k, _ in ext]
    medl = [R['SL_LVH_median_iqr_ptbxl_test']] + [E[k]['SL_LVH_median_iqr'] for k, _ in ext]
    for i, (a, b) in enumerate(zip(med, medl)):
        ax.errorbar(i - 0.1, a[0], yerr=[[a[0] - a[1]], [a[2] - a[0]]], fmt='o', color=COL['CV'], capsize=2, label='No LVH' if i == 0 else None)
        ax.errorbar(i + 0.1, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], fmt='s', color=COL['SL'], capsize=2, label='LVH' if i == 0 else None)
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs); ax.set_ylabel('Sokolow-Lyon voltage, mV (median, IQR)'); ax.legend(frameon=False)
    ax.set_title('Measured QRS voltage by cohort', loc='left')
    save(fig, 'FigureS3_voltage_by_cohort', 'In-house Sokolow-Lyon measurement applied identically to all cohorts.')
print('figures written to', FIG)
