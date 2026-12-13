"""Step 4b. Decision-curve figures from results/additional_analyses.json (no training, no new predictions).
Figure 4: PTB-XL test fold, Platt recalibration fitted on fold 9. Figure S5: exploratory external curves after split-sample local recalibration."""
import os, json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, 'figures'); RES = os.path.join(ROOT, 'results')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'legend.fontsize': 8,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
D = json.load(open(os.path.join(RES, 'additional_analyses.json')))['dca']
def save(fig, name, src):
    fig.text(0.01, -0.01, src, fontsize=7, color='#444444', ha='left', va='top')
    for ext in ('png', 'pdf', 'svg'): fig.savefig(os.path.join(FIG, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
def panel(ax, d, title):
    pt = [100 * p for p in d['pt']]
    ax.plot(pt, d['model'], color='#1f4e79', lw=1.8, label='CNN (recalibrated)')
    ax.plot(pt, d['sl35'], color='#c55a11', lw=1.4, label='Sokolow-Lyon \u22653.5 mV')
    ax.plot(pt, d['treat_all'], color='#7f7f7f', lw=1.0, ls='--', label='Refer all')
    ax.axhline(0, color='black', lw=0.8, label='Refer none')
    top = max(max(d['model']), max(d['treat_all'])) * 1.15
    ax.set_ylim(-0.25 * top, top); ax.set_xlim(pt[0], pt[-1])
    ax.set_xlabel('Threshold probability (%)'); ax.set_ylabel('Net benefit'); ax.set_title(title, loc='left')
    ax.legend(frameon=False, loc='upper right')
d = D['ptbxl']
fig, ax = plt.subplots(figsize=(5.2, 3.6))
panel(ax, d, f"PTB-XL test fold (n={d['n']:,}; {d['n_pos']} LVH)")
save(fig, 'Figure4_decision_curve', 'Data: PTB-XL v1.0.3, fold 10. CNN probabilities Platt-recalibrated on fold 9; Sokolow-Lyon from the in-house algorithm.')
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.6))
for ax, k, nm, lab in zip(axs, ['ningbo_split', 'georgia_split'], ['Ningbo', 'Georgia'], 'AB'):
    e = D[k]; panel(ax, e, f"{lab}. {nm}, evaluation half (n={e['n']:,}; {e['n_pos']} LVH)")
save(fig, 'FigureS5_external_decision_curves', 'Exploratory. Logistic recalibration fitted on a random half of each cohort (seed 20261213) and evaluated on the other half.')
print('decision-curve figures written')
