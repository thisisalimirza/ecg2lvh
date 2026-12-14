"""Supplementary table definitions (S1-S17). Every cell comes from results/stats_v5.json through v(path, fmt);
fx(text, description) registers a design constant or definition (identity when no ledger is attached)."""
from tables import CRIT_ORDER, CUTOFF, ci3, auc_cell, pct_cell, DASH, MINUS
_id = lambda t, d='': t
CLN = 'patient-cluster bootstrap 95% CIs (2,000 resamples of the 1,904 test-fold patients with all their ECGs; percentile intervals)'

def _lr(v, base, k):
    return f"{v(base + [k, 0], 'd1' if k == 'lr_pos' else 'd2')} ({v(base + [k, 1], 'd1' if k == 'lr_pos' else 'd2')}{DASH}{v(base + [k, 2], 'd1' if k == 'lr_pos' else 'd2')})"

def pcell(v, S, base, key):
    """P value cell or an em dash when the key is not present"""
    x = S
    try:
        for k in base + [key]: x = x[k]
    except (KeyError, TypeError): return '\u2014'
    return v(base + [key], 'pv')

def _pd(v, S, b, key):
    """paired difference in percentage points with CI and Holm P, or an em dash"""
    if key not in S[b[0]][b[1]] or S[b[0]][b[1]][key].get('diff') is None: return '\u2014'
    q = b + [key]; ci = ci3(v, q, fmt='pp1')
    return f"{v(q + ['diff'], 'pp1')} ({ci}); {v(q + ['p_holm'], 'pvcl')}"

def s1(v, S, fx=_id):
    h = ['Method', 'Measurement source', 'Definition of the score', 'Cut-off for sensitivity and specificity', 'Continuous score used for the AUC']
    inh = 'In-house algorithm (Supplementary Methods)'; g = 'GE Marquette 12SL measurements (PTB-XL+)'
    f = lambda t: fx(t, 'definition of a published criterion or of this study')
    rows = [
      ['Sokolow-Lyon, in-house', inh, f('SV1 + max(RV5, RV6)'), f('\u22653.5 mV'), 'Voltage'],
      ['Cornell voltage, in-house', inh, f('RaVL + SV3'), f('>2.8 mV in men, >2.0 mV in women'), f('Voltage, plus 0.8 mV in women')],
      ['Sokolow-Lyon, 12SL', g, f('SV1 + max(RV5, RV6)'), f('\u22653.5 mV'), 'Voltage'],
      ['Cornell voltage, 12SL', g, f('RaVL + SV3'), f('>2.8 mV in men, >2.0 mV in women'), f('Voltage, plus 0.8 mV in women')],
      ['Cornell product, 12SL', g, f('(RaVL + SV3, plus 0.6 mV in women) \u00d7 QRS duration, with voltage in mm (10 mm = 1 mV) and duration in ms'), f('\u22652,440 mm\u00b7ms'), 'Product'],
      ['Peguero-Lo Presti, 12SL', g, f('Deepest S wave in any lead + SV4'), f('\u22652.8 mV in men, \u22652.3 mV in women'), f('Voltage, plus 0.5 mV in women')],
      ['Romhilt-Estes points, 12SL (approximate)', g, f('Points: voltage (R or S \u22652.0 mV in a limb lead, S \u22653.0 mV in V1 or V2, or R \u22653.0 mV in V5 or V6) 3; ST depression \u22650.05 mV with a negative T wave in V5 or V6 3; P terminal force in V1 (negative P amplitude \u22640.1 mV with negative duration \u226540 ms) 3; frontal QRS axis \u2264\u221230\u00b0 2; QRS duration \u226590 ms 1; R peak time in V5 or V6 \u226550 ms 1'), f('\u22655 points (\u22654 points reported in Supplementary Table S4)'), 'Points'],
      ['GE 12SL LVH statement', 'GE Marquette 12SL statements (PTB-XL+)', f('Grade 4: statement code LVH2 ("left ventricular hypertrophy"); 3: LVH ("voltage criteria for left ventricular hypertrophy"); 2: LVH3 ("moderate voltage criteria for LVH, may be normal variant"); 1: QRSV ("minimal voltage criteria for LVH, may be normal variant"); 0: none'), f('Grade \u22653 (LVH2 or LVH issued)'), f('Grade 0 to 4')],
    ]
    note = ('All amplitudes in mV; S-wave amplitudes taken as positive magnitudes. The Romhilt-Estes score could only be approximated because 12SL does not release the ST-T and P-wave morphology classes used in the original score. '
            'Each continuous score is the quantity a clinician would compare with the cut-off, adjusted for sex where the published cut-off is sex-specific, so that one cut-off applies to all ECGs.')
    return 'Supplementary Table S2. Definitions of the eight conventional comparators.', h, rows, note

def s2(v, S, fx=_id):
    h = ['Comparator', 'Comparator AUC (95% CI)'] + [f'{nm}: difference (95% CI); Holm P' for nm in ('Seed 42', 'Seed 1', 'Seed 2')]
    C = ['add', 'cluster']
    rows = [['CNN, millivolt input', '\u2014'] + [f"AUC {auc_cell(v, C + ['models', s])}" for s in ('s42', 's1', 's2')]]
    for k in CRIT_ORDER:
        rows.append([k, auc_cell(v, C + ['criteria', 's42', k, 'crit_auc'])] + [f"{v(C + ['criteria', s, k, 'diff'], 'd3')} ({ci3(v, C + ['criteria', s, k])}); {v(C + ['criteria', s, k, 'p_holm'], 'pvcl')}" for s in ('s42', 's1', 's2')])
    note = (f"CNN minus comparator, PTB-XL test fold. 95% CIs from a patient-cluster bootstrap ({v(C + ['B'], 'int')} resamples of {v(C + ['n_patients'], 'int')} patients, the same resamples for every comparison; percentile intervals); "
            "P values from a Wald test on the bootstrap standard error, Holm-adjusted across the eight comparisons within each training run.")
    return 'Supplementary Table S3. Comparison with the eight conventional methods in each of the three training runs.', h, rows, note

def s3(v, S, fx=_id):
    h = ['Method', 'TP / FN / FP / TN', 'Sensitivity (95% CI)', 'Specificity (95% CI)', 'PPV (95% CI)', 'NPV (95% CI)', 'LR+ (95% CI)', 'LR\u2212 (95% CI)', 'Sensitivity, CNN minus method, percentage points (95% CI); Holm P', 'Specificity, CNN minus method, percentage points (95% CI); Holm P']
    def row(name, b, mc=True):
        return [name, ' / '.join(v(b + [k], 'int') for k in ('tp', 'fn', 'fp', 'tn')), pct_cell(v, b, 'sens'), pct_cell(v, b, 'spec'), pct_cell(v, b, 'ppv'), pct_cell(v, b, 'npv'),
                _lr(v, b, 'lr_pos'), _lr(v, b, 'lr_neg'), _pd(v, S, b, 'sens_diff') if mc else '\u2014', _pd(v, S, b, 'spec_diff') if mc else '\u2014']
    rows = [row(f"CNN, millivolt input (threshold {v(['threshold', 'value'], 'd3')})", ['op_model'], mc=False)]
    rows += [row(k, ['op_criteria', k]) for k in CRIT_ORDER]
    rows += [row('Romhilt-Estes points \u22654, 12SL', ['op_criteria', 'Romhilt-Estes points >=4, 12SL'])]
    note = ('PTB-XL test fold. Cut-offs as in Supplementary Table S2; the CNN threshold was fixed on the validation fold. Patient-cluster bootstrap 95% CIs (2,000 resamples of the 1,904 test-fold patients with all their ECGs; percentile intervals) for proportions, likelihood ratios and paired differences. '
            'Paired differences compare the CNN with each method on the same ECGs (sensitivity among LVH ECGs, specificity among ECGs without LVH); P values from a Wald test on the bootstrap standard error, Holm-adjusted across the eight standard comparators within sensitivity and within specificity. Romhilt-Estes ≥4 points is a supplementary cut-off and was not tested.')
    return 'Supplementary Table S4. Operating characteristics of the CNN and of every comparator at its cut-off, with paired comparisons.', h, rows, note

def s4(v, S, fx=_id):
    h = ['Stratum (defined by)', 'LVH ECGs, n', 'Flagged by CNN: n (% , 95% CI)', 'ECGs without LVH, n', 'Flagged by CNN: n (%, 95% CI)', 'CNN AUC within stratum (95% CI)']
    def row(name, b):
        return [name, v(b + ['n_lvh'], 'int'), f"{v(b + ['detected'], 'int')} ({pct_cell(v, b, 'sens')})", v(b + ['n_nonlvh'], 'int'), f"{v(b + ['fp'], 'int')} ({pct_cell(v, b, 'fpr')})",
                f"{v(b + ['auc_within', 'auc'], 'd3')} ({ci3(v, b + ['auc_within'])})"]
    rows = [row('Voltage-negative (in-house Sokolow-Lyon and Cornell below cut-off)', ['voltage_negative_inhouse']),
            row('Voltage-negative (12SL Sokolow-Lyon and Cornell below cut-off)', ['voltage_negative_12SL']),
            row('Voltage-positive (in-house Sokolow-Lyon or Cornell at or above cut-off)', ['voltage_positive_inhouse'])]
    h[2] = 'Flagged by CNN among LVH ECGs: n (proportion, 95% CI)'; h[4] = 'Flagged by CNN among ECGs without LVH: n (proportion, 95% CI)'
    note = 'PTB-XL test fold, CNN at the validation-selected threshold. Patient-cluster bootstrap 95% CIs (2,000 resamples of the 1,904 test-fold patients with all their ECGs; percentile intervals) for proportions and AUCs.'
    return 'Supplementary Table S5. Performance of the CNN in strata defined by conventional voltage criteria.', h, rows, note

def s5(v, S, fx=_id):
    h = ['Evaluation', 'Calibration slope (95% CI)', 'Calibration-in-the-large (95% CI)', 'Brier score (95% CI)', 'Brier, prevalence-only reference', 'Mean predicted probability', 'Observed prevalence']
    def row(name, b, ci=True):
        return [name, (f"{v(b + ['slope'], 'd2')} ({v(b + ['slope_ci', 0], 'd2')}{DASH}{v(b + ['slope_ci', 1], 'd2')})" if ci else v(b + ['slope'], 'd2')),
                (f"{v(b + ['citl'], 'd2')} ({v(b + ['citl_ci', 0], 'd2')} to {v(b + ['citl_ci', 1], 'd2')})" if ci else v(b + ['citl'], 'd2')),
                (f"{v(b + ['brier'], 'd3')} ({v(b + ['brier_ci', 0], 'd3')}{DASH}{v(b + ['brier_ci', 1], 'd3')})" if ci else v(b + ['brier'], 'd3')),
                v(b + ['brier_null'], 'd3'), v(b + ['mean_pred'], 'pct'), v(b + ['prevalence'], 'pct')]
    rows = [row('PTB-XL test fold, as trained', ['cal_raw']), row('PTB-XL test fold, Platt-recalibrated', ['cal_platt']), row('PTB-XL validation fold, as trained', ['cal_raw_val'], ci=False)]
    note = (f"Patient-cluster bootstrap 95% CIs ({v(['cal_raw', 'B'], 'int')} resamples of test-fold patients with all their ECGs). Platt recalibration, fitted on the validation fold: logit(p\u2032) = {v(['platt', 'a'], 'd2')} + {v(['platt', 'b'], 'd2')} \u00d7 logit(p). "
            'Calibration-in-the-large is the intercept of a logistic model with the model logit as offset.')
    return 'Supplementary Table S9. Calibration of the CNN on PTB-XL, as trained and after Platt recalibration.', h, rows, note

def s6(v, S, fx=_id):
    h = ['Variable', 'Level', 'ECGs, n', 'LVH, n', 'CNN AUC (95% CI)', 'CNN minus in-house Sokolow-Lyon (95% CI)', 'Sensitivity at threshold', 'Specificity at threshold']
    rows = []
    for var, blk in S['subgroups'].items():
        for lev, d in blk['levels'].items():
            b = ['subgroups', var, 'levels', lev]
            if 'model' in d and 'vs_SLin' in d:
                lev = lev.replace('>=', '\u2265'); rows.append([var, lev, v(b + ['n'], 'int'), v(b + ['n_lvh'], 'int'), auc_cell(v, b + ['model']), f"{v(b + ['vs_SLin', 'diff'], 'd3')} ({ci3(v, b + ['vs_SLin'])})",
                             pct_cell(v, b + ['op'], 'sens'), pct_cell(v, b + ['op'], 'spec')])
            else:
                lev = lev.replace('>=', '\u2265'); rows.append([var, lev, v(b + ['n'], 'int'), v(b + ['n_lvh'], 'int'), 'not estimable', 'not estimable', 'not estimable', 'not estimable'])
        if blk.get('heterogeneity'):
            b = ['subgroups', var, 'heterogeneity']
            rows.append([var, 'Heterogeneity of AUC across levels', '', '', f"\u03c7\u00b2 = {v(b + ['Q'], 'd2')}, df = {v(b + ['df'], 'intnc')}", f"P = {v(b + ['p'], 'pv')}", f"Holm-adjusted P = {v(b + ['p_holm'], 'pv')}", ''])
        else:
            rows.append([var, 'Heterogeneity of AUC across levels', '', '', 'not tested (fewer than two estimable levels)', '', '', ''])
    note = ('PTB-XL test fold; subgroups defined after the primary analysis. Patient-cluster bootstrap 95% CIs (2,000 resamples of the 1,904 test-fold patients with all their ECGs; percentile intervals). Heterogeneity: Wald \u03c7\u00b2 test of equal AUC across levels using the bootstrap covariance of the level AUCs; Holm adjustment across the variables with at least two estimable levels. '
            'Levels with too few LVH ECGs for an AUC are marked not estimable. Race and ethnicity are not recorded in PTB-XL.')
    return 'Supplementary Table S11. Performance of the CNN in subgroups of the PTB-XL test fold.', h, rows, note

def s7(v, S, fx=_id):
    h = ['Initial report', 'ECGs, n', 'LVH, n', 'CNN AUC (95% CI)', 'In-house Sokolow-Lyon AUC (95% CI)', 'Difference (95% CI); P', '12SL Sokolow-Lyon AUC', '12SL statement AUC (95% CI)', 'Difference vs 12SL statement (95% CI); P']
    def row(name, b):
        return [name, v(b + ['n'], 'int'), v(b + ['n_lvh'], 'int'), auc_cell(v, b + ['model']), auc_cell(v, b + ['Sokolow-Lyon, in-house', 'crit_auc']),
                f"{v(b + ['Sokolow-Lyon, in-house', 'diff'], 'd3')} ({ci3(v, b + ['Sokolow-Lyon, in-house'])}); {v(b + ['Sokolow-Lyon, in-house', 'p'], 'pv')}",
                v(b + ['Sokolow-Lyon, 12SL', 'crit_auc', 'auc'], 'd3'), auc_cell(v, b + ['GE 12SL LVH statement', 'crit_auc']),
                f"{v(b + ['GE 12SL LVH statement', 'diff'], 'd3')} ({ci3(v, b + ['GE 12SL LVH statement'])}); {v(b + ['GE 12SL LVH statement', 'p'], 'pv')}"]
    rows = [row('Written by a cardiologist', ['prov_human']), row('Generated by the recording device', ['prov_auto'])]
    ph = ['prov_human_op']
    note = (f"PTB-XL test fold. Test of the difference between the two subsets in the CNN advantage over in-house Sokolow-Lyon voltage: difference of AUC differences {v(['prov_interaction_SLin', 'diff_of_diffs'], 'd3')} (95% CI {v(['prov_interaction_SLin', 'lo'], 'd4')}{DASH}{v(['prov_interaction_SLin', 'hi'], 'd3')}), P = {v(['prov_interaction_SLin', 'p'], 'pv')}; exploratory, with {v(['prov_interaction_SLin', 'n_lvh_auto'], 'int')} LVH ECGs in the device-generated subset. "
            "Patient-cluster bootstrap 95% CIs (2,000 resamples of the 1,904 test-fold patients with all their ECGs; percentile intervals); P values from a Wald test on the bootstrap standard error. "
            f"Difference in the CNN's own AUC between subsets: {v(['prov_model_auc_diff', 'diff'], 'd3')} (95% CI {ci3(v, ['prov_model_auc_diff'])}), P = {v(['prov_model_auc_diff', 'p'], 'pv')}. "
            f"In the cardiologist-written subset the CNN at the validation threshold had sensitivity {v(ph + ['sens'], 'pct')} and specificity {v(ph + ['spec'], 'pct')}. "
            'All test ECGs were validated by a human reader. P values are unadjusted; the main-text comparison is the one with in-house Sokolow-Lyon voltage.')
    return 'Supplementary Table S17. Label provenance: performance by origin of the initial report.', h, rows, note

def s8(v, S, fx=_id):
    h = ['Training run', 'Test AUC (95% CI)', 'Average precision', 'Validation AUC', 'Best epoch', 'Threshold (max F1, validation)', 'Sensitivity', 'Specificity']
    rows = []
    for s in ('42', '1', '2'):
        b = ['runs', 'folds_raw_mv_s' + s]; o = ['op_model'] if s == '42' else ['op_seeds', 's' + s]
        thr = v(['threshold', 'value'], 'd3') if s == '42' else v(['op_seeds', 's' + s, 'threshold'], 'd3')
        rows.append([f'Seed {s}', auc_cell(v, b), v(b + ['ap', 'ap'], 'd3'), v(b + ['val_auc'], 'd3'), v(b + ['best_epoch'], 'intnc'), thr, pct_cell(v, o, 'sens'), pct_cell(v, o, 'spec')])
    pw = lambda k: f"{v(['seed_pairwise', k, 'diff'], 'd3')} ({ci3(v, ['seed_pairwise', k])}); P = {v(['seed_pairwise', k, 'p'], 'pv')}"
    note = (f"PTB-XL test fold. Three runs with different random seeds and otherwise identical settings; the seed-42 run is the reported model. " + CLN[0].upper() + CLN[1:] + ". "
            f"Paired AUC differences: seed 42 minus seed 1 {pw('42_vs_1')}; seed 42 minus seed 2 {pw('42_vs_2')}; seed 1 minus seed 2 {pw('1_vs_2')}. "
            f"Spearman correlation of predicted probabilities: {v(['seed_agreement', 'spearman_42_1'], 'd3')} (seeds 42 and 1), {v(['seed_agreement', 'spearman_42_2'], 'd3')} (42 and 2), {v(['seed_agreement', 'spearman_1_2'], 'd3')} (1 and 2). "
            f"Adding in-house Sokolow-Lyon voltage to the CNN logit in a logistic model changed the AUC by {v(['combined', 'vs_model', 'diff'], 'd3')} ({ci3(v, ['combined', 'vs_model'])}; P = {v(['combined', 'vs_model', 'p'], 'pv')}). "
            'Each run chooses its own threshold on the validation fold.')
    return 'Supplementary Table S10. Training runs, run-to-run agreement and the combined model.', h, rows, note

def s9(v, S, fx=_id):
    h = ['Model (input normalization)', 'Seed', 'Test AUC (95% CI)', 'Average precision', 'Best epoch']
    rows = []
    for nm, key, seeds in [('Millivolt, per-lead mean removed (primary)', 'raw_mv', ('42', '1', '2')), ('Per-lead standardized', 'zlead', ('42', '1', '2')),
                           ('One scale per recording', 'global', ('42',)), ('Per-lead standardized plus 12 per-lead log standard deviations', 'zlead_amp', ('42',))]:
        for s in seeds:
            b = ['runs', f'folds_{key}_s{s}']; rows.append([nm, f'Seed {s}', auc_cell(v, b), v(b + ['ap', 'ap'], 'd3'), v(b + ['best_epoch'], 'intnc')])
    pairs = [('raw_mv_vs_zlead', 'Millivolt minus per-lead standardized'), ('raw_mv_vs_global', 'Millivolt minus one scale per recording'), ('raw_mv_vs_zlead_amp', 'Millivolt minus standardized plus amplitudes'),
             ('zlead_amp_vs_zlead', 'Standardized plus amplitudes minus standardized'), ('global_vs_zlead', 'One scale per recording minus standardized'), ('zlead_amp_vs_global', 'Standardized plus amplitudes minus one scale')]
    for k, nm in pairs:
        b = ['ablation', k]; rows.append([nm + ' (seed 42)', '', f"{v(b + ['diff'], 'd3')} ({ci3(v, b)})", f"Holm P = {v(b + ['p_holm'], 'pv')}", ''])
    note = ('PTB-XL test fold. All models: identical network, training recipe and data; only the input normalization differs. Patient-cluster bootstrap 95% CIs (2,000 resamples of the 1,904 test-fold patients with all their ECGs; percentile intervals); paired differences use the seed-42 runs, Wald P from the bootstrap standard error, Holm-adjusted across the six comparisons. '
            'The three-run mean of the standardized model is ' + f"{v(['zlead_3seed', 'mean'], 'd3')} (SD {v(['zlead_3seed', 'sd'], 'd3')}).")
    return 'Supplementary Table S12. Input-normalization ablation: development models and paired comparisons.', h, rows, note

def s10(v, S, fx=_id):
    cs = [('ningbo', 'Ningbo'), ('georgia', 'Georgia'), ('chapman', 'Chapman-Shaoxing')]
    h = ['Measure'] + [n for _, n in cs]
    R = lambda f: [f(['external', k]) for k, _ in cs]
    rows = [
      ['Records available, n'] + R(lambda b: v(b + ['n_records'], 'int')),
      ['ECGs analysed (readable header and signal), n'] + R(lambda b: v(b + ['n_eligible'], 'int')),
      ['LVH ECGs, n (prevalence)'] + R(lambda b: f"{v(b + ['n_lvh'], 'int')} ({v(b + ['prevalence'], 'pct')})"),
      ['ECGs shorter than 10 seconds (zero-padded), n'] + R(lambda b: v(b + ['n_padded'], 'int')),
      ['ECGs with a flat (zero-variance) lead, n'] + R(lambda b: v(b + ['n_flat'], 'int')),
      ['ECGs with sampling gain other than 1,000 units per mV, n'] + R(lambda b: v(b + ['gain_not_1000'], 'int')),
      ['ECGs with in-house voltage and known sex (paired analysis), n (LVH)'] + R(lambda b: f"{v(b + ['n_paired'], 'int')} ({v(b + ['n_paired_lvh'], 'int')})"),
      ['CNN AUC, seed 42 (95% CI), all analysed ECGs'] + R(lambda b: auc_cell(v, b + ['model', 's42'])),
      ['CNN AUC, seed 1 (95% CI)'] + R(lambda b: auc_cell(v, b + ['model', 's1'])),
      ['CNN AUC, seed 2 (95% CI)'] + R(lambda b: auc_cell(v, b + ['model', 's2'])),
      ['Average precision, seed 42 (95% CI)'] + R(lambda b: f"{v(b + ['model_ap', 'ap'], 'd3')} ({v(b + ['model_ap', 'lo'], 'd3')}{DASH}{v(b + ['model_ap', 'hi'], 'd3')})"),
      ['Paired set: CNN AUC, seed 42 (95% CI)'] + R(lambda b: auc_cell(v, b + ['model_paired'])),
      ['Paired set: Sokolow-Lyon AUC (95% CI)'] + R(lambda b: auc_cell(v, b + ['SL'])),
      ['Paired set: Cornell voltage AUC (95% CI)'] + R(lambda b: auc_cell(v, b + ['CV'])),
    ]
    for s in ('s42', 's1', 's2'):
        rows.append([f'CNN minus Sokolow-Lyon, seed {s[1:]} (95% CI); Holm P'] + R(lambda b: f"{v(b + ['vs_SL_' + s, 'diff'], 'd3')} ({ci3(v, b + ['vs_SL_' + s])}); {v(b + ['vs_SL_' + s, 'p_holm'], 'pv')}"))
    for s in ('s42',):
        rows.append([f'CNN minus Cornell voltage, seed {s[1:]} (95% CI); Holm P'] + R(lambda b: f"{v(b + ['vs_CV_' + s, 'diff'], 'd3')} ({ci3(v, b + ['vs_CV_' + s])}); {v(b + ['vs_CV_' + s, 'p_holm'], 'pv')}"))
    rows += [
      ['CNN sensitivity at PTB-XL threshold (paired set)'] + R(lambda b: pct_cell(v, b + ['op_model_paired'], 'sens')),
      ['CNN specificity at PTB-XL threshold (paired set)'] + R(lambda b: pct_cell(v, b + ['op_model_paired'], 'spec')),
      ['Sokolow-Lyon \u22653.5 mV sensitivity'] + R(lambda b: pct_cell(v, b + ['op_SL'], 'sens')),
      ['Sokolow-Lyon \u22653.5 mV specificity'] + R(lambda b: pct_cell(v, b + ['op_SL'], 'spec')),
      ['Exact McNemar P, sensitivity / specificity (CNN vs Sokolow-Lyon; unadjusted)'] + R(lambda b: f"{v(b + ['mcnemar_sens_p'], 'pv')} / {v(b + ['mcnemar_spec_p'], 'pv')}"),
      ['Calibration slope / calibration-in-the-large, as trained'] + R(lambda b: f"{v(b + ['cal_raw', 'slope'], 'd2')} / {v(b + ['cal_raw', 'citl'], 'd2')}"),
      ['Calibration slope / calibration-in-the-large, PTB-XL Platt'] + R(lambda b: f"{v(b + ['cal_platt', 'slope'], 'd2')} / {v(b + ['cal_platt', 'citl'], 'd2')}"),
      ['Brier score as trained (prevalence-only reference)'] + R(lambda b: f"{v(b + ['cal_raw', 'brier'], 'd3')} ({v(b + ['cal_raw', 'brier_null'], 'd3')})"),
      ['Sensitivity analysis: AUC excluding flat-lead and short records (ECGs; LVH)'] + R(lambda b: f"{v(b + ['sens_clean', 'model', 'auc'], 'd3')} ({v(b + ['sens_clean', 'n'], 'int')}; {v(b + ['sens_clean', 'n_lvh'], 'int')})"),
      ['Sensitivity analysis: CNN minus Sokolow-Lyon (95% CI)'] + R(lambda b: f"{v(b + ['sens_clean', 'vs_SL', 'diff'], 'd3')} ({ci3(v, b + ['sens_clean', 'vs_SL'])})"),
      ['Sokolow-Lyon voltage, mV, median (IQR): no LVH'] + R(lambda b: f"{v(b + ['SL_nonLVH_median_iqr', 0], 'd2')} ({v(b + ['SL_nonLVH_median_iqr', 1], 'd2')}{DASH}{v(b + ['SL_nonLVH_median_iqr', 2], 'd2')})"),
      ['Sokolow-Lyon voltage, mV, median (IQR): LVH'] + R(lambda b: f"{v(b + ['SL_LVH_median_iqr', 0], 'd2')} ({v(b + ['SL_LVH_median_iqr', 1], 'd2')}{DASH}{v(b + ['SL_LVH_median_iqr', 2], 'd2')})"),
      ['Mean predicted probability: LVH / no LVH'] + R(lambda b: f"{v(b + ['mean_prob_LVH'], 'd2')} / {v(b + ['mean_prob_nonLVH'], 'd2')}"),
    ]
    LS = S.get('ext_label_sens', {})
    def Lc(f):
        out = []
        for k, _ in cs:
            try: out.append(f(['ext_label_sens', k], LS[k]))
            except (KeyError, TypeError): out.append('\u2014')
        return out
    def aucd(b, key):
        return f"{v(b + [key, 'vs_SL', 'auc1'], 'd3')} vs {v(b + [key, 'vs_SL', 'auc2'], 'd3')}; difference {v(b + [key, 'vs_SL', 'diff'], 'd3')} ({ci3(v, b + [key, 'vs_SL'])}); P {v(b + [key, 'vs_SL', 'p'], 'pv')}"
    rows += [
      [f"Label sensitivity: ECGs coded left ventricular high voltage (SNOMED {fx('55827005', 'SNOMED CT code')}), n (of which also LVH-coded)"] + Lc(lambda b, d: f"{v(b + ['n_lvhv'], 'int')} ({v(b + ['n_lvhv_with_lvh'], 'int')})"),
      [f"Label sensitivity: ECGs coded ventricular hypertrophy (SNOMED {fx('266249003', 'SNOMED CT code')}) without the LVH code, n"] + Lc(lambda b, d: v(b + ['n_vh_without_lvh'], 'int')),
      ['Label sensitivity: high-voltage-coded ECGs without the LVH code flagged by the CNN, n of n (%)'] + Lc(lambda b, d: f"{v(b + ['flag_lvhv', 'k'], 'int')} of {v(b + ['flag_lvhv', 'n'], 'int')} ({v(b + ['flag_lvhv', 'rate'], 'pct')})"),
      ['Label sensitivity: share of the CNN false positives that carry the high-voltage code'] + Lc(lambda b, d: f"{v(b + ['fp_share_lvhv'], 'pct')} of {v(b + ['n_fp'], 'int')}"),
      ['Label sensitivity: ECGs with the secondary code excluded; CNN vs Sokolow-Lyon AUC'] + [x for x in Lc(lambda b, d: aucd(b, 'excl_lvhv' if 'excl_lvhv' in d else 'excl_vh'))],
      ['Label sensitivity: high-voltage-coded ECGs counted as LVH; CNN vs Sokolow-Lyon AUC'] + Lc(lambda b, d: aucd(b, 'lvhv_as_lvh') if 'lvhv_as_lvh' in d else (_ for _ in ()).throw(KeyError('x'))),
    ]
    ng = ['external', 'ningbo', 'by_sex']
    rows.append(['CNN AUC in men / women (Ningbo)', f"{auc_cell(v, ng + ['Male', 'model'])} / {auc_cell(v, ng + ['Female', 'model'])}", '', ''])
    note = ("Frozen seed-42 model and PTB-XL validation threshold; no retraining or local recalibration. Eligibility, applied by the analysis code to every released record: a readable header and signal, 500 Hz sampling, 12 leads in standard order and at least 1 second of signal. "
            "AUC 95% CIs and comparisons by DeLong's method; proportions with Wilson 95% CIs; exact McNemar P values (unadjusted) for paired sensitivity and specificity. The external releases contain no patient identifiers, so ECGs are treated as independent. "
            'The Chapman-Shaoxing cohort has too few LVH ECGs for precise comparison and is reported only here. In the label-sensitivity rows, ECGs carrying a related code without the LVH code were excluded (left ventricular high voltage in Ningbo and Chapman-Shaoxing; ventricular hypertrophy in Georgia) or, where applicable, counted as LVH; P values are unadjusted DeLong tests of the seed-42 model against Sokolow-Lyon voltage. Holm adjustment over the two comparisons (Sokolow-Lyon and Cornell voltage) within each cohort and seed.')
    return 'Supplementary Table S13. External validation: all three cohorts, all three training runs, and sensitivity analyses.', h, rows, note

def s11(v, S, fx=_id):
    h = ['Comparator', 'Run 1 (seed 42)', 'Run 2 (seed 1)', 'Run 3 (seed 2)']
    rows = [['Standardized-input CNN, test AUC (95% CI)'] + [auc_cell(v, ['runs', f'folds_zlead_s{s}']) for s in ('42', '1', '2')]]
    for k in CRIT_ORDER:
        rows.append([f'Minus {k} (comparator AUC {v(["criteria", "s42", k, "crit_auc", "auc"], "d3")})'] +
                    [f"{v(['criteria_zlead', s, k, 'diff'], 'sd3')} ({ci3(v, ['criteria_zlead', s, k])}); Holm P = {v(['criteria_zlead', s, k, 'p_holm'], 'pvcl')}" for s in ('s42', 's1', 's2')])
    Z = S['criteria_zlead']
    worst = max(((Z[sd][k]['p_holm'], sd, k) for sd in Z for k in Z[sd] if k != 'Sokolow-Lyon, in-house'))
    note = ('Per-lead standardized CNN minus each conventional comparator, PTB-XL test fold. Patient-cluster bootstrap 95% CIs (2,000 resamples of the 1,904 test-fold patients with all their ECGs; percentile intervals); Wald P from the bootstrap standard error, Holm adjustment across the eight comparisons within each run. '
            'The standardized model\'s difference from in-house Sokolow-Lyon voltage is not significant in any run, in contrast to the millivolt model (Supplementary Table S3). '
            f"Among its other seven comparisons the largest Holm-adjusted P is {v(['criteria_zlead', worst[1], worst[2], 'p_holm'], 'pvcl')} (run with seed {worst[1][1:]}, versus the {worst[2]})." )
    return 'Supplementary Table S14. Standardized-input development model versus the eight conventional methods.', h, rows, note

def s12(v, S, fx=_id):
    h = ['Condition', 'Type', 'Test AUC', 'Change from unoccluded AUC']
    rows = []
    for k, d in S['occlusion']['conditions'].items():
        rows.append([k, d['kind'], v(['occlusion', 'conditions', k, 'auc'], 'd3'), v(['occlusion', 'conditions', k, 'delta_auc'], 'sd3')])
    note = (f"PTB-XL test fold, seed-42 millivolt model, unoccluded AUC {v(['occlusion', 'baseline_auc'], 'd3')}. Occluded samples set to 0 mV after per-lead mean removal; time windows aligned to detected QRS complexes "
            f"(median {v(['occlusion', 'median_beats'], 'd0')} beats per ECG). Descriptive: occlusion shows what the trained network is sensitive to, not what causes the label.")
    return 'Supplementary Table S15. Occlusion and amplitude-perturbation analysis of the millivolt model.', h, rows, note



def _p2(v, b, k): return f"{v(b + [k], 'pct2')} ({v(b + [k + '_ci', 0], 'pct20')}{DASH}{v(b + [k + '_ci', 1], 'pct20')})"

def _cl(v, b): return f"{v(b + ['diff'], 'd3')} ({ci3(v, b)})"

def s13(v, S, fx=_id):
    A = ['add', 'selection']
    cfg = [('raw_mv', 'Calibrated millivolts'), ('zlead_amp', 'Per-lead standardized plus per-lead amplitudes'), ('global', 'One scale per recording'), ('zlead', 'Per-lead standardized')]
    h = ['Input configuration', 'Validation AUC, seed 42', 'Validation AUC, seed 1', 'Validation AUC, seed 2', 'Test AUC, seed 42 (exploratory)']
    def g(sd, k, key):
        try: S['add']['selection'][sd][key][k]; return v(A + [sd, key, k], 'd3')
        except KeyError: return 'Not trained'
    rows = [[nm, g('s42', k, 'val_auc'), g('s1', k, 'val_auc'), g('s2', k, 'val_auc'), g('s42', k, 'test_auc')] for k, nm in cfg]
    rows.append(['Highest minus next validation AUC (95% CI); P'] + [f"{_cl(v, A + [sd, 'vs_runner_up'])}; {v(A + [sd, 'vs_runner_up', 'p'], 'pv')}" for sd in ('s42', 's1', 's2')] + ['\u2014'])
    note = ('Validation fold 9 and test fold 10 of PTB-XL. The configuration with the highest validation AUC is the millivolt input in every seed. Seeds 1 and 2 were trained only for millivolt and per-lead standardized input. '
            'Differences between configurations by paired DeLong tests on the validation fold. The test-fold comparison of configurations is exploratory: test results of all four configurations were known when the primary model was designated.')
    return 'Supplementary Table S1. Input configurations: validation-only selection criterion and exploratory test-fold comparison.', h, rows, note

def s14(v, S, fx=_id):
    A = ['add', 'lik']
    cols = [('any', 'Any likelihood level (primary)'), ('ge80', 'Likelihood level 80 or higher'), ('100', 'Likelihood level 100')]
    h = ['Measure'] + [nm for _, nm in cols]
    B = lambda k: A + [k, 'exclude']
    rows = [['ECGs analysed; LVH (prevalence)'] + [f"{v(B(k) + ['n'], 'int')}; {v(B(k) + ['n_pos'], 'int')} ({v(B(k) + ['prev'], 'pct')})" for k, _ in cols],
            ['Indeterminate LVH-labeled ECGs excluded, n'] + [v(B(k) + ['n_excluded'], 'int') for k, _ in cols],
            ['CNN AUC (95% CI)'] + [auc_cell(v, B(k) + ['model']) for k, _ in cols]]
    for c in CRIT_ORDER:
        rows.append([f'{c}: AUC; CNN minus method (95% CI); Holm P'] + [f"{v(B(k) + ['criteria', c, 'crit_auc', 'auc'], 'd3')}; {_cl(v, B(k) + ['criteria', c])}; {v(B(k) + ['criteria', c, 'p_holm'], 'pvcl')}" for k, _ in cols])
    note = ('PTB-XL test fold, frozen seed-42 model. LVH-positive: LVH statement at or above the SCP-ECG likelihood level shown; LVH-labeled ECGs below that level were excluded as indeterminate, and all other ECGs were negative. '
            'Patient-cluster bootstrap 95% CIs (2,000 resamples of the 1,904 test-fold patients with all their ECGs; percentile intervals); Wald P from the bootstrap standard error, Holm adjustment across the eight comparisons within each definition. The primary column reproduces Table 2.')
    return 'Supplementary Table S7. Sensitivity analyses by SCP-ECG likelihood level of the LVH statement.', h, rows, note

def s15(v, S, fx=_id):
    C = ['add', 'cluster']; O = ['add', 'one_per_patient']
    h = ['Comparator', 'All ECGs, ECG-level DeLong (reference): difference (95% CI)', 'All ECGs, patient-cluster bootstrap: difference (95% CI); Holm P', 'One random ECG per patient: difference (95% CI); Holm P', 'First ECG per patient: difference (95% CI); Holm P']
    rows = [['CNN AUC (95% CI)', auc_cell(v, ['runs', 'folds_raw_mv_s42', 'delong']), auc_cell(v, C + ['model']), auc_cell(v, O + ['random', 'model']), auc_cell(v, O + ['first', 'model'])],
            ['ECGs; LVH ECGs', f"{v(['cohort', 'test_ecgs'], 'int')}; {v(['cohort', 'test_lvh'], 'int')}", f"{v(C + ['n_ecgs'], 'int')}; {v(['cohort', 'test_lvh'], 'int')}", f"{v(O + ['random', 'n'], 'int')}; {v(O + ['random', 'n_pos'], 'int')}", f"{v(O + ['first', 'n'], 'int')}; {v(O + ['first', 'n_pos'], 'int')}"]]
    for c in CRIT_ORDER:
        rows.append([c, _cl(v, ['criteria_delong', 's42', c]), f"{_cl(v, C + ['criteria', 's42', c])}; {v(C + ['criteria', 's42', c, 'p_holm'], 'pvcl')}",
                     f"{_cl(v, O + ['random', 'criteria', c])}; {v(O + ['random', 'criteria', c, 'p_holm'], 'pv')}", f"{_cl(v, O + ['first', 'criteria', c])}; {v(O + ['first', 'criteria', c, 'p_holm'], 'pv')}"])
    op = C + ['op']
    rows.append(['CNN sensitivity / specificity at 0.766, patient-cluster 95% CI', '\u2014', f"{pct_cell(v, op, 'sens')} / {pct_cell(v, op, 'spec')}", f"{pct_cell(v, O + ['random', 'op'], 'sens')} / {pct_cell(v, O + ['random', 'op'], 'spec')}", f"{pct_cell(v, O + ['first', 'op'], 'sens')} / {pct_cell(v, O + ['first', 'op'], 'spec')}"])
    note = (f"PTB-XL test fold, seed-42 model, CNN minus comparator AUC. {v(C + ['patients_multi'], 'int')} of {v(C + ['n_patients'], 'int')} patients contributed more than one ECG (at most {v(C + ['max_ecgs_per_patient'], 'intnc')}). "
            f"Patient-cluster bootstrap: {v(C + ['B'], 'int')} resamples of patients with all their ECGs, percentile intervals, Wald P values from the bootstrap standard error (values below 1×10^−10^ are shown as a bound). One-ECG-per-patient analyses use DeLong intervals and tests, and Wilson intervals for proportions; the random draw used a fixed seed. Holm adjustment across the eight comparisons in each column.")
    return 'Supplementary Table S6. Patient clustering: patient-cluster bootstrap and one-ECG-per-patient analyses.', h, rows, note

def s16(v, S, fx=_id):
    U = ['add', 'utility']; Dd = ['add', 'dca']
    cs = [('ptbxl', 'PTB-XL test fold'), ('ningbo', 'Ningbo'), ('georgia', 'Georgia')]
    h = ['Measure'] + [nm for _, nm in cs]
    rows = [['ECGs; ECGs without LVH'] + [f"{v(U + [k, 'n'], 'int')}; {v(U + [k, 'n_nonlvh'], 'int')}" for k, _ in cs]]
    for key, nm in [('sens', 'sensitivity'), ('spec', 'specificity'), ('ppv', 'positive predictive value'), ('npv', 'negative predictive value')]:
        rows.append([f'CNN {nm} at 0.766 (95% CI)'] + [(_p2(v, U + [k, 'model'], key) if key == 'npv' else pct_cell(v, U + [k, 'model'], key)) for k, _ in cs])
    for key, nm in [('ppv', 'positive predictive value'), ('npv', 'negative predictive value')]:
        rows.append([f'Sokolow-Lyon \u22653.5 mV {nm} (95% CI)'] + [(_p2(v, U + [k, 'sl'], key) if key == 'npv' else pct_cell(v, U + [k, 'sl'], key)) for k, _ in cs])
    rows += [['CNN false positives per 1,000 ECGs (all ECGs)'] + [v(U + [k, 'fp_per_1000_total'], 'd1') for k, _ in cs],
             ['CNN false positives per 1,000 ECGs without LVH'] + [v(U + [k, 'fp_per_1000_nonlvh'], 'd1') for k, _ in cs],
             ['Sokolow-Lyon false positives per 1,000 ECGs (all ECGs)'] + [v(U + [k, 'sl_fp_per_1000_total'], 'd1') for k, _ in cs],
             ['Sokolow-Lyon false positives per 1,000 ECGs without LVH'] + [v(U + [k, 'sl_fp_per_1000_nonlvh'], 'd1') for k, _ in cs],
             ['CNN true positives per 1,000 ECGs (all ECGs)'] + [v(U + [k, 'tp_per_1000_total'], 'd1') for k, _ in cs]]
    dk = [('ptbxl', 'ptbxl'), ('ningbo', 'ningbo_split'), ('georgia', 'georgia_split')]
    rows.append(['Decision-curve evaluation set: ECGs; LVH'] + [f"{v(Dd + [d, 'n'], 'int')}; {v(Dd + [d, 'n_pos'], 'int')}" for _, d in dk])
    for pt in ('0.05', '0.1', '0.2'):
        rows.append([f"Net benefit at threshold probability {fx(str(int(round(float(pt) * 100))), 'decision-curve threshold (%)')}%: CNN / Sokolow-Lyon / refer all"] +
                    [f"{v(Dd + [d, 'summary', pt, 'model'], 'd4')} / {v(Dd + [d, 'summary', pt, 'sl35'], 'd4')} / {v(Dd + [d, 'summary', pt, 'treat_all'], 'd4')}" for _, d in dk])
    note = ('Operating characteristics at the unchanged PTB-XL validation threshold (0.766). 95% CIs: patient-cluster bootstrap for PTB-XL; Wilson, ECG level, for the external cohorts (no patient identifiers released). False positives per 1,000 ECGs use all analysed ECGs as the denominator; per 1,000 ECGs without LVH use ECGs without the LVH label. '
            'Decision curves: PTB-XL probabilities were Platt-recalibrated on fold 9 and evaluated on fold 10 (main text, Figure 4). External net benefit is exploratory (Supplementary Figure S5): a logistic recalibration was fitted on a stratified random half of each cohort (fixed seed) and net benefit was evaluated on the other half; uncalibrated external probabilities were not used.')
    return 'Supplementary Table S16. Clinical utility at the PTB-XL threshold and net benefit.', h, rows, note

def s17(v, S, fx=_id):
    A = ['add', 'agreement']
    h = ['Measure', 'Sokolow-Lyon voltage', 'Cornell voltage']
    R = lambda f: [f(A + ['SL']), f(A + ['CV'])]
    rows = [['ECGs, n'] + R(lambda b: v(b + ['n'], 'int')),
            ['Mean difference, in-house minus 12SL, mV (SD)'] + R(lambda b: f"{v(b + ['bias'], 'd3')} ({v(b + ['sd'], 'd3')})"),
            ['95% limits of agreement, mV'] + R(lambda b: f"{v(b + ['loa', 0], 'd3')} to {v(b + ['loa', 1], 'd3')}"),
            ["Lin's concordance correlation coefficient"] + R(lambda b: v(b + ['ccc'], 'd3')),
            ['Intraclass correlation, ICC(A,1)'] + R(lambda b: v(b + ['icc_a1'], 'd3')),
            ['Pearson / Spearman correlation'] + R(lambda b: f"{v(b + ['pearson'], 'd3')} / {v(b + ['spearman'], 'd3')}"),
            ['Published cut-off', fx('\u22653.5 mV', 'published Sokolow-Lyon cut-off'), fx('>2.8 mV in men, >2.0 mV in women', 'published Cornell cut-offs')],
            ['Positive by in-house / 12SL / both, n'] + R(lambda b: f"{v(b + ['pos_inhouse'], 'int')} / {v(b + ['pos_12sl'], 'int')} / {v(b + ['both_pos'], 'int')}"),
            ['Classification agreement, %'] + R(lambda b: v(b + ['agree_pct'], 'pct')),
            ["Cohen's kappa"] + R(lambda b: v(b + ['kappa'], 'd3'))]
    note = ('PTB-XL test fold. In-house: algorithm of this study applied to the raw waveforms; 12SL: GE Marquette 12SL measurements released in PTB-XL+. Cornell voltage without sex adjustment, classified at the sex-specific cut-offs. '
            'These statistics describe agreement between two automated measurement systems, not accuracy against manual measurement.')
    return 'Supplementary Table S8. Agreement between in-house and GE 12SL measurement of Sokolow-Lyon and Cornell voltage.', h, rows, note

SUPP = [s13, s1, s2, s3, s4, s15, s14, s17, s5, s8, s6, s9, s10, s11, s12, s16, s7]  # ordered by first citation; function names keep their original index
