"""Table definitions. Every cell is produced from results/stats_v5.json through the formatter v(path, fmt), so the
same code writes the CSV tables (scripts/05_tables.py) and the manuscript tables (with each cell logged to the ledger)."""
DASH = '\u2013'; MINUS = '\u2212'
CRIT_ORDER = ['Sokolow-Lyon, in-house', 'Cornell voltage, in-house', 'Sokolow-Lyon, 12SL', 'Cornell voltage, 12SL', 'Cornell product, 12SL',
              'Peguero-Lo Presti, 12SL', 'Romhilt-Estes points, 12SL', 'GE 12SL LVH statement']
CUTOFF = {'Sokolow-Lyon, in-house': 'SV1 + max(RV5, RV6) \u22653.5 mV', 'Cornell voltage, in-house': 'RaVL + SV3 >2.8 mV (men), >2.0 mV (women)',
          'Sokolow-Lyon, 12SL': '\u22653.5 mV', 'Cornell voltage, 12SL': '>2.8 mV (men), >2.0 mV (women)', 'Cornell product, 12SL': '\u22652,440 mm\u00b7ms',
          'Peguero-Lo Presti, 12SL': '\u22652.8 mV (men), \u22652.3 mV (women)', 'Romhilt-Estes points, 12SL': '\u22655 points', 'GE 12SL LVH statement': 'LVH statement issued'}
def ci3(v, base, lo='lo', hi='hi', fmt='d3'):
    a = v(base + [lo], fmt); b = v(base + [hi], fmt)
    return f'{a} to {b}' if (a.startswith(MINUS) or b.startswith(MINUS)) else f'{a}{DASH}{b}'
def auc_cell(v, base): return f"{v(base + ['auc'], 'd3')} ({ci3(v, base)})"
def pct_cell(v, base, k):
    return f"{v(base + [k], 'pct')} ({v(base + [k + '_ci', 0], 'pct0')}{DASH}{v(base + [k + '_ci', 1], 'pct0')})"
def kn(v, a, b): return f"{v(a, 'int')}/{v(b, 'int')}"

def table1(v, S):
    cols = [('train', 'PTB-XL training (folds 1\u20138)'), ('val', 'PTB-XL validation (fold 9)'), ('test', 'PTB-XL test (fold 10)')]
    ext = [(k, nm) for k, nm in [('ningbo', 'Ningbo'), ('georgia', 'Georgia')] if k in S['external']]
    header = ['Characteristic'] + [c[1] for c in cols] + [nm for _, nm in ext]
    rows = []
    rows.append(['ECGs, n'] + [v(['demographics', c, 'n'], 'int') for c, _ in cols] + [v(['external', k, 'demo', 'n'], 'int') for k, _ in ext])
    rows.append(['Patients, n'] + [v(['demographics', c, 'patients'], 'int') for c, _ in cols] + ['not available'] * len(ext))
    rows.append(['LVH label, n (%)'] + [f"{v(['demographics', c, 'lvh'], 'int')} ({v(['demographics', c, 'lvh_pct'], 'pct0')})" for c, _ in cols]
                + [f"{v(['external', k, 'demo', 'lvh'], 'int')} ({v(['external', k, 'demo', 'lvh_pct'], 'pct0')})" for k, _ in ext])
    rows.append(['Female, n (%)'] + [f"{v(['demographics', c, 'female'], 'int')} ({v(['demographics', c, 'female_pct'], 'pct0')})" for c, _ in cols]
                + [f"{v(['external', k, 'demo', 'female'], 'int')} ({v(['external', k, 'demo', 'female_pct'], 'pct0')})" for k, _ in ext])
    rows.append(['Age, years, median (IQR)'] + [f"{v(['demographics', c, 'age_median'], 'd0')} ({v(['demographics', c, 'age_q1'], 'd0')}{DASH}{v(['demographics', c, 'age_q3'], 'd0')})" for c, _ in cols]
                + [f"{v(['external', k, 'demo', 'age_median'], 'd0')} ({v(['external', k, 'demo', 'age_q1'], 'd0')}{DASH}{v(['external', k, 'demo', 'age_q3'], 'd0')})" for k, _ in ext])
    rows.append(['Label source'] + ['PTB-XL SCP-ECG statement "LVH"'] * 3 + ['SNOMED CT 164873001'] * len(ext))
    note = ('PTB-XL folds are patient-disjoint. Ages above 89 years are coded as 300 in PTB-XL and were excluded from the age summary '
            f"({v(['demographics', 'test', 'age_over89'], 'int')} test ECGs). External cohorts provide no patient identifiers; the Ningbo column describes all readable records, and comparisons with voltage criteria use the {v(['external','ningbo','n_paired'],'int')} with a valid voltage measurement and known sex (Table 3). IQR, interquartile range.")
    return 'Table 1. Characteristics of the development, test and external cohorts.', header, rows, note

def table2(v, S):
    header = ['Method (measurement source)', 'AUC (95% CI)', 'AUC difference, CNN minus method (95% CI)', 'Holm-adjusted P', 'Published cut-off', 'Sensitivity at cut-off', 'Specificity at cut-off']
    m = ['runs', 'folds_raw_mv_s42']
    CLU = ['add', 'cluster']
    rows = [['CNN, millivolt input', auc_cell(v, CLU + ['model']), '\u2014', '\u2014', f"validation-selected ({v(['threshold', 'value'], 'd3')})",
             pct_cell(v, CLU + ['op'], 'sens'), pct_cell(v, CLU + ['op'], 'spec')]]
    for k in CRIT_ORDER:
        b = CLU + ['criteria', 's42', k]
        rows.append([k, auc_cell(v, b + ['crit_auc']), f"{v(b + ['diff'], 'd3')} ({ci3(v, b)})", v(b + ['p_holm'], 'pvcl'), CUTOFF[k],
                     pct_cell(v, ['op_criteria', k], 'sens'), pct_cell(v, ['op_criteria', k], 'spec')])
    note = (f"PTB-XL test fold (n={v(['cohort', 'test_ecgs'], 'int')}; {v(['cohort', 'test_lvh'], 'int')} LVH). CNN, seed-42 model. AUC and AUC-difference 95% CIs from a patient-cluster bootstrap ({v(CLU + ['B'], 'int')} resamples of {v(CLU + ['n_patients'], 'int')} patients; percentile intervals), with P values from a Wald test on the bootstrap standard error (values below 1×10^−10^ are shown as a bound); "
            "Holm adjustment across the eight comparisons. CNN sensitivity and specificity with patient-cluster bootstrap 95% CIs; comparator sensitivity and specificity with Wilson 95% CIs. 12SL, GE Marquette 12SL measurements released in PTB-XL+. "
            "Continuous scores: sex-adjusted Cornell voltage (+0.8 mV in women), Cornell product with the +0.6 mV female adjustment, sex-adjusted Peguero-Lo Presti (+0.5 mV in women), "
            "Romhilt-Estes points (approximate; see Supplementary Table S2), and a 5-level grade of the 12SL LVH statement.")
    return 'Table 2. Discrimination of report-labeled LVH on the PTB-XL test fold: CNN versus eight conventional methods measured on the same ECGs.', header, rows, note

def table3(v, S):
    ext = [(k, nm) for k, nm in [('ningbo', 'Ningbo'), ('georgia', 'Georgia')] if k in S['external']]
    header = ['Measure'] + [nm for _, nm in ext]
    R_ = lambda f: [f(['external', k]) for k, _ in ext]
    rows = [
      ['ECGs analysed (LVH, prevalence)'] + R_(lambda b: f"{v(b + ['n_paired'], 'int')} ({v(b + ['n_paired_lvh'], 'int')}, {v(b + ['n_paired_lvh_pct'], 'pct')})"),
      ['CNN AUC (95% CI)'] + R_(lambda b: auc_cell(v, b + ['model_paired'])),
      ['Sokolow-Lyon AUC (95% CI)'] + R_(lambda b: auc_cell(v, b + ['SL'])),
      ['Cornell voltage AUC (95% CI)'] + R_(lambda b: auc_cell(v, b + ['CV'])),
      ['CNN minus Sokolow-Lyon (95% CI); Holm P'] + R_(lambda b: f"{v(b + ['vs_SL_s42', 'diff'], 'd3')} ({ci3(v, b + ['vs_SL_s42'])}); {v(b + ['vs_SL_s42', 'p_holm'], 'p')}"),
      ['CNN minus Cornell voltage (95% CI); Holm P'] + R_(lambda b: f"{v(b + ['vs_CV_s42', 'diff'], 'd3')} ({ci3(v, b + ['vs_CV_s42'])}); {v(b + ['vs_CV_s42', 'p_holm'], 'p')}"),
      ['CNN sensitivity at PTB-XL threshold'] + R_(lambda b: pct_cell(v, b + ['op_model_paired'], 'sens')),
      ['CNN specificity at PTB-XL threshold'] + R_(lambda b: pct_cell(v, b + ['op_model_paired'], 'spec')),
      ['Sokolow-Lyon \u22653.5 mV sensitivity'] + R_(lambda b: pct_cell(v, b + ['op_SL'], 'sens')),
      ['Sokolow-Lyon \u22653.5 mV specificity'] + R_(lambda b: pct_cell(v, b + ['op_SL'], 'spec')),
      ['CNN positive predictive value'] + [pct_cell(v, ['add', 'utility', k, 'model'], 'ppv') for k, _ in ext],
      ['CNN negative predictive value'] + [f"{v(['add', 'utility', k, 'model', 'npv'], 'pct2')} ({v(['add', 'utility', k, 'model', 'npv_ci', 0], 'pct20')}\u2013{v(['add', 'utility', k, 'model', 'npv_ci', 1], 'pct20')})" for k, _ in ext],
      ['Sokolow-Lyon \u22653.5 mV positive predictive value'] + [pct_cell(v, ['add', 'utility', k, 'sl'], 'ppv') for k, _ in ext],
      ['CNN false positives per 1,000 ECGs (all ECGs)'] + [v(['add', 'utility', k, 'fp_per_1000_total'], 'd1') for k, _ in ext],
      ['CNN false positives per 1,000 ECGs without LVH'] + [v(['add', 'utility', k, 'fp_per_1000_nonlvh'], 'd1') for k, _ in ext],
      ['Sokolow-Lyon false positives per 1,000 ECGs (all ECGs)'] + [v(['add', 'utility', k, 'sl_fp_per_1000_total'], 'd1') for k, _ in ext],
      ['Sokolow-Lyon false positives per 1,000 ECGs without LVH'] + [v(['add', 'utility', k, 'sl_fp_per_1000_nonlvh'], 'd1') for k, _ in ext],
      ['CNN minus Sokolow-Lyon, high-voltage-coded ECGs excluded (95% CI)'] + [(f"{v(['ext_label_sens', k, 'excl_lvhv', 'vs_SL', 'diff'], 'd3')} ({ci3(v, ['ext_label_sens', k, 'excl_lvhv', 'vs_SL'])})" if k == 'ningbo' else 'Not applicable') for k, _ in ext],
      ['CNN minus Sokolow-Lyon, high-voltage-coded ECGs counted as LVH (95% CI)'] + [(f"{v(['ext_label_sens', k, 'lvhv_as_lvh', 'vs_SL', 'diff'], 'd3')} ({ci3(v, ['ext_label_sens', k, 'lvhv_as_lvh', 'vs_SL'])})" if k == 'ningbo' else 'Not applicable') for k, _ in ext],
      ['Calibration slope, as trained'] + R_(lambda b: v(b + ['cal_raw', 'slope'], 'd2')),
      ['Calibration-in-the-large, as trained'] + R_(lambda b: v(b + ['cal_raw', 'citl'], 'd2')),
    ]
    note = ('Frozen seed-42 model and PTB-XL validation threshold, with no local recalibration. Analyses use ECGs with both a CNN output and a valid in-house voltage measurement and known sex. '
            f"AUC comparisons by DeLong, Holm-adjusted over the two comparisons within each cohort; proportions with Wilson 95% CIs. Patient identifiers are not available, so ECGs are treated as independent. False positives are given per 1,000 analysed ECGs and per 1,000 analysed ECGs without LVH. High-voltage-coded ECGs: Ningbo ECGs carrying SNOMED CT 55827005 (left ventricular high voltage) without the LVH code ({v(['add', 'ningbo_lvhv_and_lvh', 'n_lvhv_only'], 'int')}); Georgia uses no such code. Calibration was assessed on all readable records ({v(['external','ningbo','n_eligible'],'int')} in Ningbo; {v(['external','georgia','n_eligible'],'int')} in Georgia).")
    return 'Table 3. External validation in the Ningbo and Georgia cohorts.', header, rows, note
