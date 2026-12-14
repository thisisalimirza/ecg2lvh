"""Writes every table as CSV (tables/): Tables 1-3 of the manuscript and Supplementary Tables S1-S17.
Each cell is produced from results/stats_v5.json by the same table definitions that build the Word documents."""
import os, sys, csv, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import tables as T, supp_tables as ST
RES = os.environ.get('LVH_RESULTS', os.path.join(HERE, '..', 'results')); OUT = os.path.join(HERE, '..', 'tables'); os.makedirs(OUT, exist_ok=True)
S = json.load(open(os.path.join(RES, 'stats_v5.json')))
_aux = os.path.join(RES, 'external_label_sensitivity.json')
if os.path.exists(_aux): S['ext_label_sens'] = json.load(open(_aux))
_add = os.path.join(RES, 'additional_analyses.json')
if os.path.exists(_add): S['add'] = json.load(open(_add))
MINUS = '\u2212'
def v(path, fmt):
    x = S
    for k in path: x = x[k]
    f = {'d0': '{:.0f}', 'd1': '{:.1f}', 'd2': '{:.2f}', 'd3': '{:.3f}', 'd4': '{:.4f}'}
    if fmt in f: s = f[fmt].format(x); return MINUS + s[1:] if s.startswith('-') else s
    if fmt == 'sd3': return (MINUS if x < 0 else '+') + f'{abs(x):.3f}'
    if fmt == 'pp1': s = f'{100 * x:.1f}'; return MINUS + s[1:] if s.startswith('-') else s
    if fmt == 'pct': return f'{100 * x:.1f}%'
    if fmt == 'pct0': return f'{100 * x:.1f}'
    if fmt == 'pct2': return f'{100 * x:.2f}%'
    if fmt == 'pct20': return f'{100 * x:.2f}'
    if fmt == 'int': return f'{int(x):,}'
    if fmt == 'intnc': return f'{int(x)}'
    if fmt == 'pv':
        if x >= 0.995: return '>0.99'
        if x < 0.001:
            import re; return re.sub(r'e-0?(\d+)', lambda m: '\u00d710^' + MINUS + m.group(1), f'{x:.1e}')
        return f'{x:.3f}'
    if fmt in ('pvcl', 'pcl'):
        return '<1×10^' + MINUS + '10' if x < 1e-10 else v(path, 'pv')   # cluster-bootstrap P values below 1e-10 are shown as a bound
    if fmt == 'p':
        return 'P>0.99' if x >= 0.995 else 'P=' + v(path, 'pv')
    raise ValueError(fmt)
for name, fn in [('Table1', T.table1), ('Table2', T.table2), ('Table3', T.table3)] + [(f'TableS{i}', f) for i, f in enumerate(ST.SUPP, 1)]:
    cap, hdr, rows, note = fn(v, S)
    with open(os.path.join(OUT, name + '.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow([cap]); w.writerow(hdr); w.writerows(rows); w.writerow([note])
    print(name, len(rows), 'rows')
