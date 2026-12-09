import os
import sys, json, numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import OUT
name, A, B = sys.argv[1:4]
J = json.load(open(f'{OUT}/cam_{name}.json'))
ra = {(str(r['img']), r['cls']): r for r in J[A]}; rb = {(str(r['img']), r['cls']): r for r in J[B]}
keys = sorted(set(ra) & set(rb))
out = {'n_pairs': len(keys)}
def summ(R, ks):
    e = np.array([R[k]['Ein'] for k in ks]); eo = np.array([R[k]['Eother'] for k in ks]); h = np.array([R[k]['hit'] for k in ks])
    lv = np.array([[R[k]['levels'].get(str(j), R[k]['levels'].get(j, 0.0)) if isinstance(R[k]['levels'], dict) else 0 for j in range(4)] for k in ks], float)
    share = lv / np.maximum(lv.sum(1, keepdims=True), 1e-12)
    return dict(Ein=float(e.mean()), Ein_sd=float(e.std(ddof=1)), Eother=float(eo.mean()), Ebg=float(1 - e.mean() - eo.mean()), hit=float(h.mean()),
                share=share.mean(0).tolist()), e, h
for grp, sel in [('all', keys), ('small', [k for k in keys if ra[k]['med_side'] < 32]), ('tiny', [k for k in keys if ra[k]['med_side'] < 16])]:
    if len(sel) < 3:
        continue
    sa, ea, ha = summ(ra, sel); sb, eb, hb = summ(rb, sel)
    w = stats.wilcoxon(eb, ea)
    n01 = int(((hb == 1) & (ha == 0)).sum()); n10 = int(((hb == 0) & (ha == 1)).sum())
    pm = stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1
    out[grp] = {'n': len(sel), A: sa, B: sb, 'p_wil_Ein': float(w.pvalue), 'hit_n01': n01, 'hit_n10': n10, 'p_mcn_hit': float(pm),
                'area': float(np.mean([ra[k]['area'] for k in sel]))}
json.dump(out, open(f'{OUT}/cam_{name}_stats.json', 'w'), indent=1)
for g in ['all', 'small', 'tiny']:
    if g in out:
        o = out[g]
        print(g, o['n'], 'area %.3f' % o['area'], A, {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in o[A].items()})
        print('   ', B, {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in o[B].items()}, 'pW=%.3g' % o['p_wil_Ein'], 'hits', o['hit_n01'], o['hit_n10'], 'p=%.3g' % o['p_mcn_hit'])
