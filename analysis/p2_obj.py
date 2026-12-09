"""Object-level analysis with cross-fitted operating points (2-fold over test images).
Each model's confidence threshold maximizes its F1 at IoU 0.5 on the other fold."""
import os
import sys, json, numpy as np, pandas as pd, pingouin as pg
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from config import DATA, OUT, weights

ds = sys.argv[1]  # visdrone | aitod
dkey = {'visdrone': 'visdrone', 'aitod': 'aitod_subset'}[ds]  # AI-TOD: 1,500-image test subset
M = {'B': [f'{ds}__baseline_s{i}' for i in range(3)], 'P2': [f'{ds}__p2_s{i}' for i in range(3)],
     'T': [f'{ds}__tdw_s{i}' for i in range(3)]}
ids, gt, wh, fn = load_gt(dkey)
rng = np.random.default_rng(0)
fold = rng.integers(0, 2, len(ids))
grid = np.round(np.arange(0.05, 0.551, 0.05), 3)
side = np.concatenate([np.sqrt((gt[i][1][:, 2] - gt[i][1][:, 0]) * (gt[i][1][:, 3] - gt[i][1][:, 1])) for i in ids])
grp = np.digitize(side, [8, 16, 32])
out = {'grid': grid.tolist(), 'thr': {}, 'tau025': {}}
oc = {}
for k, ts in M.items():
    for t in ts:
        pred = load_pred(t)
        f1 = np.zeros((2, len(grid)))
        res = {}
        for j, tau in enumerate(grid):
            r = object_outcomes(ids, gt, pred, tau); res[tau] = r
            for f in range(2):
                m = fold == f
                tp, fp, fnn = r['tp'][m].sum(), r['fp'][m].sum(), r['fn'][m].sum()
                f1[f, j] = 2 * tp / (2 * tp + fp + fnn)
        th = [grid[f1[1].argmax()], grid[f1[0].argmax()]]  # threshold for fold 0 from fold 1, and vice versa
        out['thr'][t] = [float(x) for x in th]
        # assemble cross-fitted outcomes per object/image
        r0, r1 = res[th[0]], res[th[1]]
        objfold = fold[r0['img']]
        o = np.where(objfold == 0, r0['o'], r1['o'])
        tp = np.where(fold == 0, r0['tp'], r1['tp']); fp = np.where(fold == 0, r0['fp'], r1['fp']); fnn = np.where(fold == 0, r0['fn'], r1['fn'])
        fpb = np.where(fold == 0, r0['fp_bg'], r1['fp_bg']); fpl = np.where(fold == 0, r0['fp_loc'], r1['fp_loc'])
        oc[t] = dict(o=o, img=r0['img'], tp=tp, fp=fp, fn=fnn, fp_bg=fpb, fp_loc=fpl)
        out['tau025'][t] = {'recall': float((res[0.25]['o'] == 0).mean()), 'fp': int(res[0.25]['fp'].sum())}
        print(t, th, flush=True)
img = oc[M['T'][0]]['img']
out['outcomes'] = {t: {'correct': int((o['o'] == 0).sum()), 'wrong': int((o['o'] == 1).sum()), 'missed': int((o['o'] == 2).sum()),
                       'fp': int(o['fp'].sum()), 'fp_bg': int(o['fp_bg'].sum()), 'fp_loc': int(o['fp_loc'].sum()),
                       'P': float(o['tp'].sum() / (o['tp'].sum() + o['fp'].sum())), 'R': float(o['tp'].sum() / (o['tp'].sum() + o['fn'].sum())),
                       'recall_grp': [float((o['o'][grp == s] == 0).mean()) if (grp == s).any() else -1 for s in range(4)]} for t, o in oc.items()}
out['mcn'] = {}
for s in range(3):
    for a, c in [(M['T'][s], M['B'][s]), (M['T'][s], M['P2'][s]), (M['P2'][s], M['B'][s])]:
        res = {'all': mcnemar_all(oc[a]['o'] == 0, oc[c]['o'] == 0, img)}
        for g, nm in enumerate(['vt', 't', 's', 'm']):
            if (grp == g).sum() > 0:
                res[nm] = mcnemar_all(oc[a]['o'] == 0, oc[c]['o'] == 0, img, grp == g)
        out['mcn'][f'{a}|{c}'] = res
        print(a, c, res['all']['n01'], res['all']['n10'], '%.3g' % res['all']['p_durk'], flush=True)
F1 = {k: np.mean([2 * oc[t]['tp'] / np.maximum(2 * oc[t]['tp'] + oc[t]['fp'] + oc[t]['fn'], 1) for t in ts], 0) for k, ts in M.items()}
has = np.array([len(gt[i][0]) > 0 for i in ids])
df = pd.DataFrame({k: v[has] * 100 for k, v in F1.items()}).reset_index().melt(id_vars='index', var_name='model', value_name='y')
a = pg.rm_anova(data=df, dv='y', within='model', subject='index', correction=True, detailed=True)
fr = pg.friedman(data=df, dv='y', within='model', subject='index')
post = pg.pairwise_tests(data=df, dv='y', within='model', subject='index', parametric=False, padjust='holm')
pcol = [c for c in a.columns if 'GG' in c and 'corr' in c]; ss = a['SS']
out['f1_test'] = {'n': int(has.sum()), 'F': float(a.iloc[0]['F']), 'df1': int(a.iloc[0]['DF']), 'df2': int(a.iloc[1]['DF']),
                  'p_gg': float(a.iloc[0][pcol[0]]) if pcol else float('nan'), 'np2': float(ss.iloc[0] / (ss.iloc[0] + ss.iloc[1])),
                  'Q': float(fr['Q'].iloc[0]), 'p_fr': float(fr.filter(like='p').iloc[0, -1]), 'W': float(fr['W'].iloc[0]),
                  'means': {k: float(v[has].mean() * 100) for k, v in F1.items()}, 'post_w': post.to_dict('records')}
json.dump(out, open(f'{OUT}/p2_{ds}_obj.json', 'w'), indent=1, default=float)
print('done')
