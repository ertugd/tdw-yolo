"""Paper 2 (TDW-YOLO): VisDrone test-dev and AI-TOD subset. Seed x image bootstrap, clustered McNemar by size,
AI-TOD size-range AP with pycocotools, error analysis, per-class AP, per-image F1 tests."""
import sys, json, pickle, io, contextlib, numpy as np, pandas as pd, pingouin as pg
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from config import DATA, OUT, weights
from faster_coco_eval import COCO, COCOeval_faster as COCOeval

ds = sys.argv[1]  # visdrone | aitod
dkey = {'visdrone': 'visdrone', 'aitod': 'aitod_subset'}[ds]  # AI-TOD: 1,500-image test subset
NCL = {'visdrone': 10, 'aitod': 8}[ds]
M = {'B': [f'{ds}__baseline_s{i}' for i in range(3)],
     'P2': [f'{ds}__p2_s{i}' for i in range(3)],
     'T': [f'{ds}__tdw_s{i}' for i in range(3)]}
ids, gt, wh, fn = load_gt(dkey)
G = gt_counts(ids, gt, NCL)
out = {'n_img': len(ids), 'n_obj': int(G.sum()), 'cls_count': G.sum(0).tolist()}
eng, apc, preds = {}, {}, {}
for k, tags in M.items():
    for t in tags:
        preds[t] = load_pred(t)
        eng[t] = APEngine(build_dets(ids, gt, preds[t]), G)
        apc[t] = eng[t].ap()
        print(t, maps(apc[t]), flush=True)
out['map_run'] = {t: maps(apc[t]) for t in apc}
pt = {k: np.mean([maps(apc[t]) for t in M[k]], 0) for k in M}
out['point'] = {k: pt[k].tolist() for k in M}
out['point_sd'] = {k: np.std([maps(apc[t]) for t in M[k]], 0, ddof=1).tolist() for k in M}

# object size statistics (sqrt area, original pixels)
side = np.concatenate([np.sqrt((gt[i][1][:, 2] - gt[i][1][:, 0]) * (gt[i][1][:, 3] - gt[i][1][:, 1])) for i in ids])
out['side_median'] = float(np.median(side)); out['side_mean'] = float(side.mean())
edges = [0, 8, 16, 32, 1e9]
grp = np.digitize(side, edges[1:-1])
out['n_grp'] = np.bincount(grp, minlength=4).tolist()
out['frac_coco_small'] = float((side < 32).mean())

# ---------- two-level bootstrap ----------
rng = np.random.default_rng(0)
B = 1000; n = len(ids)
import os
cachef = f'{OUT}/p2_{ds}_boot.npy'
boot = {k: np.zeros((B, 2)) for k in M}
for b in (range(B) if not os.path.exists(cachef) else []):
    w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    for k in M:
        t = M[k][rng.integers(3)]
        boot[k][b] = maps(eng[t].ap(w))
    if b % 100 == 0:
        print('boot', b, flush=True)
if os.path.exists(cachef):
    arr = np.load(cachef); boot = {k: arr[j] for j, k in enumerate(M)}
else:
    np.save(cachef, np.stack([boot[k] for k in M]))
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
out['boot2'] = {k: {'ci50': ci(boot[k][:, 0]), 'ci': ci(boot[k][:, 1])} for k in M}
out['boot2_diff'] = {}
for a, c in [('T', 'B'), ('T', 'P2'), ('P2', 'B')]:
    d = boot[a] - boot[c]
    out['boot2_diff'][f'{a}-{c}'] = {'d50': float(pt[a][0] - pt[c][0]), 'ci50': ci(d[:, 0]), 'p50': float((d[:, 0] <= 0).mean()),
                                     'd': float(pt[a][1] - pt[c][1]), 'ci': ci(d[:, 1]), 'p': float((d[:, 1] <= 0).mean())}

# ---------- size-range AP with pycocotools (AI-TOD ranges and COCO ranges) ----------
imgid = {i: n + 1 for n, i in enumerate(ids)}
images = [{'id': imgid[i], 'width': wh[i][0], 'height': wh[i][1], 'file_name': fn[i]} for i in ids]
anns = []
for i in ids:
    for c, bb in zip(*gt[i]):
        w_, h_ = bb[2] - bb[0], bb[3] - bb[1]
        anns.append({'id': len(anns) + 1, 'image_id': imgid[i], 'category_id': int(c) + 1, 'bbox': [float(bb[0]), float(bb[1]), float(w_), float(h_)],
                     'area': float(w_ * h_), 'iscrowd': 0})
cocogt = COCO()
cocogt.dataset = {'images': images, 'annotations': anns, 'categories': [{'id': c + 1, 'name': str(c)} for c in range(NCL)]}
with contextlib.redirect_stdout(io.StringIO()):
    cocogt.createIndex()
RNG = {'all': [0, 1e10], 'vt': [0, 64], 't': [64, 256], 's': [256, 1024], 'm': [1024, 1e10], 'cs': [0, 1024], 'cm': [1024, 9216], 'cl': [9216, 1e10]}


def coco_size(t):
    dets = []
    for i, p in preds[t].items():
        for x1, y1, x2, y2, s, c in p:
            dets.append({'image_id': imgid[i], 'category_id': int(c) + 1, 'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': float(s)})
    with contextlib.redirect_stdout(io.StringIO()):
        dt = cocogt.loadRes(dets)
        E = COCOeval(cocogt, dt, 'bbox')
        E.params.maxDets = [1, 100, 300]
        E.params.areaRng = list(RNG.values()); E.params.areaRngLbl = list(RNG.keys())
        E.evaluate(); E.accumulate()
    P = E.eval['precision']  # T,R,K,A,M
    Rr = E.eval['recall']  # T,K,A,M
    res = {}
    for a, lbl in enumerate(RNG):
        p = P[:, :, :, a, 2]; r = Rr[:, :, a, 2]
        res['AP_' + lbl] = float(np.mean(p[p > -1])) if (p > -1).any() else -1
        res['AR_' + lbl] = float(np.mean(r[r > -1])) if (r > -1).any() else -1
    p = P[0, :, :, 0, 2]; res['AP50'] = float(np.mean(p[p > -1]))
    p = P[5, :, :, 0, 2]; res['AP75'] = float(np.mean(p[p > -1]))
    return res


out['coco'] = {t: coco_size(t) for t in preds}
print('coco done', flush=True)

# ---------- object outcomes, McNemar by AI-TOD size group ----------
oc = {t: object_outcomes(ids, gt, preds[t], 0.25) for t in preds}
img = oc[M['T'][0]]['img']
out['outcomes'] = {t: {'correct': int((o['o'] == 0).sum()), 'wrong': int((o['o'] == 1).sum()), 'missed': int((o['o'] == 2).sum()),
                       'fp': int(o['fp'].sum()), 'fp_bg': int(o['fp_bg'].sum()), 'fp_loc': int(o['fp_loc'].sum()),
                       'recall_grp': [float((o['o'][grp == s] == 0).mean()) if (grp == s).any() else -1 for s in range(4)]} for t, o in oc.items()}
out['mcn'] = {}
for s in range(3):
    for a, c in [(M['T'][s], M['B'][s]), (M['T'][s], M['P2'][s]), (M['P2'][s], M['B'][s])]:
        res = {'all': mcnemar_all(oc[a]['o'] == 0, oc[c]['o'] == 0, img)}
        for g, nm in enumerate(['vt', 't', 's', 'm']):
            if (grp == g).sum() > 0:
                res[nm] = mcnemar_all(oc[a]['o'] == 0, oc[c]['o'] == 0, img, grp == g)
        out['mcn'][f'{a}|{c}'] = res
        print(a, c, res['all']['n01'], res['all']['n10'], res['all']['p_durk'], res['all']['icc'], flush=True)

# ---------- per-class AP (seed mean) and per-image F1 tests ----------
out['cap50'] = {k: np.mean([apc[t][:, 0] for t in M[k]], 0).tolist() for k in M}
out['cap'] = {k: np.mean([apc[t].mean(1) for t in M[k]], 0).tolist() for k in M}


def f1img(t):
    o = oc[t]; return 2 * o['tp'] / np.maximum(2 * o['tp'] + o['fp'] + o['fn'], 1)
F1 = {k: np.mean([f1img(t) for t in M[k]], 0) for k in M}
has = np.array([len(gt[i][0]) > 0 for i in ids])
df = pd.DataFrame({k: v[has] * 100 for k, v in F1.items()}).reset_index().melt(id_vars='index', var_name='model', value_name='y')
a = pg.rm_anova(data=df, dv='y', within='model', subject='index', correction=True, detailed=True)
fr = pg.friedman(data=df, dv='y', within='model', subject='index')
post = pg.pairwise_tests(data=df, dv='y', within='model', subject='index', parametric=False, padjust='holm')
pcol = [c for c in a.columns if 'GG' in c and 'corr' in c]
ss = a['SS']
out['f1_test'] = {'n': int(has.sum()), 'F': float(a.iloc[0]['F']), 'df1': int(a.iloc[0]['DF']), 'df2': int(a.iloc[1]['DF']),
                  'p_gg': float(a.iloc[0][pcol[0]]) if pcol else float('nan'), 'np2': float(ss.iloc[0] / (ss.iloc[0] + ss.iloc[1])),
                  'Q': float(fr['Q'].iloc[0]), 'p_fr': float(fr.filter(like='p').iloc[0, -1]), 'W': float(fr['W'].iloc[0]),
                  'means': {k: float(v[has].mean() * 100) for k, v in F1.items()}, 'post_w': post.to_dict('records')}
json.dump(out, open(f'{OUT}/p2_{ds}.json', 'w'), indent=1, default=float)
pickle.dump({'grp': grp, 'img': img, 'oc': {t: v['o'] for t, v in oc.items()}}, open(f'{OUT}/p2_{ds}_obj.pkl', 'wb'))
print('done')
