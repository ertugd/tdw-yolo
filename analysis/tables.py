"""Seed-level summary: mean +- SD over seeds of the test metrics and Welch t-tests (runs/<data>/<exp>_s<seed>)."""
import csv, json, os, sys
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import RUNS, OUT

DATASETS = sys.argv[1:] or ['visdrone', 'aitod', 'simd', 'dota']
EXPS = ['baseline', 'p2', 'tdw']
COLS = ['precision', 'recall', 'mAP50', 'coco_AP75', 'mAP50-95', 'APs', 'APm', 'APl', 'ARs', 'params_M', 'GFLOPs',
        'inference_ms', 'FPS', 'train_time_h']
rows = []
for ds in DATASETS:
    runs = {e: [json.load(open(p)) for p in sorted((RUNS / ds).glob(f'{e}_s*/test_metrics.json'))] for e in EXPS}
    for e, ms in runs.items():
        if not ms:
            continue
        r = {'dataset': ds, 'model': e, 'n_seeds': len(ms)}
        for c in COLS:
            v = np.array([m.get(c, np.nan) for m in ms], float)
            r[c] = np.nanmean(v); r[c + '_sd'] = np.nanstd(v, ddof=1) if len(v) > 1 else np.nan
        p, rc = r['precision'], r['recall']; r['F1'] = 2 * p * rc / (p + rc)
        rows.append(r)
        print(f"{ds:9s} {e:9s} n={len(ms)} mAP50 {100 * r['mAP50']:.2f}  mAP50-95 {100 * r['mAP50-95']:.2f} "
              f"+- {100 * r['mAP50-95_sd']:.2f}  APs {100 * r['APs']:.2f}")
    for a, b in [('tdw', 'baseline'), ('tdw', 'p2'), ('p2', 'baseline')]:
        if len(runs[a]) > 1 and len(runs[b]) > 1:
            x = [m['mAP50-95'] for m in runs[a]]; y = [m['mAP50-95'] for m in runs[b]]
            t = stats.ttest_ind(x, y, equal_var=False)
            print(f"   Welch {a} - {b}: d = {100 * (np.mean(x) - np.mean(y)):+.2f} points, p = {t.pvalue:.4f}")
if rows:
    with open(OUT / 'seed_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('->', OUT / 'seed_summary.csv')
