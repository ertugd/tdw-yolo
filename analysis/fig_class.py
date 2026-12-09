"""Per-class change of AP50-95 against YOLOv11n on the full test sets (means of three seeds)."""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use('Agg'); matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import RUNS, OUT


def cls(ds, e):
    a = [json.load(open(RUNS / ds / f'{e}_s{i}' / 'test_metrics.json'))['ap5095_per_class'] for i in range(3)]
    names = list(a[0]); return names, np.array([[x[n] for n in names] for x in a]) * 100


fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.7), gridspec_kw={'width_ratios': [10, 8]})
for ax, ds, t in zip(axs, ['visdrone', 'aitod'], ['a  VisDrone', 'b  AI-TOD']):
    n, b = cls(ds, 'baseline'); _, p = cls(ds, 'p2'); _, w = cls(ds, 'tdw'); x = np.arange(len(n))
    se = np.sqrt(w.var(0, ddof=1) / 3 + b.var(0, ddof=1) / 3)
    ax.bar(x - 0.2, p.mean(0) - b.mean(0), 0.4, color='#f4a6a6', label='YOLOv11n-P2 - YOLOv11n')
    ax.bar(x + 0.2, w.mean(0) - b.mean(0), 0.4, color='#c0392b', yerr=2 * se, error_kw=dict(lw=0.6, capsize=1.5),
           label='TDW-YOLO - YOLOv11n, +-2 SE')
    ax.axhline(0, c='k', lw=0.6); ax.set_xticks(x); ax.set_xticklabels(n, rotation=50, ha='right', fontsize=6.5)
    ax.set_ylabel('dAP50-95, points', fontsize=7.5); ax.set_title(t, fontsize=8, loc='left'); ax.grid(axis='y', alpha=.3)
axs[0].legend(fontsize=6, loc='upper right')
plt.tight_layout(); plt.savefig(OUT / 'class.pdf', bbox_inches='tight')
