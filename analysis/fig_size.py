"""AP50-95 by AI-TOD size groups (very tiny, tiny, small, medium+) from p2_stats.py output."""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use('Agg'); matplotlib.rcParams['pdf.fonttype'] = 42; matplotlib.rcParams['hatch.linewidth'] = 0.6
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import OUT

col = {'baseline': '#d6e9f5', 'p2': '#f6c1bc', 'tdw': '#8e1b1b'}  # light, medium, dark: readable in grayscale
hat = {'baseline': '', 'p2': '////', 'tdw': ''}
lab = {'baseline': 'YOLOv11n', 'p2': 'YOLOv11n-P2', 'tdw': 'TDW-YOLO'}
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6))
for ax, ds, t in zip(axs, ['visdrone', 'aitod'], ['a  VisDrone test-dev', 'b  AI-TOD subset, 1,500 test images']):
    S = json.load(open(OUT / f'p2_{ds}.json')); n = S['n_grp']; x = np.arange(4)
    for j, e in enumerate(['baseline', 'p2', 'tdw']):
        a = np.array([[S['coco'][f'{ds}__{e}_s{s}'][f'AP_{g}'] for g in ['vt', 't', 's', 'm']] for s in range(3)]) * 100
        ax.bar(x + (j - 1) * 0.27, a.mean(0), 0.27, yerr=a.std(0, ddof=1), color=col[e], edgecolor='black', linewidth=0.5, hatch=hat[e], label=lab[e],
               error_kw=dict(lw=0.6, capsize=1.5))
        top = a.mean(0) + a.std(0, ddof=1)  # value labels above the error bars
        for xi, v, tp in zip(x + (j - 1) * 0.27, a.mean(0), top):
            ax.text(xi, tp + 0.012 * ax.get_ylim()[1] + 0.3, f'{v:.1f}', ha='center', va='bottom', fontsize=5.2, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([f'Very tiny\nn = {n[0]:,}', f'Tiny\nn = {n[1]:,}', f'Small\nn = {n[2]:,}',
                                          f'Medium+\nn = {n[3]:,}'], fontsize=6.5)
    ax.set_ylabel('AP50-95, %', fontsize=7.5); ax.set_title(t, fontsize=8, loc='left'); ax.grid(axis='y', alpha=.3)
axs[0].legend(fontsize=6, loc='upper left')
plt.tight_layout(); plt.savefig(OUT / 'size.pdf', bbox_inches='tight')
