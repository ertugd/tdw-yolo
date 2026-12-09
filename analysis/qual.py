"""Qualitative comparison figure. Usage: qual.py ds tagA labA tagB labB out.pdf minsmall maxobj [ids...]"""
import os
import sys, numpy as np, cv2, matplotlib
matplotlib.use('Agg'); matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *
from config import DATA, OUT, weights
ds, ta, la, tb_, lb, out, minsmall, maxobj = sys.argv[1:9]
minsmall, maxobj = int(minsmall), int(maxobj)
ids, gt, wh, fn = load_gt(ds)
pa, pb = load_pred(ta), load_pred(tb_)
TAU = 0.25


def evalimg(p, i):
    p = p.get(i, np.zeros((0, 6))); p = p[p[:, 4] >= TAU]
    tc, tb = gt[i]
    iou = box_iou(tb, p[:, :4]) * (tc[:, None] == p[:, 5].astype(int)[None]) if len(p) and len(tc) else np.zeros((len(tc), len(p)))
    okg = np.zeros(len(tc), bool); okp = np.zeros(len(p), bool)
    m = np.array(np.nonzero(iou >= 0.5)).T
    if len(m):
        m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
        for g, d in m:
            if not okg[g] and not okp[d]:
                okg[g] = okp[d] = True
    return p, okg, okp


rows = []
for i in ids:
    tc, tb = gt[i]
    a = (tb[:, 2] - tb[:, 0]) * (tb[:, 3] - tb[:, 1])
    if (a < 1024).sum() < minsmall or len(tc) > maxobj:
        continue
    _, ga, fa = evalimg(pa, i); _, gb, fb = evalimg(pb, i)
    gain = gb.sum() - ga.sum(); fpd = (~fb).sum() - (~fa).sum()
    rows.append((gain - 0.5 * max(fpd, 0), i, int(gain), int(gb.sum()), int(ga.sum()), int((~fb).sum()), int((~fa).sum()), len(tc)))
rows.sort(key=lambda r: -r[0])
for r in rows[:15]:
    print(r)
sel = [key(x) for x in sys.argv[9:]] if len(sys.argv) > 9 else [r[1] for r in rows[:4]]
# all panels are shown at 1400 x 788 pixels, so scenes of the same 16:9 format have equal size
fig, axs = plt.subplots(len(sel), 3, figsize=(7.16, len(sel) * 7.16 / 3 * 9 / 16 + 0.25 * len(sel)))
for r, i in enumerate(sel):
    img = cv2.imread(f'{DATA[ds]}/images/test/{fn[i]}')[:, :, ::-1]
    sx, sy = 1400 / wh[i][0], 788 / wh[i][1]
    img = cv2.resize(img, (1400, 788), interpolation=cv2.INTER_AREA); S = np.array([sx, sy, sx, sy])
    tc, tb = gt[i]
    for c_, (ttl, pr) in enumerate([('Ground truth', None), (la, pa), (lb, pb)]):
        ax = axs[r, c_]; ax.imshow(img); ax.axis('off')
        if pr is None:
            for b in tb * S:
                ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec='yellow', lw=0.35))
            ax.set_title(f'{"abcdef"[r]}   {ttl}, {len(tc)} objects', fontsize=6.5)
        else:
            p, okg, okp = evalimg(pr, i)
            for b, ok in zip(p[:, :4] * S, okp):
                ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec='lime' if ok else 'red', lw=0.35))
            for b, ok in zip(tb * S, okg):
                if not ok:
                    ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec='yellow', lw=0.35, ls='--'))
            ax.set_title(f'{ttl}, {okg.sum()} correct, {(~okg).sum()} missed, {(~okp).sum()} false', fontsize=6)
plt.tight_layout(pad=0.3, h_pad=0.9, w_pad=0.4); plt.savefig(out, bbox_inches='tight', dpi=230); plt.savefig(out.replace('.pdf', '.png'), dpi=80)
print('SEL', sel)
