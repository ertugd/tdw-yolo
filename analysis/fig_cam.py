import os
import sys, json, pickle, numpy as np, cv2, matplotlib
matplotlib.use('Agg'); matplotlib.rcParams['pdf.fonttype']=42; import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *
from config import DATA, OUT, weights
name, ds, A, la, B, lb, out = sys.argv[1:8]; names = sys.argv[8].split(',')
sel = sys.argv[9:]
ids, gt, wh, fn = load_gt(ds)
J = json.load(open(f'{OUT}/cam_{name}.json')); M = pickle.load(open(f'{OUT}/cam_{name}.pkl','rb'))
E = {(m, str(r['img']), r['cls']): r for m in J for r in J[m]}
if not sel:
    c = [(E[(B,k[1],k[2])]['Ein'], k[1], k[2], E[(A,k[1],k[2])]['Ein'], E[(B,k[1],k[2])]['med_side']) for k in E if k[0]==B and E[k]['hit']==1]
    c.sort(reverse=True)
    for r in c[:40]: print(round(r[0],3), r[1], names[r[2]], round(r[3],3), round(r[4],1))
    sys.exit()
pairs = [(x.split(':')[0], names.index(x.split(':')[1])) for x in sel]
ar = wh[key(pairs[0][0])][1] / wh[key(pairs[0][0])][0]
fig, axs = plt.subplots(len(pairs), 3, figsize=(7.0, 2.35 * len(pairs) * max(ar, 0.6)))
for r, (i, c) in enumerate(pairs):
    ik = key(i); img = cv2.imread(f'{DATA[ds]}/images/test/{fn[ik]}')[:, :, ::-1]; H, W = img.shape[:2]
    tc, tb = gt[ik]
    for k, (ttl, m) in enumerate([('Image and labels', None), (la, A), (lb, B)]):
        ax = axs[r, k]; ax.axis('off'); ax.imshow(img)
        if m is None:
            for cc, b in zip(tc, tb):
                ax.add_patch(plt.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, ec='yellow' if cc == c else 'white', ls='-' if cc == c else '--', lw=0.5))
            ax.set_title(f'{"abcd"[r]}   Target class {names[c]}', fontsize=7)
        else:
            L = cv2.resize(M[(m, ik if not isinstance(ik,str) else ik, c)] if (m, ik, c) in M else M[(m, i, c)], (W, H)).astype(float) / 255
            ax.imshow(L, cmap='jet', alpha=0.5, vmin=0, vmax=1)
            for cc, b in zip(tc, tb):
                if cc == c: ax.add_patch(plt.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, ec='white', lw=0.5))
            ax.set_title(f'{ttl}, $\\mathrm{{E_{{in}}}}$ = {E[(m, str(i), c)]["Ein"]*100:.1f}%', fontsize=7)
plt.tight_layout(pad=0.3); plt.savefig(out, bbox_inches='tight', dpi=200); plt.savefig(out.replace('.pdf', '.png'), dpi=75)
