"""Class-level Grad-CAM at all detection-head inputs; per-level energy shares. Usage: gradcam.py ds n_sample out tagA tagB"""
import os
import sys, json, pickle, numpy as np, torch, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib import *
from config import DATA, OUT, weights
from ultralytics import YOLO

torch.set_num_threads(2)
ds, nS, outn = sys.argv[1], int(sys.argv[2]), sys.argv[3]
models = sys.argv[4:]
ids, gt, wh, fn = load_gt(ds)
rng = np.random.default_rng(0)
cand = [i for i in ids if len(gt[i][0]) > 0]
sample = sorted(rng.choice(np.array(cand, dtype=object), nS, replace=False).tolist(), key=str)


def load(t):
    path = str(weights(t))
    net = YOLO(path).model.float().eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def cam_for(net, img, classes):
    H, W = img.shape[:2]
    det = net.model[-1]
    feats, logits = {}, {}

    def pre(mod, inp):
        for k, x in enumerate(inp[0]):
            x.retain_grad(); feats[k] = x
    hs = [det.register_forward_pre_hook(pre)]
    for k, h in enumerate(det.cv3):
        hs.append(h.register_forward_hook(lambda mod, i, o, k=k: logits.__setitem__(k, o)))
    x = torch.from_numpy(cv2.resize(img, (640, 640))[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255
    x.requires_grad_(True)
    res = {}
    for c in classes:
        feats.clear(); logits.clear(); net.zero_grad()
        net(x)
        y = 0; anyhit = False; allmax = []
        for k in logits:
            lg = logits[k][0, c]; msk = lg.sigmoid() > 0.25
            if msk.any():
                y = y + lg[msk].sum(); anyhit = True
            allmax.append(lg.max())
        if not anyhit:
            y = torch.stack(allmax).max()
        y.backward()
        L = np.zeros((640, 640), np.float32); lv = {}
        for k in feats:
            if feats[k].grad is None:
                lv[k] = np.zeros((H, W), np.float32); continue
            A = feats[k][0]; g = feats[k].grad[0]
            l = torch.relu((g.mean((1, 2))[:, None, None] * A).sum(0)).detach().numpy()
            l = cv2.resize(l, (640, 640), interpolation=cv2.INTER_LINEAR)
            L += l; lv[k] = cv2.resize(l, (W, H))
        L = cv2.resize(L, (W, H))
        if L.max() > 0:
            L = (L - L.min()) / (L.max() - L.min())
        res[c] = (L, lv)
    for h in hs:
        h.remove()
    return res


def measures(L, tc, tb, c):
    m_t = np.zeros_like(L, bool); m_o = np.zeros_like(L, bool)
    for k, b in zip(tc, np.round(tb).astype(int)):
        (m_t if k == c else m_o)[max(b[1], 0):b[3] + 1, max(b[0], 0):b[2] + 1] = True
    m_o &= ~m_t
    e = L.sum() + 1e-9
    yx = np.unravel_index(L.argmax(), L.shape)
    return float(L[m_t].sum() / e), float(L[m_o].sum() / e), float(m_t[yx]), float(m_t.mean())


out = {m: [] for m in models}; maps_ = {}
for m in models:
    net = load(m)
    for n, i in enumerate(sample):
        img = cv2.imread(f'{DATA[ds]}/images/test/{fn[i]}')
        tc, tb = gt[i]
        cls = sorted(set(tc.tolist()))
        r = cam_for(net, img, cls)
        for c in cls:
            Lc, lv = r[c]
            ein, eo, hit, area = measures(Lc, tc, tb, c)
            lev = {int(k): float(v.sum()) for k, v in lv.items()}
            sz = np.sqrt((tb[tc == c, 2] - tb[tc == c, 0]) * (tb[tc == c, 3] - tb[tc == c, 1]))
            out[m].append({'img': i, 'cls': c, 'Ein': ein, 'Eother': eo, 'hit': hit, 'area': area, 'med_side': float(np.median(sz)), 'levels': lev})
            maps_[(m, i, c)] = (cv2.resize(Lc, (480, int(480 * img.shape[0] / img.shape[1]))) * 255).astype(np.uint8)
        if n % 25 == 0:
            print(m, n, flush=True)
json.dump(out, open(f'{OUT}/cam_{outn}.json', 'w'), default=str)
pickle.dump(maps_, open(f'{OUT}/cam_{outn}.pkl', 'wb'))
print('done')
