"""Evaluation helpers that replicate Ultralytics matching and AP (101-point), with image weights."""
import json, os, numpy as np
from collections import defaultdict
from PIL import Image
from config import DATA, VAL

IOUV = np.linspace(0.5, 0.95, 10)


def key(stem):
    return int(stem) if stem.isnumeric() else stem


def load_gt(ds):
    d = f'{DATA[ds]}/labels/test'; imd = f'{DATA[ds]}/images/test'
    cache = f'{VAL}/sizes_{ds}.json'
    os.makedirs(VAL, exist_ok=True)
    if os.path.exists(cache):
        sizes = json.load(open(cache))
    else:
        sizes = {}
        for f in os.listdir(imd):
            sizes[os.path.splitext(f)[0]] = Image.open(f'{imd}/{f}').size
        json.dump(sizes, open(cache, 'w'))
    stems = sorted(sizes)
    ids = [key(s) for s in stems]
    gt, wh, fname = {}, {}, {}
    files = {os.path.splitext(f)[0]: f for f in os.listdir(imd)}
    for s, i in zip(stems, ids):
        W, H = sizes[s]
        p = f'{d}/{s}.txt'
        rows = [l.split() for l in open(p).read().splitlines() if l.strip()] if os.path.exists(p) else []
        a = np.array(rows, dtype=float).reshape(-1, 5)
        c = a[:, 0].astype(int)
        cx, cy, w, h = a[:, 1] * W, a[:, 2] * H, a[:, 3] * W, a[:, 4] * H
        gt[i] = (c, np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1).reshape(-1, 4))
        wh[i] = (W, H); fname[i] = files[s]
    return ids, gt, wh, fname


def load_pred(tag):
    js = json.load(open(f'{VAL}/{tag}/predictions.json'))
    out = defaultdict(list)
    for d in js:
        x, y, w, h = d['bbox']
        out[d['image_id']].append([x, y, x + w, y + h, d['score'], d['category_id'] - 1])
    return {k: np.array(v) for k, v in out.items()}


def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    aa = (a[:, 2:] - a[:, :2]).prod(1); bb = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (aa[:, None] + bb[None] - inter + 1e-9)


def match(pcls, tcls, iou):
    correct = np.zeros((len(pcls), 10), bool)
    if len(pcls) == 0 or len(tcls) == 0:
        return correct
    iou = iou * (tcls[:, None] == pcls[None])
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


def build_dets(ids, gt, pred):
    I, C, K, T = [], [], [], []
    for n, i in enumerate(ids):
        p = pred.get(i, np.zeros((0, 6)))
        tc, tb = gt[i]
        tp = match(p[:, 5].astype(int), tc, box_iou(tb, p[:, :4]))
        I.append(np.full(len(p), n)); C.append(p[:, 4]); K.append(p[:, 5].astype(int)); T.append(tp)
    return np.concatenate(I), np.concatenate(C), np.concatenate(K), np.concatenate(T)


def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return np.trapezoid(np.interp(x, mrec, mpre), x)


class APEngine:
    def __init__(self, dets, gtc):
        I, C, K, T = dets
        self.nc = gtc.shape[1]
        o = np.argsort(-C, kind='stable')
        I, C, K, T = I[o], C[o], K[o], T[o]
        self.cls = [(I[K == c], T[K == c].astype(float)) for c in range(self.nc)]
        self.gtc = gtc

    def ap(self, w=None):
        if w is None:
            w = np.ones(self.gtc.shape[0])
        nl = w @ self.gtc
        ap = np.full((self.nc, 10), np.nan)
        for c in range(self.nc):
            Ii, Tt = self.cls[c]
            if nl[c] == 0:
                continue
            ap[c] = 0
            if len(Ii) == 0:
                continue
            ww = w[Ii][:, None]
            tpc = np.cumsum(Tt * ww, 0); fpc = np.cumsum((1 - Tt) * ww, 0)
            rec = tpc / (nl[c] + 1e-16); prec = tpc / np.maximum(tpc + fpc, 1e-16)
            for j in range(10):
                ap[c, j] = compute_ap(rec[:, j], prec[:, j])
        return ap


def maps(ap):
    """mAP50, mAP50-95 over classes present."""
    return float(np.nanmean(ap[:, 0])), float(np.nanmean(ap))


def gt_counts(ids, gt, nc):
    g = np.zeros((len(ids), nc))
    for n, i in enumerate(ids):
        np.add.at(g[n], gt[i][0], 1)
    return g


def object_outcomes(ids, gt, pred, tau=0.25):
    """per GT object: 0 correct, 1 wrong class (IoU>=0.5 with another-class box), 2 missed.
    per image TP/FP/FN at IoU 0.5 with one-to-one greedy matching by IoU."""
    outc, area, ocls, img, img_tp, img_fp, img_fn, fp_bg, fp_loc = [], [], [], [], [], [], [], [], []
    for n, i in enumerate(ids):
        p = pred.get(i, np.zeros((0, 6)))
        p = p[p[:, 4] >= tau]
        tc, tb = gt[i]
        iou = box_iou(tb, p[:, :4])
        same = iou * (tc[:, None] == p[:, 5].astype(int)[None]) if len(p) and len(tc) else iou
        o = np.full(len(tc), 2)
        used_p = np.zeros(len(p), bool)
        if len(p) and len(tc):
            m = np.array(np.nonzero(same >= 0.5)).T
            if len(m):
                m = m[same[m[:, 0], m[:, 1]].argsort()[::-1]]
                ug, up = set(), set()
                for g, d in m:
                    if g in ug or d in up:
                        continue
                    ug.add(g); up.add(d); o[g] = 0; used_p[d] = True
            for g in range(len(tc)):
                if o[g] != 0 and (iou[g] >= 0.5).any():
                    o[g] = 1
        tp = int((o == 0).sum())
        # unmatched predictions: background (max IoU with any GT < 0.1) or poor localisation / class
        un = ~used_p
        mx = iou.max(0) if len(tc) and len(p) else np.zeros(len(p))
        fp_bg.append(int((un & (mx < 0.1)).sum())); fp_loc.append(int((un & (mx >= 0.1)).sum()))
        outc.append(o); ocls.append(tc); img.append(np.full(len(tc), n))
        area.append((tb[:, 2] - tb[:, 0]) * (tb[:, 3] - tb[:, 1]))
        img_tp.append(tp); img_fp.append(int(un.sum())); img_fn.append(int(len(tc) - tp))
    return dict(o=np.concatenate(outc), area=np.concatenate(area), cls=np.concatenate(ocls), img=np.concatenate(img),
                tp=np.array(img_tp), fp=np.array(img_fp), fn=np.array(img_fn), fp_bg=np.array(fp_bg), fp_loc=np.array(fp_loc))


def mcnemar_all(oa, ob, img, sel=None):
    """classic exact McNemar + clustered tests (Durkalski 2003, Obuchowski 1998), cluster bootstrap, Wilcoxon."""
    from scipy import stats
    if sel is None:
        sel = np.ones(len(oa), bool)
    a, b, g = oa[sel].astype(int), ob[sel].astype(int), img[sel]
    n01 = int(((a == 1) & (b == 0)).sum()); n10 = int(((a == 0) & (b == 1)).sum())
    p_exact = stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    # per-cluster sums
    ug, inv = np.unique(g, return_inverse=True)
    xa = np.bincount(inv, a); xb = np.bincount(inv, b); nn = np.bincount(inv)
    d = xa - xb  # = b_i - c_i
    K = len(ug)
    # Durkalski et al. (2003): per-cluster difference divided by the cluster size n_k
    dn = d / nn
    chi_d = float(dn.sum() ** 2 / (dn ** 2).sum()) if (dn ** 2).sum() > 0 else 0.0
    p_d = float(stats.chi2.sf(chi_d, 1))
    # Obuchowski: z for difference in clustered proportions
    N = nn.sum(); pa = xa.sum() / N; pb = xb.sum() / N
    va = K / (K - 1) / N ** 2 * ((xa - nn * pa) ** 2).sum()
    vb = K / (K - 1) / N ** 2 * ((xb - nn * pb) ** 2).sum()
    cab = K / (K - 1) / N ** 2 * ((xa - nn * pa) * (xb - nn * pb)).sum()
    se = np.sqrt(max(va + vb - 2 * cab, 1e-18))
    chi_o = float(((pa - pb) / se) ** 2); p_o = float(stats.chi2.sf(chi_o, 1))
    # cluster bootstrap of the recall difference
    rng = np.random.default_rng(0)
    bs = np.empty(2000)
    for t in range(2000):
        w = np.bincount(rng.integers(0, K, K), minlength=K)
        bs[t] = (w @ xa - w @ xb) / (w @ nn)
    ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    # per-image Wilcoxon on correct counts (images with a nonzero difference)
    nz = d != 0
    p_w = float(stats.wilcoxon(xa[nz], xb[nz]).pvalue) if nz.sum() > 0 else 1.0
    # intraclass correlation of correctness within images (one-way ANOVA estimator), design effect
    def icc(y):
        yb = np.bincount(inv, y) / nn
        k = (N - (nn ** 2).sum() / N) / (K - 1)
        msb = (nn * (yb - y.mean()) ** 2).sum() / (K - 1)
        msw = ((y - yb[inv]) ** 2).sum() / (N - K)
        return float((msb - msw) / (msb + (k - 1) * msw))
    rho = icc(a.astype(float))
    m_bar = float((nn ** 2).sum() / N)
    return dict(n01=n01, n10=n10, p_exact=float(p_exact), chi_durk=chi_d, p_durk=p_d, chi_obu=chi_o, p_obu=p_o,
                d_recall=float(pa - pb), ci_recall=ci, p_boot=float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))),
                p_wilcoxon=p_w, n_img=int(K), n_img_disc=int(nz.sum()), icc=rho, deff=float(1 + (m_bar - 1) * rho), m_bar=m_bar)
