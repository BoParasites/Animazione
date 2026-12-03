"""Ritaglia il verme da una foto (vista dall'alto, sfondo uniforme) e ne ricava contorno e texture.

Uso:  python foto_profilo.py FOTO --testa destra|sinistra [--sfondo chiaro|scuro] [--soglia 20]

Scrive in foto/:
- profilo.json: per NP posizioni lungo il corpo (u = 0 testa, 1 coda) la linea mediana e la
  semilarghezza, in frazioni della lunghezza, e la geometria del verme nella foto (px);
- texture.png: la foto raddrizzata con i colori del bordo estesi oltre il contorno (così il
  campionamento sul margine non prende lo sfondo);
- maschera.png: il ritaglio, per controllo (senza l'arrotondamento delle punte, che vale solo per il profilo).
La foto e i file derivati non vanno nel repository se i diritti della foto non lo permettono.
"""
import sys, os, json, argparse
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'foto')
NP = 400

ap = argparse.ArgumentParser()
ap.add_argument('foto')
ap.add_argument('--testa', choices=['destra', 'sinistra'], required=True)
ap.add_argument('--sfondo', choices=['chiaro', 'scuro'], default='chiaro')
ap.add_argument('--soglia', type=float, default=20.0)
ap.add_argument('--scala', type=float, default=4.0, help='ingrandimento della texture')
ap.add_argument('--arrotonda', type=float, default=0.02,
                help='raggio (frazione della lunghezza) con cui si arrotondano le punte del contorno')
ap.add_argument('--liscia', type=float, default=5.0,
                help='levigatura del contorno (sigma in campioni, %d campioni sulla lunghezza)' % NP)
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)

im = cv2.imread(a.foto, cv2.IMREAD_COLOR).astype(np.float32)
h0, w0 = im.shape[:2]
# colore dello sfondo: mediana della cornice esterna
bord = np.concatenate([im[:4].reshape(-1, 3), im[-4:].reshape(-1, 3), im[:, :4].reshape(-1, 3), im[:, -4:].reshape(-1, 3)])
bg = np.median(bord, axis=0)
dist = np.sqrt(((im - bg) ** 2).sum(axis=2))
m = (dist > a.soglia).astype(np.uint8)
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(m)
k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
m = (lab == k).astype(np.uint8)
# riempie i buchi
ff = m.copy(); hh, ww = m.shape
cv2.floodFill(ff, np.zeros((hh + 2, ww + 2), np.uint8), (0, 0), 1)
m = m | (1 - ff)
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

# asse principale e raddrizzamento: il verme orizzontale, testa a destra
ys, xs = np.nonzero(m)
c = np.array([xs.mean(), ys.mean()])
cov = np.cov(np.stack([xs - c[0], ys - c[1]]))
ev, evec = np.linalg.eigh(cov)
ax = evec[:, np.argmax(ev)]
if (ax[0] < 0) == (a.testa == 'destra'):              # l'asse punta verso la testa
    ax = -ax
ang = np.degrees(np.arctan2(ax[1], ax[0]))
S = a.scala
R = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, S)
# dimensioni della tela ruotata e ingrandita
diag = int(np.ceil(np.hypot(w0, h0) * S)) + 8
R[0, 2] += diag / 2 - c[0]
R[1, 2] += diag / 2 - c[1]
imr = np.clip(cv2.warpAffine(im, R, (diag, diag), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=bg.tolist()), 0, 255)
mr = cv2.warpAffine(m.astype(np.float32), R, (diag, diag), flags=cv2.INTER_LINEAR)
# il bordo della foto JPEG è una frangia mista allo sfondo: il contorno si stringe di circa 1 px originale
mb = (mr > 0.5).astype(np.uint8)
mb = cv2.erode(mb, np.ones((3, 3), np.uint8), iterations=max(1, int(S * 0.8)))
mr = cv2.GaussianBlur(mb.astype(np.float32), (0, 0), S * 0.5)
mb = (mr > 0.5).astype(np.uint8)
ys, xs = np.nonzero(mb)
x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
pad = int(0.08 * (y1 - y0)) + 4
x0, x1, y0, y1 = max(x0 - pad, 0), min(x1 + pad, diag - 1), max(y0 - pad, 0), min(y1 + pad, diag - 1)
imr, mb, mr = imr[y0:y1 + 1, x0:x1 + 1], mb[y0:y1 + 1, x0:x1 + 1], mr[y0:y1 + 1, x0:x1 + 1]
H, Wd = mb.shape

# colori del bordo estesi verso l'esterno (diffusione iterativa)
col = imr.copy()
known = mb.astype(bool)
er = cv2.erode(mb, np.ones((3, 3), np.uint8), iterations=max(1, int(S * 0.5)))
known = er.astype(bool)
acc = np.where(known[..., None], col, 0).astype(np.float32)
wgt = known.astype(np.float32)
for it in range(int(pad * 1.5) + 10):
    a3 = cv2.blur(acc, (3, 3)); w3 = cv2.blur(wgt, (3, 3))
    new = (~known) & (w3 > 1e-4)
    acc[new] = a3[new] / w3[new][:, None]
    wgt[new] = 1.0
    known = known | new
col = np.clip(np.where(er[..., None].astype(bool), imr, acc), 0, 255)
rgba = np.dstack([col, np.clip(mr * 255, 0, 255)]).astype(np.uint8)
cv2.imwrite(os.path.join(OUT, 'texture.png'), rgba)
cv2.imwrite(os.path.join(OUT, 'maschera.png'), mb * 255)

# profilo: per ogni colonna bordo superiore e inferiore. Prima si arrotondano le punte con
# un'apertura morfologica (disco di raggio arrotonda * lunghezza): toglie solo gli spigoli convessi
# più stretti del disco, quindi le punte a V diventano tonde senza cambiare il resto del contorno.
cols = np.nonzero(mb.any(axis=0))[0]
if a.arrotonda > 0:
    R = max(1, int(round(a.arrotonda * (cols.max() - cols.min()))))
    mo = cv2.morphologyEx(mb, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R + 1, 2 * R + 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mo)
    mb = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    cols = np.nonzero(mb.any(axis=0))[0]
xh, xt = int(cols.max()), int(cols.min())          # testa a destra, coda a sinistra
Lpx = xh - xt
prof = []
for i in range(NP):
    u = (i + 0.5) / NP
    x = xh - u * Lpx
    xi = int(round(x))
    col_m = mb[:, xi]
    r = np.nonzero(col_m)[0]
    if len(r) == 0:
        prof.append((u, None, 0.0)); continue
    top, bot = r.min(), r.max()
    prof.append((u, 0.5 * (top + bot), 0.5 * (bot - top)))
# riempie e liscia
yc = np.array([p[1] if p[1] is not None else np.nan for p in prof]); hw = np.array([p[2] for p in prof])
idx = np.arange(NP)
yc = np.interp(idx, idx[~np.isnan(yc)], yc[~np.isnan(yc)])
# levigatura gaussiana: toglie le piccole irregolarità del bordo del preparato (pieghe, schiacciamento),
# che animate sembrano bozzi; il contorno resta quello del verme
sg = max(a.liscia, 0.5)
kk = np.exp(-0.5 * (np.arange(-int(3 * sg), int(3 * sg) + 1) / sg) ** 2); kk /= kk.sum()
pw = len(kk) // 2
yc_s = np.convolve(np.pad(yc, pw, mode='edge'), kk, mode='valid')
hw_s = np.convolve(np.pad(hw, pw, mode='edge'), kk, mode='valid')
info = {
    'foto': os.path.basename(a.foto),
    'larghezza_px': int(Wd), 'altezza_px': int(H),
    'x_testa': xh, 'x_coda': xt, 'lunghezza_px': Lpx,
    'u': [(i + 0.5) / NP for i in range(NP)],
    'mediana': [float(v) for v in yc_s],           # riga (px) della linea mediana
    'semilarghezza': [float(v) for v in hw_s],      # px
}
json.dump(info, open(os.path.join(OUT, 'profilo.json'), 'w'))
print('verme: lunghezza %d px, larghezza massima %d px (rapporto %.3f), texture %dx%d' % (
    Lpx, 2 * hw_s.max(), 2 * hw_s.max() / Lpx, Wd, H))
