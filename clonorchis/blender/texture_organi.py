"""Mappa degli organi interni di Clonorchis sinensis per il materiale Blender.

Disegna gli organi in coordinate fisiche (mm, vista dorsale) e li riporta nello spazio UV del corpo:
U = posizione lungo il corpo (0 = anteriore), V = posizione trasversale normalizzata sulla
semilarghezza locale (0 = margine sinistro, 1 = margine destro).

Uscite in tex/:
  colore.png   albedo (parenchima crema, utero bruno, testicoli e vitellarie biancastri)
  rilievo.png  altezza per il bump (organi appena in rilievo)
  densita.png  quanto il tessuto è opaco (organi più densi del parenchima)

Disposizione presa dal preparato colorato (posizioni in frazione di lunghezza dall'estremità
anteriore): ventosa orale 0,02; acetabolo 0,2; utero 0,21-0,56; vitellarie laterali 0,22-0,58;
ovario 0,59; ricettacolo seminale 0,63; testicolo anteriore 0,66-0,77; posteriore 0,78-0,92.
"""
import math, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forma import L0, W, prof_w

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tex')
PX = 240                       # pixel per mm nel disegno fisico
SS = 2                         # sovracampionamento per l'antialias
CW, CH = int(L0 * PX), int(2 * W * PX)
rng = np.random.default_rng(7)


def to_px(x, y):
    """mm -> pixel del disegno (x lungo il corpo dall'estremità anteriore, y trasversale)."""
    return (x * PX * SS, (y + W) * PX * SS)


def hw_mm(x):
    return W * prof_w(x / L0)


class Layer:
    def __init__(self):
        self.img = Image.new('L', (CW * SS, CH * SS), 0)
        self.d = ImageDraw.Draw(self.img)

    def line(self, pts, width_mm, val=255):
        p = [to_px(x, y) for x, y in pts]
        w = max(int(width_mm * PX * SS), 1)
        self.d.line(p, fill=val, width=w, joint='curve')
        r = w / 2
        for (px, py) in (p[0], p[-1]):
            self.d.ellipse([px - r, py - r, px + r, py + r], fill=val)

    def tube(self, pts, widths, val=255):
        """tubo a spessore variabile: dischi lungo il percorso"""
        for (x, y), w in zip(pts, widths):
            px, py = to_px(x, y)
            r = w * PX * SS / 2
            self.d.ellipse([px - r, py - r, px + r, py + r], fill=val)

    def ellipse(self, x, y, rx, ry, val=255):
        px, py = to_px(x, y)
        self.d.ellipse([px - rx * PX * SS, py - ry * PX * SS, px + rx * PX * SS, py + ry * PX * SS], fill=val)

    def array(self, blur_mm=0.0):
        im = self.img.resize((CW, CH), Image.LANCZOS)
        if blur_mm > 0:
            im = im.filter(ImageFilter.GaussianBlur(blur_mm * PX))
        return np.asarray(im, dtype=np.float32) / 255.0


def densify(pts, step):
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(int(math.dist(a, b) / step), 1)
        for k in range(1, n + 1):
            out.append((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n))
    return out


def noise1(n, scale, amp):
    """rumore 1D liscio"""
    k = max(int(n / scale) + 3, 4)
    g = rng.normal(0, 1, k)
    xs = np.linspace(0, k - 3, n)
    return amp * np.interp(xs, np.arange(k), ndimage.gaussian_filter1d(g, 1.0))


# ---------------------------------------------------------------- ciechi intestinali
caeca = Layer()
xb = 0.085 * L0                                    # biforcazione
for s in (-1, 1):
    pts = []
    xs = np.linspace(xb, 0.955 * L0, 260)
    wob = noise1(len(xs), 18, 0.035)
    for i, x in enumerate(xs):
        k = min((x - xb) / 1.2, 1.0)
        y = s * (0.12 + (0.6 - 0.12) * math.sin(k * math.pi / 2)) * hw_mm(x) * (1 if k >= 1 else 1)
        if x > 0.93 * L0:
            y *= 1 - 0.6 * (x - 0.93 * L0) / (0.025 * L0)
        pts.append((x, y + wob[i]))
    pts = [(xb - 0.25, 0.0)] + pts
    caeca.tube(densify(pts, 0.02), [0.11] * len(densify(pts, 0.02)))
# esofago e faringe
esof = Layer()
esof.line([(0.62, 0), (xb - 0.2, 0)], 0.06)
esof.ellipse(0.62, 0.0, 0.14, 0.11)               # faringe muscolare
C_caeca = caeca.array(0.02)
C_esof = esof.array(0.01)

# ---------------------------------------------------------------- ventose
suck = Layer()
suck.ellipse(0.3, 0.0, 0.27, 0.27)                 # ventosa orale
suck.ellipse(0.2 * L0, 0.0, 0.24, 0.24)            # acetabolo
hole = Layer()
hole.ellipse(0.3, 0.0, 0.09, 0.08)
hole.ellipse(0.2 * L0, 0.0, 0.08, 0.08)
C_suck = suck.array(0.03) * (1 - 0.7 * hole.array(0.02))

# ---------------------------------------------------------------- vitellarie: follicoli granulari laterali
vit = Layer()
for s in (-1, 1):
    n = 1500
    us = rng.uniform(0.225, 0.585, n)
    for u in us:
        x = u * L0
        hw = hw_mm(x)
        # fascia laterale che si assottiglia alle estremità
        edge = 0.5 + 0.5 * math.sin(math.pi * (u - 0.225) / 0.36)
        yv = rng.uniform(0.62 + 0.12 * (1 - edge), 0.93)
        r = rng.uniform(0.03, 0.055) * (0.75 + 0.25 * edge)
        vit.ellipse(x + rng.normal(0, 0.01), s * yv * hw, r, r * rng.uniform(0.7, 1.1), val=int(rng.uniform(140, 255)))
C_vit = vit.array(0.004)

# ---------------------------------------------------------------- utero: anse trasversali convolute
ut = Layer()
x0, x1 = 0.565 * L0, 0.215 * L0                    # dall'ovario verso il poro genitale
N = 5200
s = np.linspace(0, 1, N)
xs = x0 + (x1 - x0) * s + noise1(N, 120, 0.12)
env = np.array([hw_mm(x) for x in xs]) * (0.38 + 0.24 * np.sin(np.pi * np.clip(s, 0, 1)) ** 0.6)
ph = 2 * np.pi * (14.5 * s + noise1(N, 260, 0.45))
ys = env * np.sin(ph) * (0.85 + 0.15 * np.sin(2 * np.pi * 37 * s))
# piccole volute lungo le anse
cph = 2 * np.pi * (58 * s + noise1(N, 160, 0.8))
cr = 0.07 + 0.05 * np.abs(noise1(N, 220, 1.0))
xs = xs + cr * np.cos(cph)
ys = ys + cr * np.sin(cph) + noise1(N, 60, 0.07)
pts = list(zip(xs, ys))
wid = 0.12 + 0.05 * (0.5 + 0.5 * np.sin(2 * np.pi * 9 * s + 1.0))
ut.tube(pts, wid)
# metraterm fino al poro genitale davanti all'acetabolo
mt = [(x1 + 0.05, ys[-1]), (x1 - 0.15, ys[-1] * 0.5), (0.2 * L0 - 0.1, 0.05), (0.2 * L0 - 0.3, 0.0)]
ut.tube(densify(mt, 0.02), [0.09] * len(densify(mt, 0.02)))
C_ut = ut.array(0.045)
# uova: grana scura dentro l'utero
eggs = ndimage.gaussian_filter(rng.random((CH, CW)).astype(np.float32), 1.2)
eggs = np.clip((eggs - eggs.mean()) / eggs.std() * 0.35 + 0.5, 0, 1)

# ---------------------------------------------------------------- ovario e ricettacolo seminale
ov = Layer()
xo = 0.59 * L0
for a in (0, 2.1, 4.2):
    ov.ellipse(xo + 0.12 * math.cos(a), 0.05 + 0.13 * math.sin(a), 0.13, 0.11)
rs = Layer()
rs.ellipse(0.63 * L0, -0.25, 0.3, 0.22)
C_ov = ov.array(0.02)
C_rs = rs.array(0.03)

# ---------------------------------------------------------------- testicoli ramificati
tes = Layer()


def branch(L, x, y, ang, length, width, depth):
    pts, wds = [], []
    n = max(int(length / 0.015), 3)
    a = ang
    for i in range(n + 1):
        f = i / n
        pts.append((x, y))
        wds.append(width * (1 - 0.35 * f))
        a += rng.normal(0, 0.07)
        x += math.cos(a) * length / n
        y += math.sin(a) * length / n
        # resta dentro il corpo
        hw = hw_mm(x) * 0.86
        if abs(y) > hw:
            y = math.copysign(hw, y)
    L.tube(pts, wds)
    L.ellipse(x, y, width * 0.62, width * 0.62)          # estremità lobata
    if depth > 0:
        for side in (-1, 1):
            if rng.random() < 0.85:
                fpos = rng.uniform(0.45, 0.8)
                bx, by = pts[int(fpos * n)]
                branch(L, bx, by, ang + side * rng.uniform(0.6, 1.1), length * rng.uniform(0.3, 0.5),
                       width * 0.8, depth - 1)


for xc, nbr in ((0.715 * L0, 6), (0.845 * L0, 7)):
    tes.ellipse(xc, 0.0, 0.26, 0.22)
    for k in range(nbr):
        ang = 2 * math.pi * (k + 0.5) / nbr + rng.normal(0, 0.2)
        # rami soprattutto trasversali, come nel preparato
        ang = math.atan2(math.sin(ang) * 1.0, math.cos(ang) * 0.5)
        length = rng.uniform(1.05, 1.45) * (1.0 if abs(math.sin(ang)) > 0.6 else 0.5)
        branch(tes, xc, 0.0, ang, length, 0.2, 1)
C_tes = tes.array(0.012)

# ---------------------------------------------------------------- vescica escretrice (a S, tenue)
ex = Layer()
pts = []
for i in range(120):
    f = i / 119
    x = (0.78 + 0.2 * f) * L0
    pts.append((x, 0.18 * math.sin(2 * math.pi * f * 1.2)))
ex.tube(pts, [0.09] * len(pts))
C_ex = ex.array(0.03)

# ---------------------------------------------------------------- composizione (colore fisico, vista dorsale)
def lerp(a, b, t):
    return a * (1 - t[..., None]) + np.asarray(b, np.float32) * t[..., None]


# parenchima crema con chiazze tenui (esemplare "bianco" vivo)
mott = ndimage.gaussian_filter(rng.random((CH, CW)).astype(np.float32), 30)
mott = (mott - mott.mean()) / mott.std()
fine = ndimage.gaussian_filter(rng.random((CH, CW)).astype(np.float32), 2)
fine = (fine - fine.mean()) / fine.std()
base = np.zeros((CH, CW, 3), np.float32) + np.array([0.84, 0.76, 0.64], np.float32)
base *= (1 + 0.04 * mott + 0.015 * fine)[..., None]
col = base
col = lerp(col, [0.70, 0.64, 0.56], 0.55 * C_caeca)
col = lerp(col, [0.86, 0.84, 0.80], 0.6 * C_esof)
col = lerp(col, [0.84, 0.80, 0.74], 0.6 * C_suck)
col = lerp(col, [0.93, 0.84, 0.52], 0.95 * C_vit)
col = lerp(col, [0.84, 0.82, 0.78], 0.5 * C_ex)
col = lerp(col, [0.86, 0.84, 0.80], 0.75 * C_rs)
col = lerp(col, [0.80, 0.78, 0.76], 0.8 * C_ov)
col = lerp(col, [0.93, 0.91, 0.87], 0.85 * C_tes)
ucol = np.stack([0.13 + 0.06 * eggs, 0.105 + 0.045 * eggs, 0.085 + 0.03 * eggs], -1)
col = col * (1 - 0.85 * C_ut[..., None]) + ucol * (0.85 * C_ut[..., None])

height = np.clip(0.5 * C_ut + 0.4 * C_tes + 0.35 * C_vit + 0.6 * C_suck + 0.2 * C_caeca + 0.3 * C_rs, 0, 1)
dens = np.clip(0.9 * C_ut + 0.6 * C_tes + 0.7 * C_vit + 0.6 * C_suck + 0.3 * C_caeca + 0.5 * C_rs + 0.5 * C_ov, 0, 1)

# ---------------------------------------------------------------- dal disegno fisico allo spazio UV
TW, TH = 4096, 1024
U = (np.arange(TW) + 0.5) / TW
V = (np.arange(TH) + 0.5) / TH
hwu = np.array([W * max(prof_w(u), 0.02) for u in U], np.float32)
XX = (U * L0 * PX)[None, :].repeat(TH, 0) - 0.5
YY = (((2 * V - 1)[:, None] * hwu[None, :]) + W) * PX - 0.5


def remap(a):
    return ndimage.map_coordinates(a, [YY, XX], order=1, mode='nearest')


os.makedirs(OUT, exist_ok=True)
rgb = np.stack([remap(col[..., c]) for c in range(3)], -1)
Image.fromarray((np.clip(rgb, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)).save(os.path.join(OUT, 'colore.png'))
Image.fromarray((remap(height) * 255 + 0.5).astype(np.uint8)).save(os.path.join(OUT, 'rilievo.png'))
Image.fromarray((remap(dens) * 255 + 0.5).astype(np.uint8)).save(os.path.join(OUT, 'densita.png'))
# controllo: vista dorsale in proporzioni reali
Image.fromarray((np.clip(col, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(os.path.join(OUT, '_controllo_fisico.png'))
print('texture scritte in', OUT)
