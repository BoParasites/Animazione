"""
Nucleo del renderer: camera, strati di profondità, primitive di rasterizzazione e ottica.

Ottica DIC (contrasto interferenziale differenziale, Nomarski) in luce bianca:
  * ogni oggetto contribuisce una differenza di cammino ottico OPD = Δn · spessore (nm);
  * il segnale DIC è il gradiente dell'OPD lungo la direzione di shear (taglio dei prismi):
    ΔΓ = shear · ∂OPD/∂u, sommato a un ritardo di polarizzazione di fondo Γ0;
  * il colore nasce dall'interferenza tra polarizzatori incrociati, calcolata lunghezza d'onda per
    lunghezza d'onda: I(λ) = L(λ)·[sin²(πΓ/λ) + ε], integrata con le funzioni colorimetriche CIE 1931
    (approssimazione analitica di Wyman, Sloan e Shirley 2013) e convertita in sRGB;
  * Γ0 = 582 nm, ε = 0,05 e saturazione 0,8 riproducono lo sfondo blu-violetto del video di
    riferimento (RGB 95,108,246; misurato sul fotogramma di copertina);
  * profondità di campo: gli oggetti vanno in strati di profondità (|z - piano di fuoco|), ciascuno
    sfocato con una gaussiana proporzionale al defocus; l'assorbimento (uova, pigmenti) è a parte.
"""
import math
import os

import cv2
import numpy as np

cv2.setNumThreads(1)

# RS < 1: anteprima a risoluzione ridotta (tutte le scale in px seguono)
RS = float(os.environ.get('FASCIOLA_RS', '1'))
W, H = int(round(1920 * RS)), int(round(1080 * RS))
FPS = 30
MG = int(round(48 * RS))     # margine (px) attorno al fotogramma: ciò che sta appena fuori si sfoca dentro
CW, CH = W + 2 * MG, H + 2 * MG

# profondità (µm, |dz|) degli strati; un oggetto si divide fra i due strati che lo racchiudono
SLAB_D = np.array([0, 2.5, 6, 11, 18, 28, 42, 62, 90, 130, 190, 280, 420, 650, 1000], np.float64)
NS = len(SLAB_D)


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def smoother(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6 * x - 15) + 10)


def lerp(a, b, t):
    return a + (b - a) * t


def clamp(x, a, b):
    return a if x < a else (b if x > b else x)


def rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


# ------------------------------------------------------------------------------------------ camera
class Cam:
    """Mappa mondo (µm, x a destra, y in basso, z verso l'obiettivo) -> pixel della tela (con margine)."""

    def __init__(self, cx=0.0, cy=0.0, s=1.0, zf=0.0, kdof=0.30, res=0.35, defocus=0.0, mode='dic',
                 G0=582.0, shear=0.32, shear_ang=-math.pi / 4, eps=0.05, sat=0.80, gain=1.0,
                 Ggrad=(0.0, 0.0), Gnoise=4.0, illum=1.0, tint=(1.0, 1.0, 1.0)):
        self.cx, self.cy, self.s, self.zf = cx, cy, s * RS, zf   # s: px/µm a 1080p
        self.kdof, self.res, self.defocus, self.mode = kdof, res, defocus, mode
        self.G0, self.shear, self.shear_ang, self.eps, self.sat, self.gain = G0, shear, shear_ang, eps, sat, gain
        self.Ggrad, self.Gnoise, self.illum, self.tint = Ggrad, Gnoise, illum, tint

    def copy(self, **kw):
        c = Cam.__new__(Cam)
        c.__dict__.update(self.__dict__)
        c.__dict__.update(kw)
        return c

    def px(self, X, Y):
        return (np.asarray(X) - self.cx) * self.s + (W / 2 + MG), (np.asarray(Y) - self.cy) * self.s + (H / 2 + MG)

    def world(self, px, py):
        return (np.asarray(px) - (W / 2 + MG)) / self.s + self.cx, (np.asarray(py) - (H / 2 + MG)) / self.s + self.cy

    def view(self, margin_px=MG):
        x0, y0 = self.world(-margin_px + MG, -margin_px + MG)
        x1, y1 = self.world(W + MG + margin_px, H + MG + margin_px)
        return float(x0), float(y0), float(x1), float(y1)

    def visible(self, x, y, r):
        x0, y0, x1, y1 = self.view()
        return x + r > x0 and x - r < x1 and y + r > y0 and y - r < y1

    def sigma_px(self, d):
        return max(0.6, self.s * math.sqrt(self.res ** 2 + (self.kdof * d) ** 2))


# ------------------------------------------------------------------------------------------ tela
class Canvas:
    """Accumula OPD (nm) e densità ottica (3 canali) per strati di profondità."""

    def __init__(self, cam):
        self.cam = cam
        self.opd = [None] * NS
        self.od = [None] * NS
        self.bb = [None] * NS

    def slab_weights(self, z):
        d = abs(z - self.cam.zf)
        if self.cam.defocus:
            d = math.sqrt(d * d + self.cam.defocus ** 2)
        if d >= SLAB_D[-1]:
            return ((NS - 1, 1.0),)
        i = int(np.searchsorted(SLAB_D, d, side='right')) - 1
        f = (d - SLAB_D[i]) / (SLAB_D[i + 1] - SLAB_D[i])
        if f < 0.02:
            return ((i, 1.0),)
        if f > 0.98:
            return ((i + 1, 1.0),)
        return ((i, 1.0 - f), (i + 1, f))

    def _grow(self, i, x0, y0, x1, y1):
        b = self.bb[i]
        self.bb[i] = [x0, y0, x1, y1] if b is None else [min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1)]

    def add(self, z, x0, y0, opd=None, od=None, odc=None, scale=1.0):
        """Somma un patch (in px della tela, angolo x0,y0). opd: (h,w) nm. od: (h,w) scalare per il colore
        odc (3,) oppure (h,w,3)."""
        ref = opd if opd is not None else od
        h, w = ref.shape[:2]
        X0, Y0 = max(0, x0), max(0, y0)
        X1, Y1 = min(CW, x0 + w), min(CH, y0 + h)
        if X1 <= X0 or Y1 <= Y0:
            return
        sx, sy = X0 - x0, Y0 - y0
        for i, wt in self.slab_weights(z):
            wt *= scale
            if opd is not None:
                if self.opd[i] is None:
                    self.opd[i] = np.zeros((CH, CW), np.float32)
                self.opd[i][Y0:Y1, X0:X1] += wt * opd[sy:sy + Y1 - Y0, sx:sx + X1 - X0]
            if od is not None:
                if self.od[i] is None:
                    self.od[i] = np.zeros((CH, CW, 3), np.float32)
                p = od[sy:sy + Y1 - Y0, sx:sx + X1 - X0]
                if p.ndim == 2:
                    p = p[..., None] * np.asarray(odc, np.float32)[None, None, :]
                self.od[i][Y0:Y1, X0:X1] += wt * p
            self._grow(i, X0, Y0, X1, Y1)

    def add_full(self, z, opd=None, od=None):
        """Mappe a tela intera."""
        for i, wt in self.slab_weights(z):
            if opd is not None:
                if self.opd[i] is None:
                    self.opd[i] = np.zeros((CH, CW), np.float32)
                self.opd[i] += wt * opd
            if od is not None:
                if self.od[i] is None:
                    self.od[i] = np.zeros((CH, CW, 3), np.float32)
                self.od[i] += wt * od
            self._grow(i, 0, 0, CW, CH)

    def collapse(self):
        """Sfoca ogni strato e somma. Restituisce (opd, od) a tela intera."""
        opd = np.zeros((CH, CW), np.float32)
        od = np.zeros((CH, CW, 3), np.float32)
        for i in range(NS):
            if self.bb[i] is None:
                continue
            sig = self.cam.sigma_px(SLAB_D[i])
            m = int(3 * sig) + 2
            x0, y0, x1, y1 = self.bb[i]
            x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(CW, x1 + m), min(CH, y1 + m)
            if self.opd[i] is not None:
                opd[y0:y1, x0:x1] += gblur(self.opd[i][y0:y1, x0:x1], sig)
            if self.od[i] is not None:
                od[y0:y1, x0:x1] += gblur(self.od[i][y0:y1, x0:x1], sig)
        return opd, od


def gblur(img, sigma):
    if sigma < 0.3:
        return img
    if sigma <= 4.0:
        return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    f = max(2, int(sigma / 2.0))
    h, w = img.shape[:2]
    sw, sh = max(1, w // f), max(1, h // f)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    s2 = math.sqrt(max(sigma * sigma / (f * f) - 0.25, 0.3))
    small = cv2.GaussianBlur(small, (0, 0), s2, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# ------------------------------------------------------------------------------------------ primitive
def _box(cam, cx, cy, ex, ey, pad=2):
    x0 = int(math.floor(cx - ex)) - pad
    y0 = int(math.floor(cy - ey)) - pad
    x1 = int(math.ceil(cx + ex)) + pad + 1
    y1 = int(math.ceil(cy + ey)) + pad + 1
    x0, y0 = max(x0, -200), max(y0, -200)
    x1, y1 = min(x1, CW + 200), min(y1, CH + 200)
    return x0, y0, x1, y1


def ellipsoid(cam, c, R, radii, pad=2, want_z=False):
    """Spessore (µm) lungo z di un ellissoide (centro c, assi = colonne di R). -> (x0, y0, T[, zc])."""
    radii = np.asarray(radii, float)
    M = (R / radii ** 2) @ R.T
    Mi = (R * radii ** 2) @ R.T
    s = cam.s
    cx, cy = cam.px(c[0], c[1])
    x0, y0, x1, y1 = _box(cam, float(cx), float(cy), math.sqrt(Mi[0, 0]) * s, math.sqrt(Mi[1, 1]) * s, pad)
    if x1 <= x0 or y1 <= y0 or x1 < 0 or y1 < 0 or x0 > CW or y0 > CH:
        return None
    dx = ((np.arange(x0, x1, dtype=np.float32) + 0.5 - cx) / s)[None, :]
    dy = ((np.arange(y0, y1, dtype=np.float32) + 0.5 - cy) / s)[:, None]
    qa = M[2, 2]
    qb = M[0, 2] * dx + M[1, 2] * dy
    qc = M[0, 0] * dx * dx + 2 * M[0, 1] * dx * dy + M[1, 1] * dy * dy - 1.0
    disc = qb * qb - qa * qc
    T = ((2.0 / qa) * np.sqrt(np.maximum(disc, 0.0))).astype(np.float32)
    if want_z:
        return x0, y0, T, (c[2] - qb / qa).astype(np.float32)
    return x0, y0, T


def sphere(cam, c, r, pad=2):
    return ellipsoid(cam, c, np.eye(3), (r, r, r), pad)


def tube(cam, P, w, h, su=False, cap=True):
    """Corpo allungato lungo la linea mediana P (N,2 µm) con semilarghezza w(N) e semispessore h(N)
    (sezione ellittica). Per ogni pixel si usa il punto più vicino della linea mediana e il raggio
    interpolato lì (cilindro generalizzato): niente rigonfiamenti dove il raggio cambia in fretta.
    -> (x0, y0, T[, S, U]) con S = indice frazionario lungo i punti (0..N-1) e U = posizione laterale
    normalizzata (-1..1)."""
    P = np.asarray(P, np.float64)
    w = np.asarray(w, np.float64)
    h = np.asarray(h, np.float64)
    s = cam.s
    px, py = cam.px(P[:, 0], P[:, 1])
    wm = float(w.max()) * s
    x0, y0, x1, y1 = _box(cam, 0.5 * (px.min() + px.max()), 0.5 * (py.min() + py.max()),
                          0.5 * (px.max() - px.min()) + wm, 0.5 * (py.max() - py.min()) + wm, 2)
    if x1 <= x0 or y1 <= y0 or x1 < 0 or y1 < 0 or x0 > CW or y0 > CH:
        return None
    T = np.zeros((y1 - y0, x1 - x0), np.float32)
    D = np.full((y1 - y0, x1 - x0), np.inf, np.float32)
    if su:
        S = np.zeros_like(T)
        U = np.zeros_like(T)
    n = len(P)
    ws = w * s
    for i in range(n - 1):
        ax, ay, bx, by = px[i], py[i], px[i + 1], py[i + 1]
        ra, rb = ws[i], ws[i + 1]
        rm = max(ra, rb) + 1
        bx0 = max(x0, int(math.floor(min(ax, bx) - rm)) - 1)
        bx1 = min(x1, int(math.ceil(max(ax, bx) + rm)) + 2)
        by0 = max(y0, int(math.floor(min(ay, by) - rm)) - 1)
        by1 = min(y1, int(math.ceil(max(ay, by) + rm)) + 2)
        if bx1 <= bx0 or by1 <= by0:
            continue
        X = np.arange(bx0, bx1, dtype=np.float32)[None, :] + 0.5
        Y = np.arange(by0, by1, dtype=np.float32)[:, None] + 0.5
        abx, aby = bx - ax, by - ay
        L2 = abx * abx + aby * aby + 1e-9
        t = ((X - ax) * abx + (Y - ay) * aby) / L2
        tc = np.clip(t, 0.0, 1.0)
        ddx = X - (ax + tc * abx)
        ddy = Y - (ay + tc * aby)
        d2 = ddx * ddx + ddy * ddy
        rr = ra + (rb - ra) * tc
        hh = h[i] + (h[i + 1] - h[i]) * tc
        q = 1.0 - d2 / np.maximum(rr * rr, 1e-6)
        th = (2.0 * hh * np.sqrt(np.maximum(q, 0.0))).astype(np.float32)
        sl = (slice(by0 - y0, by1 - y0), slice(bx0 - x0, bx1 - x0))
        closer = d2 < D[sl]
        D[sl] = np.where(closer, d2, D[sl])
        T[sl] = np.where(closer, th, T[sl])
        if su:
            sgn = np.sign(abx * ddy - aby * ddx)
            S[sl] = np.where(closer, i + tc, S[sl])
            U[sl] = np.where(closer, sgn * np.sqrt(d2) / np.maximum(rr, 1e-6), U[sl])
    if su:
        return x0, y0, T, S, U
    return x0, y0, T


def splat_patch(xs, ys, wts, pad=3):
    """Somma bilineare di punti (px della tela) in un patch. -> (x0, y0, img) o None."""
    xs = np.asarray(xs, np.float64).ravel()
    ys = np.asarray(ys, np.float64).ravel()
    if xs.size == 0:
        return None
    wts = np.broadcast_to(np.asarray(wts, np.float64), xs.shape).ravel()
    m = (xs > -150) & (xs < CW + 150) & (ys > -150) & (ys < CH + 150)
    if not m.any():
        return None
    xs, ys, wts = xs[m], ys[m], wts[m]
    x0 = int(math.floor(xs.min())) - pad
    y0 = int(math.floor(ys.min())) - pad
    w = int(math.ceil(xs.max())) + pad + 2 - x0
    h = int(math.ceil(ys.max())) + pad + 2 - y0
    xi = np.floor(xs).astype(np.int64)
    yi = np.floor(ys).astype(np.int64)
    fx = xs - xi
    fy = ys - yi
    xi -= x0
    yi -= y0
    acc = np.zeros(h * w, np.float64)
    for dx, dy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        acc += np.bincount((yi + dy) * w + (xi + dx), weights=wts * ww, minlength=h * w)
    return x0, y0, acc.reshape(h, w).astype(np.float32)


def blur_patch(p, sigma):
    """Sfoca un patch (x0,y0,img) allargandolo per non tagliare la gaussiana."""
    if p is None:
        return None
    x0, y0, img = p
    m = int(3 * sigma) + 2
    img = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
    return x0 - m, y0 - m, gblur(img, sigma)


def granules(cv, z, X, Y, r_um, dn=0.06, od=None, odc=None, sharp=1.0):
    """Granuli sferici di raggio ~r (µm) in posizioni mondo X,Y: splat + sfocatura alla loro dimensione.
    OPD integrato = volume·Δn; profilo gaussiano con sigma ≈ 0,55 r."""
    cam = cv.cam
    px, py = cam.px(X, Y)
    s = cam.s
    r_um = np.broadcast_to(np.asarray(r_um, np.float64), np.shape(X))
    vol = (4.0 / 3.0) * math.pi * r_um ** 3
    # peso in nm·px²
    wts = vol * dn * 1000.0 * s * s
    sig = max(0.45, 0.55 * float(np.mean(r_um)) * s * sharp)
    p = blur_patch(splat_patch(px, py, wts), sig)
    if p is None:
        return
    x0, y0, img = p
    if od is not None:
        # densità ottica: proporzionale allo spessore medio del granulo (≈ volume / area)
        ow = vol * float(od) * s * s
        q = blur_patch(splat_patch(px, py, ow), sig)
        cv.add(z, x0, y0, opd=img, od=q[2] if q is not None else None, odc=odc)
    else:
        cv.add(z, x0, y0, opd=img)


def add_shape(cv, z, patch, dn, od=0.0, odc=(1, 1, 1)):
    """Aggiunge uno spessore (µm) come OPD = Δn·T e, se richiesto, assorbimento ∝ T."""
    if patch is None:
        return
    x0, y0, T = patch[:3]
    opd = T * np.float32(dn * 1000.0)
    if od:
        cv.add(z, x0, y0, opd=opd, od=T * np.float32(od), odc=odc)
    else:
        cv.add(z, x0, y0, opd=opd)


# ------------------------------------------------------------------------------------------ ottica DIC
def _cmf(lam):
    def g(l, mu, s1, s2):
        s = np.where(l < mu, s1, s2)
        return np.exp(-0.5 * ((l - mu) / s) ** 2)
    xb = 1.056 * g(lam, 599.8, 37.9, 31.0) + 0.362 * g(lam, 442.0, 16.0, 26.7) - 0.065 * g(lam, 501.1, 20.4, 26.2)
    yb = 0.821 * g(lam, 568.8, 46.9, 40.5) + 0.286 * g(lam, 530.9, 16.3, 31.1)
    zb = 1.217 * g(lam, 437.0, 11.8, 36.0) + 0.681 * g(lam, 459.0, 26.0, 13.8)
    return np.stack([xb, yb, zb], 1)


XYZ2RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
LUT_MAX = 2400
_LUTS = {}


def dic_lut(eps=0.05, sat=0.80, lamp_T=3200.0):
    key = (round(eps, 4), round(sat, 3), lamp_T)
    if key in _LUTS:
        return _LUTS[key]
    lam = np.arange(380, 781, 4.0)
    cmf = _cmf(lam)
    L = lam ** -5 / (np.exp(1.4388e7 / (lam * lamp_T)) - 1)
    L /= L.max()
    white = XYZ2RGB @ (L[:, None] * cmf).sum(0)
    G = np.arange(0, LUT_MAX + 1, 1.0)
    I = L[None, :] * (np.sin(np.pi * G[:, None] / lam[None, :]) ** 2 + eps)
    rgb = (I @ cmf) @ XYZ2RGB.T / white[None, :]
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    rgb = lum[:, None] + (rgb - lum[:, None]) * sat
    rgb = np.maximum(rgb, 0.0).astype(np.float32)
    _LUTS[key] = rgb
    return rgb


def srgb_encode(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def srgb_decode(x):
    x = np.asarray(x, np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


class Field:
    """Campi lentamente variabili dello strumento (illuminazione, ritardo di fondo), per inquadratura."""

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.xn = (xx - W / 2) / (W / 2)
        self.yn = (yy - H / 2) / (W / 2)
        r2 = ((xx - W * 0.52) / (W * 0.62)) ** 2 + ((yy - H * 0.47) / (W * 0.62)) ** 2
        vig = np.clip(1.0 - 0.38 * r2 - 0.10 * r2 ** 2, 0.3, 1.0)
        n1 = rng.normal(0, 1, (H // 70 + 3, W // 70 + 3)).astype(np.float32)
        n1 = cv2.resize(cv2.GaussianBlur(n1, (0, 0), 1.3), (W, H), interpolation=cv2.INTER_CUBIC)
        n2 = rng.normal(0, 1, (H // 160 + 3, W // 160 + 3)).astype(np.float32)
        n2 = cv2.resize(cv2.GaussianBlur(n2, (0, 0), 1.0), (W, H), interpolation=cv2.INTER_CUBIC)
        self.vig = vig * (1 + 0.025 * n1)
        self.gnoise = n2 / (np.abs(n2).max() + 1e-6)
        self.n1 = n1 / (np.abs(n1).max() + 1e-6)


def develop_dic(cv, field, extra_od=None):
    """Tela -> immagine lineare RGB (H,W,3)."""
    cam = cv.cam
    opd, od = cv.collapse()
    o = opd[MG - 1:MG + H + 1, MG - 1:MG + W + 1]
    gx = 0.5 * (o[1:-1, 2:] - o[1:-1, :-2])
    gy = 0.5 * (o[2:, 1:-1] - o[:-2, 1:-1])
    ux, uy = math.cos(cam.shear_ang), math.sin(cam.shear_ang)
    dG = (cam.shear * cam.s) * (ux * gx + uy * gy)
    G = dG + np.float32(cam.G0)
    gxg, gyg = cam.Ggrad
    if gxg or gyg:
        G += field.xn * np.float32(gxg) + field.yn * np.float32(gyg)
    if cam.Gnoise:
        G += field.gnoise * np.float32(cam.Gnoise)
    lut = dic_lut(cam.eps, cam.sat)
    idx = np.clip(G + 0.5, 0, LUT_MAX).astype(np.int32)
    rgb = lut[idx]
    # guadagno della camera: lo sfondo (Γ0) al livello di riferimento (canale massimo 0,92)
    g0 = lut[int(round(cam.G0))]
    gain = 0.92 / max(float(g0.max()), 1e-6) * cam.gain
    rgb *= np.float32(gain)
    odv = od[MG:MG + H, MG:MG + W]
    if extra_od is not None:
        odv = odv + extra_od
    rgb *= np.exp(-odv)
    rgb *= (field.vig * np.float32(cam.illum))[..., None]
    if cam.tint != (1.0, 1.0, 1.0):
        rgb *= np.asarray(cam.tint, np.float32)[None, None, :]
    return rgb


def finish(rgb, fi, grain=1.0):
    """Rumore del sensore, curva di risposta, 8 bit."""
    rng = np.random.default_rng(90_000 + fi)
    lum = rng.standard_normal((H, W, 1), dtype=np.float32)
    chrom = rng.standard_normal((H, W, 3), dtype=np.float32)
    I = np.clip(rgb, 0, None)
    I = I + (0.006 + 0.012 * np.sqrt(np.clip(I, 0, 1))) * (0.7 * lum + 0.45 * chrom) * np.float32(grain)
    out = srgb_encode(I)
    return (out * 255 + 0.5).astype(np.uint8)
