"""Interfaccia Python del renderer volumetrico (vr.c), compilato al primo uso."""
import ctypes
import hashlib
import math
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'vr.c')
BUILD = os.path.join(HERE, '_build')
SPN = 20
NCH = 12


def _lib():
    src = open(SRC, 'rb').read()
    tag = hashlib.sha1(src).hexdigest()[:12]
    so = os.path.join(BUILD, 'vr_%s.so' % tag)
    if not os.path.exists(so):
        os.makedirs(BUILD, exist_ok=True)
        tmp = so + '.tmp%d' % os.getpid()
        subprocess.check_call(['gcc', '-O3', '-march=native', '-ffast-math', '-fopenmp', '-fPIC', '-shared',
                               '-o', tmp, SRC])
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    lib.render.restype = None
    lib.render.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                           ctypes.c_void_p, ctypes.c_void_p]
    return lib


_LIB = None


class CObj(ctypes.Structure):
    _fields_ = [('g1', ctypes.c_void_p), ('g2', ctypes.c_void_p), ('spine', ctypes.c_void_p),
                ('nx', ctypes.c_int), ('ny', ctypes.c_int), ('nz', ctypes.c_int), ('nc', ctypes.c_int),
                ('ns', ctypes.c_int), ('pad0', ctypes.c_int),
                ('h', ctypes.c_float), ('ox', ctypes.c_float), ('oy', ctypes.c_float), ('oz', ctypes.c_float),
                ('wa', ctypes.c_float), ('wb', ctypes.c_float),
                ('wia', ctypes.c_float), ('wib', ctypes.c_float),
                ('R', ctypes.c_float * 9), ('T', ctypes.c_float * 3), ('S', ctypes.c_float),
                ('bc', ctypes.c_float * 3), ('br', ctypes.c_float),
                ('ca', ctypes.c_float * 3), ('cb', ctypes.c_float * 3), ('cr', ctypes.c_float),
                ('carve', ctypes.c_float * 4), ('carve2', ctypes.c_float * 4),
                ('mat', ctypes.c_float * 64)]


# ----------------------------------------------------------------------------- materiali

MAT_KEYS = {
    'kmem': (0, 1), 'cmem': (1, 3), 'ksc': (4, 1), 'csc': (5, 3), 'kim': (8, 1), 'cim': (9, 3),
    'kref': (12, 1), 'cref': (13, 3), 'a0': (16, 1), 'aamb': (17, 3), 'adark': (20, 3),
    'kspec': (23, 1), 'pspec': (24, 1), 'wb': (25, 1), 'ln': (26, 1), 'ktint': (27, 1), 'ctint': (28, 3),
    'fade': (31, 1), 'kcil': (32, 1), 'ccil': (33, 3), 'cilk': (36, 1), 'cilw': (37, 1), 'cilt': (38, 1),
    'aniso': (39, 1), 'a0rgb': (40, 3), 'f0': (43, 1), 'pang': (44, 1), 'wbi': (45, 1), 'gs': (46, 1),
    'gr': (47, 1), 'kfill': (48, 1), 'cfill': (49, 3), 'stepin': (52, 1), 'gseed': (53, 1),
    'kspec2': (54, 1), 'pspec2': (55, 1), 'krim': (56, 1),
}

MAT_DEFAULT = dict(kmem=1.0, cmem=(1.0, 0.97, 0.92), ksc=0.6, csc=(0.85, 0.9, 1.0), kim=0.5,
                   cim=(1.0, 0.95, 0.88), kref=1.5, cref=(1.0, 0.92, 0.75), a0=0.05,
                   aamb=(0.15, 0.45, 1.3), adark=(2.5, 2.7, 3.0), kspec=0.0, pspec=40.0, wb=1.0, ln=20.0,
                   ktint=0.0, ctint=(1.0, 0.8, 0.7), fade=1.0, kcil=0.0, ccil=(0.9, 0.95, 1.0), cilk=0.5,
                   cilw=0.0, cilt=8.0, aniso=0.0, a0rgb=(1.0, 1.0, 1.0), f0=0.08, pang=1.5, wbi=0.0,
                   gs=2.0, gr=0.45, kfill=0.0, cfill=(0.9, 0.92, 1.0), stepin=0.0, gseed=1.0,
                   kspec2=0.0, pspec2=6.0, krim=0.0)


def mat_array(m):
    a = np.zeros(64, np.float32)
    d = dict(MAT_DEFAULT)
    d.update(m)
    for k, v in d.items():
        i, n = MAT_KEYS[k]
        if n == 1:
            a[i] = float(v)
        else:
            a[i:i + n] = np.asarray(v, np.float32)
    return a


# ----------------------------------------------------------------------------- griglie

class Grid:
    """Griglia nello spazio di riposo: data[nz, ny, nx, nc], voxel h, origine (x, y, z) del voxel 0."""

    def __init__(self, data, h, origin):
        self.data = np.ascontiguousarray(data, np.float32)
        self.h = float(h)
        self.origin = np.asarray(origin, np.float64)
        self.nz, self.ny, self.nx, self.nc = self.data.shape

    @property
    def extent(self):
        o = self.origin
        return o, o + self.h * (np.array([self.nx, self.ny, self.nz]) - 1)

    def tight(self, margin):
        """Riquadro dei voxel con distanza < margin (memorizzato)."""
        key = round(float(margin), 3)
        if not hasattr(self, '_tight'):
            self._tight = {}
        if key not in self._tight:
            m = self.data[..., 0] < margin
            if not m.any():
                lo, hi = self.extent
            else:
                iz = np.nonzero(m.any(axis=(1, 2)))[0]
                iy = np.nonzero(m.any(axis=(0, 2)))[0]
                ix = np.nonzero(m.any(axis=(0, 1)))[0]
                lo = self.origin + self.h * np.array([ix[0] - 1, iy[0] - 1, iz[0] - 1])
                hi = self.origin + self.h * np.array([ix[-1] + 1, iy[-1] + 1, iz[-1] + 1])
            self._tight[key] = (lo, hi)
        return self._tight[key]


def rotation(axis, ang):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(ang), math.sin(ang)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def make_spine(P, zr, sx=None, sy=None, n0=(1.0, 0.0, 0.0), twist=None):
    """Spina dorsale: posizioni P (n,3) nello spazio locale deformato, coordinate di riposo zr (n,),
    scale della sezione sx, sy; sistema di riferimento a trasporto parallelo dal vettore n0."""
    P = np.asarray(P, np.float64)
    n = len(P)
    zr = np.asarray(zr, np.float64)
    sx = np.ones(n) if sx is None else np.broadcast_to(np.asarray(sx, np.float64), (n,))
    sy = np.ones(n) if sy is None else np.broadcast_to(np.asarray(sy, np.float64), (n,))
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.zeros_like(P)
    v = np.asarray(n0, float)
    v = v - T[0] * np.dot(v, T[0])
    N[0] = v / np.linalg.norm(v)
    for i in range(1, n):
        b = np.cross(T[i - 1], T[i])
        sb = np.linalg.norm(b)
        if sb > 1e-9:
            ang = math.atan2(sb, np.dot(T[i - 1], T[i]))
            N[i] = rotation(b / sb, ang) @ N[i - 1]
        else:
            N[i] = N[i - 1]
        N[i] -= T[i] * np.dot(N[i], T[i])
        N[i] /= np.linalg.norm(N[i])
    B = np.cross(T, N)
    if twist is not None:
        tw = np.broadcast_to(np.asarray(twist, float), (n,))
        c, s = np.cos(tw)[:, None], np.sin(tw)[:, None]
        N, B = c * N + s * B, -s * N + c * B
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    seg = np.append(seg, seg[-1])
    dz = np.gradient(zr)
    ds = np.gradient(np.concatenate([[0], np.cumsum(seg[:-1])]))
    sz = dz / np.maximum(ds, 1e-9)
    sp = np.zeros((n, SPN), np.float32)
    sp[:, 0:3] = P
    sp[:, 3:6] = T
    sp[:, 6:9] = N
    sp[:, 9:12] = B
    sp[:, 12] = zr
    sp[:, 13] = sx
    sp[:, 14] = sy
    sp[:, 15] = sz
    sp[:, 16] = seg
    return sp


def straight_spine(z0, z1, n=64):
    z = np.linspace(z0, z1, n)
    P = np.stack([np.zeros(n), np.zeros(n), z], 1)
    return make_spine(P, z)


class Obj:
    """Un oggetto da disegnare: griglia (o due, fuse con peso w = wa + wb*z), spina, posa, materiale."""

    def __init__(self, grid, mat, grid2=None, wa=0.0, wb=0.0, spine=None, R=None, T=(0, 0, 0), S=1.0,
                 carve=None, carve2=None, rmax=None, wia=None, wib=None):
        self.grid, self.grid2 = grid, grid2
        self.wa, self.wb = wa, wb
        # pesi per i canali interni: se non dati, gli stessi della forma
        self.wia = wa if wia is None else wia
        self.wib = wb if wib is None else wib
        self.spine = None if spine is None else np.ascontiguousarray(spine, np.float32)
        self.R = np.eye(3) if R is None else np.asarray(R, float)
        self.T = np.asarray(T, float)
        self.S = float(S)
        self.carve = carve
        self.carve2 = carve2
        self.mat = mat_array(mat)
        self.rmax = rmax

    def margin(self):
        m = self.mat
        cil = m[MAT_KEYS['cilt'][0]] if m[MAT_KEYS['kcil'][0]] > 0 else 0.0
        return 2.7 * m[MAT_KEYS['wb'][0]] + cil + self.grid.h

    def bound(self):
        """Sfera e capsula di ingombro nel mondo: (centro, raggio, a, b, raggio della capsula)."""
        lo, hi = self.grid.tight(self.margin())
        if self.carve is not None or self.carve2 is not None:
            lo, hi = self.grid.extent
        if self.spine is None or len(self.spine) < 2:
            c = 0.5 * (lo + hi)
            r = 0.5 * np.linalg.norm(hi - lo)
            ext = hi - lo
            ax = int(np.argmax(ext))
            a = c.copy()
            b = c.copy()
            a[ax] = lo[ax]
            b[ax] = hi[ax]
            cr = 0.5 * float(np.linalg.norm(np.delete(ext, ax)))
        else:
            sp = self.spine
            zr = sp[:, 12]
            # solo il tratto di spina che corrisponde al riquadro (per le parti piccole di un corpo)
            sel = (zr >= lo[2] - 2 * self.grid.h) & (zr <= hi[2] + 2 * self.grid.h)
            i = np.nonzero(sel)[0]
            if len(i) == 0:
                i = np.array([int(np.argmin(np.abs(zr - 0.5 * (lo[2] + hi[2]))))])
            i0, i1 = max(int(i[0]) - 1, 0), min(int(i[-1]) + 1, len(sp) - 1)
            spp = sp[i0:i1 + 1]
            P = spp[:, 0:3].astype(np.float64)
            ex = max(abs(lo[0]), abs(hi[0])) * float(np.max(spp[:, 13]))
            ey = max(abs(lo[1]), abs(hi[1])) * float(np.max(spp[:, 14]))
            rad = math.hypot(ex, ey)
            szmin = max(1e-6, float(np.min(np.abs(sp[:, 15]))))
            over = max(0.0, zr[0] - lo[2], hi[2] - zr[-1]) / szmin
            pmin, pmax = P.min(0), P.max(0)
            c = 0.5 * (pmin + pmax)
            r = 0.5 * np.linalg.norm(pmax - pmin) + rad + over
            a, b = P[0].copy(), P[-1].copy()
            ab = b - a
            L2 = float(ab @ ab)
            if L2 > 1e-12:
                tt = np.clip((P - a) @ ab / L2, 0, 1)
                dev = float(np.max(np.linalg.norm(P - (a + tt[:, None] * ab), axis=1)))
            else:
                dev = 0.0
            cr = dev + rad + over
        if self.rmax is not None:
            r = min(r, self.rmax)
        f = lambda p: self.R @ (np.asarray(p) * self.S) + self.T
        return f(c), r * self.S * 1.02, f(a), f(b), cr * self.S * 1.02

    def to_c(self, c):
        g = self.grid
        c.g1 = g.data.ctypes.data
        c.g2 = self.grid2.data.ctypes.data if self.grid2 is not None else None
        if self.grid2 is not None:
            assert self.grid2.data.shape == g.data.shape
        c.spine = self.spine.ctypes.data if self.spine is not None else None
        c.nx, c.ny, c.nz, c.nc = g.nx, g.ny, g.nz, g.nc
        c.ns = 0 if self.spine is None else len(self.spine)
        c.h = g.h
        c.ox, c.oy, c.oz = g.origin
        c.wa, c.wb = self.wa, self.wb
        c.wia, c.wib = self.wia, self.wib
        c.R[:] = [float(x) for x in self.R.reshape(-1)]
        c.T[:] = [float(x) for x in self.T]
        c.S = self.S
        bc, br, ca, cb, cr = self.bound()
        c.bc[:] = [float(x) for x in bc]
        c.br = float(br)
        c.ca[:] = [float(x) for x in ca]
        c.cb[:] = [float(x) for x in cb]
        c.cr = float(cr)
        c.carve[:] = list(self.carve) if self.carve is not None else [0, 0, 0, 0]
        c.carve2[:] = list(self.carve2) if self.carve2 is not None else [0, 0, 0, 0]
        c.mat[:] = [float(x) for x in self.mat]


class Camera:
    def __init__(self, pos, target, up=(0, 1, 0), fov=18.0, light=(-0.4, 0.6, 0.7), ppx=0.5, ppy=0.5):
        self.pos = np.asarray(pos, float)
        self.target = np.asarray(target, float)
        f = self.target - self.pos
        self.fwd = f / np.linalg.norm(f)
        r = np.cross(self.fwd, np.asarray(up, float))
        self.right = r / np.linalg.norm(r)
        self.up = np.cross(self.right, self.fwd)
        self.tanh = math.tan(math.radians(fov) / 2)
        # luce: espressa nel sistema della camera (x destra, y su, z verso lo spettatore)
        l = np.asarray(light, float)
        l = l / np.linalg.norm(l)
        self.light = l[0] * self.right + l[1] * self.up - l[2] * self.fwd
        self.ppx, self.ppy = ppx, ppy

    def array(self, W, H, seed=0, stepk=0.6):
        a = np.zeros(24, np.float32)
        a[0:3] = self.pos
        a[3:6] = self.right
        a[6:9] = self.up
        a[9:12] = self.fwd
        a[12] = self.tanh
        a[13] = W / H
        a[14:17] = self.light
        a[17] = seed % 16777216
        a[18] = self.ppx
        a[19] = self.ppy
        a[20] = stepk
        return a

    def project(self, p, W, H):
        """Coordinate pixel di un punto del mondo."""
        d = np.asarray(p, float) - self.pos
        z = d @ self.fwd
        x = d @ self.right / (z * self.tanh * W / H)
        y = d @ self.up / (z * self.tanh)
        return ((x + 1) / 2 + (self.ppx - 0.5)) * W, ((1 - y) / 2 + (self.ppy - 0.5)) * H, z

    def pixel_size(self, dist, H):
        """Dimensione nel mondo di un pixel alla distanza data."""
        return 2 * dist * self.tanh / H


def render(objs, cam, W, H, seed=0, stepk=0.6, count=False):
    global _LIB
    if _LIB is None:
        _LIB = _lib()
    n = len(objs)
    arr = (CObj * max(n, 1))()
    for i, o in enumerate(objs):
        o.to_c(arr[i])
    rgb = np.zeros((H, W, 3), np.float32)
    dep = np.zeros((H, W), np.float32)
    ca = cam.array(W, H, seed, stepk)
    ca[21] = 1.0 if count else 0.0
    _LIB.render(ctypes.addressof(arr), n, ca.ctypes.data, W, H, rgb.ctypes.data, dep.ctypes.data)
    return rgb, dep


def spine_forward(sp, pts):
    """Dallo spazio di riposo (n,3) a quello locale deformato, seguendo la spina (zr crescente)."""
    pts = np.atleast_2d(np.asarray(pts, np.float64))
    zr = sp[:, 12].astype(np.float64)
    i = np.clip(np.searchsorted(zr, pts[:, 2]) - 1, 0, len(zr) - 2)
    f = ((pts[:, 2] - zr[i]) / np.maximum(zr[i + 1] - zr[i], 1e-9))[:, None]
    s64 = sp.astype(np.float64)

    def lerp(a, b):
        return s64[i, a:b] + f * (s64[i + 1, a:b] - s64[i, a:b])
    P, T, N, Bv = lerp(0, 3), lerp(3, 6), lerp(6, 9), lerp(9, 12)
    sx, sy, sz = lerp(13, 14), lerp(14, 15), lerp(15, 16)
    dz = pts[:, 2:3] - (zr[i][:, None] + f * (zr[i + 1] - zr[i])[:, None])
    return P + N * (pts[:, 0:1] * sx) + Bv * (pts[:, 1:2] * sy) + T * dz / np.maximum(np.abs(sz), 1e-6)


def frame_at(sp, z):
    """Posizione e assi (T, N, B) della spina alla quota di riposo z."""
    zr = sp[:, 12].astype(np.float64)
    i = int(np.clip(np.searchsorted(zr, z) - 1, 0, len(zr) - 2))
    f = (z - zr[i]) / max(zr[i + 1] - zr[i], 1e-9)
    v = sp[i].astype(np.float64) + f * (sp[i + 1].astype(np.float64) - sp[i].astype(np.float64))
    T = v[3:6] / np.linalg.norm(v[3:6])
    N = v[6:9] - T * np.dot(v[6:9], T)
    N /= np.linalg.norm(N)
    return v[0:3], T, N, np.cross(T, N)


def crossfade(g1, g2, w, mat, **kw):
    """Passaggio fra due griglie con la stessa forma esterna fusa (peso w) e l'interno in dissolvenza:
    due oggetti con dissolvenze complementari. kw: spine, R, T, S, ..."""
    out = []
    fade = mat.get('fade', 1.0)
    if w < 0.999:
        out.append(Obj(g1, dict(mat, fade=fade * (1 - w)), grid2=g2, wa=w, wb=0.0, wia=0.0, wib=0.0, **kw))
    if w > 0.001:
        out.append(Obj(g2, dict(mat, fade=fade * w), grid2=g1, wa=1 - w, wb=0.0, wia=0.0, wib=0.0, **kw))
    return out
