#!/usr/bin/env python3
"""
Echinococcus granulosus (sensu stricto), adulto vivo: rendering 3D path-traced
con Blender/Cycles usato come modulo Python (pip install bpy).

Il verme è ripreso come in un liquido di coltura, su fondo scuro, con la camera
che gli gira intorno (un giro completo nella durata del video) mentre lui si
contrae e si piega appena, gira lo scolice e muove le ventose.

Tutta la geometria è definita in "coordinate del corpo" (s, u, v):
  s  ascissa lungo l'asse (mm) dall'apice del rostello all'estremità posteriore
  u  asse laterale (larghezza; i pori genitali stanno sui margini ±u)
  v  asse dorso-ventrale (spessore)
A ogni fotogramma una linea d'asse deformabile (allungamento, curvature,
torsione) porta queste coordinate nello spazio del mondo: corpo, organi
interni, uova e uncini si muovono insieme.

Misure (vedi FONTI_echinococcus.md):
  * corpo, segmenti, scolice, ventose, collo, testicoli, sacco del cirro,
    ovario, vitellogeno, ricettacolo, uova: medie degli adulti in vivo di
    Sadjjadi et al. 2019 (E. granulosus s.s. G1 da cane sperimentale);
  * uncini: numero, disposizione alternata e rapporto lama/lunghezza da
    Eslami et al. 2016 (protoscolici s.s.); dimensioni assolute scalate verso
    l'alto perché gli uncini dell'adulto sono più grandi (stima);
  * spessore dorso-ventrale, colore, ottica dei tessuti e tutto il movimento
    (ampiezze e periodi) sono stime, non misure.

Uso:
  python3 render_echinococcus.py --preview 0,150,300,450 --res 960x540 --samples 32
  python3 render_echinococcus.py --frames frames_echino            # tutti i fotogrammi
  python3 render_echinococcus.py --encode frames_echino --video echinococcus_orbita.mp4
"""
import argparse
import math
import os
import subprocess
import sys
import time

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from skimage.measure import marching_cubes

import bpy

TAU = 2 * math.pi
FPS = 30
SECONDS = 20.0

# ------------------------------------------------------------ morfologia (mm)
# Sadjjadi et al. 2019, adulti in vivo (media): lunghezza 2.40, larghezza max
# 0.470, immatura 0.237 x 0.211, matura 0.553 x 0.293, gravida 1.198 x 0.470,
# scolice largo 0.232, ventose 0.107 x 0.099, collo 0.278 (minimo 0.134),
# 3-4 segmenti (media 3.9). Fissati (FAAL): da vivo un po' più distesi.
S_SCOLEX = 0.24
S_NECK = 0.50
SEGS = [  # (inizio, fine, larghezza iniziale, larghezza finale, spessore/larghezza)
    (0.50, 0.69, 0.160, 0.196, 0.82),   # immatura 1
    (0.69, 0.95, 0.200, 0.236, 0.80),   # immatura 2
    (0.95, 1.51, 0.244, 0.293, 0.76),   # matura
    (1.51, 2.76, 0.250, 0.470, 0.74),   # gravida: attacco stretto, ovoidale (immagini SEM)
]
L = SEGS[-1][1]
S_ANCHOR = 1.40                     # punto del corpo tenuto al centro della scena

# rostello: cupola larga (~58 % dello scolice nelle immagini SEM) con la corona al margine
ORBIT_DEG = 240.0                   # giro della camera in tutta la durata (più lento: si vedono le contrazioni)
ROST_CROWN = 0.064                  # raggio della corona
ROST_H = 0.030                      # altezza della cupola
SUCKER_S = 0.130                    # quota delle ventose
SUCKER_A, SUCKER_B = 0.0535, 0.0495  # semiassi (lungo s, trasversale): 107 x 99 µm
N_HOOK_ROW = 18                     # 2 file alternate -> 36 uncini (29-44)
HOOK_LARGE, HOOK_SMALL = 0.030, 0.022   # mm (stima adulto; larva 23.3 / 18.1 µm)

GP_MATURE = (0.95 + 0.53 * 0.56, +1)   # poro genitale: (s, lato)
GP_GRAVID = (1.51 + 0.60 * 1.25, -1)

N_TESTES = 31                       # 30-32 in vivo


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def window(s, a, b, w):
    return smoothstep(a - w, a + w, s) * (1 - smoothstep(b - w, b + w, s))


# ------------------------------------------------------------ profilo del corpo
def _anterior_profile():
    # dalla corona del rostello all'inizio della prima proglottide (PCHIP).
    # Sotto la corona una leggera strozzatura (le lame sporgono sopra),
    # poi il corpo dello scolice che porta le ventose e si assottiglia nel collo.
    pts = [(ROST_H, ROST_CROWN), (0.040, 0.0645), (0.050, 0.0600), (0.060, 0.0625),
           (0.080, 0.0790), (0.105, 0.0920), (0.130, 0.0975), (0.160, 0.0935),
           (0.190, 0.0830), (0.220, 0.0740), (0.250, 0.0690), (0.320, 0.0665),
           (0.420, 0.0700), (0.480, 0.0770), (0.500, 0.0800), (0.520, 0.0820)]
    return PchipInterpolator([p[0] for p in pts], [p[1] for p in pts])


_ANT = _anterior_profile()

FINE_S = np.linspace(0.0, L, 27601)


def _gravid_halfwidth(x, w0, w1):
    """Proglottide gravida ovoidale: attacco stretto, massima larghezza a ~38 %,
    poi si restringe verso un'estremità smussata (SEM e stereomicroscopio)."""
    up = w0 + (w1 - w0) * np.sin(0.5 * math.pi * np.clip(x / 0.38, 0, 1)) ** 0.75
    down = w1 * (1 - 0.30 * np.clip((x - 0.38) / 0.62, 0, 1) ** 1.6)
    return 0.5 * np.where(x < 0.38, up, down)


def _build_profiles():
    s = FINE_S
    a = np.zeros_like(s)
    # cupola del rostello (ellisse schiacciata)
    dome = s < ROST_H
    a[dome] = ROST_CROWN * np.sqrt(np.clip(1 - ((ROST_H - s[dome]) / ROST_H) ** 2, 0, 1))
    m = (s >= ROST_H) & (s <= 0.52)
    a[m] = _ANT(s[m])
    r_ant = 1.0 - 0.04 * smoothstep(0.10, 0.22, s) - 0.08 * smoothstep(0.22, 0.42, s)
    # strobilo
    strob = np.zeros_like(s)
    rstrob = np.zeros_like(s)
    for i, (s0, s1, w0, w1, rr) in enumerate(SEGS):
        mm = (s >= s0) & (s < s1 + (1e-9 if i == len(SEGS) - 1 else 0))
        x = (s[mm] - s0) / (s1 - s0)
        if i < len(SEGS) - 1:
            # massima larghezza = w1 (dato), un po' dietro la metà; estremi più stretti
            wmax = w1
            bulge = np.clip(1 - ((x - 0.52) / 0.56) ** 2, 0, 1) ** 0.8
            w = (0.50 * wmax + 0.50 * wmax * bulge) / 2
        else:
            w = _gravid_halfwidth(x, w0, w1)
        strob[mm] = w
        rstrob[mm] = rr
    # discontinuità ai confini: rese ripide ma lisce, con un solco sottile
    strob_s = gaussian_filter1d(strob, 0.009 / (s[1] - s[0]))
    rstrob_s = gaussian_filter1d(rstrob, 0.02 / (s[1] - s[0]))
    groove = np.ones_like(s)
    for (s0, s1, *_r) in SEGS[1:]:
        groove *= 1 - 0.10 * np.exp(-((s - s0 - 0.002) / 0.010) ** 2)
    strob_s *= groove
    blend = smoothstep(0.50, 0.53, s)
    a = np.where(s < 0.50, a, a * (1 - blend) + strob_s * blend)
    ratio = r_ant * (1 - smoothstep(0.42, 0.60, s)) + rstrob_s * smoothstep(0.42, 0.60, s)
    # estremità posteriore smussata (quasi tronca)
    e = 0.085
    tail = s > L - e
    u = (s[tail] - (L - e)) / e
    a[tail] *= np.clip(1 - u ** 3, 0, 1) ** 0.42
    b = a * ratio
    # esponente della superellisse: sezione tonda nello scolice, a "cuscino" nello strobilo
    p = 2.0 + 0.15 * smoothstep(0.30, 0.70, s)
    return a, b, p


PROF_A, PROF_B, PROF_P = _build_profiles()


def prof(s):
    s = np.clip(s, 0, L)
    return (np.interp(s, FINE_S, PROF_A), np.interp(s, FINE_S, PROF_B),
            np.interp(s, FINE_S, PROF_P))


def section_point(s, th):
    a, b, p = prof(s)
    c, sn = np.cos(th), np.sin(th)
    u = a * np.sign(c) * np.abs(c) ** (2 / p)
    v = b * np.sign(sn) * np.abs(sn) ** (2 / p)
    return u, v


# ------------------------------------------------------------ mesh helpers
def uv_sphere(nu=10, nv=7):
    th = np.linspace(0, TAU, nu, endpoint=False)
    ph = np.linspace(0, math.pi, nv + 1)[1:-1]
    V = [np.array([0, 0, -1.0])]
    for p in ph:
        for t in th:
            V.append(np.array([math.sin(p) * math.cos(t), math.sin(p) * math.sin(t), -math.cos(p)]))
    V.append(np.array([0, 0, 1.0]))
    V = np.array(V)
    F = []
    for j in range(nu):
        F.append((0, 1 + (j + 1) % nu, 1 + j))
    for i in range(nv - 2):
        for j in range(nu):
            a = 1 + i * nu + j
            b = 1 + i * nu + (j + 1) % nu
            F.append((a, b, b + nu, a + nu))
    top = len(V) - 1
    base = 1 + (nv - 2) * nu
    for j in range(nu):
        F.append((base + j, base + (j + 1) % nu, top))
    return V, F


def merge(parts):
    Vs, Fs, off = [], [], 0
    for V, F in parts:
        Vs.append(V)
        Fs.extend([tuple(i + off for i in f) for f in F])
        off += len(V)
    return np.vstack(Vs), Fs


def rot_from_z(d):
    d = d / np.linalg.norm(d)
    z = np.array([0, 0, 1.0])
    v = np.cross(z, d)
    c = float(np.dot(z, d))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1, -1, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def tube_along(path, radii, nside=10):
    """Tubo chiuso lungo una polilinea (N,3) con raggi (N,)."""
    path = np.asarray(path, float)
    n = len(path)
    T = np.gradient(path, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    ref = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    N = np.cross(T[0], ref); N /= np.linalg.norm(N)
    V, F = [], []
    ang = np.linspace(0, TAU, nside, endpoint=False)
    for i in range(n):
        N = N - np.dot(N, T[i]) * T[i]; N /= np.linalg.norm(N)
        B = np.cross(T[i], N)
        for a in ang:
            V.append(path[i] + radii[i] * (math.cos(a) * N + math.sin(a) * B))
    for i in range(n - 1):
        for j in range(nside):
            a = i * nside + j
            b = i * nside + (j + 1) % nside
            F.append((a, b, b + nside, a + nside))
    V.append(path[0] - T[0] * radii[0] * 0.3)
    V.append(path[-1] + T[-1] * radii[-1] * 0.3)
    c0, c1 = len(V) - 2, len(V) - 1
    for j in range(nside):
        F.append((c0, (j + 1) % nside, j))
        last = (n - 1) * nside
        F.append((last + j, last + (j + 1) % nside, c1))
    return np.array(V), F


def implicit_mesh(blobs, lo, hi, step=0.006, level=0.5, noise=None, rng=None):
    """Isosuperficie di una somma di blob gaussiani ellissoidali.
    blobs: lista di (centro(3), semiassi(3), R 3x3 o None, peso)."""
    lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    nx, ny, nz = np.ceil((hi - lo) / step).astype(int) + 1
    xs = lo[0] + np.arange(nx) * step
    ys = lo[1] + np.arange(ny) * step
    zs = lo[2] + np.arange(nz) * step
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
    P = np.stack([X, Y, Z], -1)
    field = np.zeros(X.shape)
    for c, ax, R, w in blobs:
        d = P - np.asarray(c)
        if R is not None:
            d = d @ R
        q = (d[..., 0] / ax[0]) ** 2 + (d[..., 1] / ax[1]) ** 2 + (d[..., 2] / ax[2]) ** 2
        field += w * np.exp(-q)
    if noise is not None:
        amp, freq = noise
        rng = rng or np.random.default_rng(0)
        k = rng.normal(0, 1, (6, 3)) * freq
        ph = rng.uniform(0, TAU, 6)
        n = sum(np.sin(P @ k[i] + ph[i]) for i in range(6)) / 6
        field *= 1 + amp * n
    field[0], field[-1] = 0, 0
    field[:, 0], field[:, -1] = 0, 0
    field[:, :, 0], field[:, :, -1] = 0, 0
    verts, faces, _, _ = marching_cubes(field, level=level, spacing=(step, step, step))
    verts += lo
    return verts, [tuple(f[::-1]) for f in faces], field, (xs, ys, zs)


# ------------------------------------------------------------ corpo (tubo)
NT = 256


def ring_stations():
    st = [np.arange(0.0012, 0.24, 0.0020),            # scolice
          np.arange(0.24, 0.95, 0.0035),             # collo e immature (rughe fitte)
          np.arange(0.95, L - 0.09, 0.0050),         # matura e gravida
          np.arange(L - 0.09, L - 0.0006, 0.0028)]   # estremità
    st = np.concatenate(st)
    extra = []
    for (s0, *_r) in SEGS[1:]:
        extra.append(np.arange(s0 - 0.02, s0 + 0.02, 0.0018))
    for sg, _side in (GP_MATURE, GP_GRAVID):
        extra.append(np.arange(sg - 0.04, sg + 0.04, 0.0025))
    st = np.unique(np.round(np.concatenate([st] + extra), 5))
    keep = [st[0]]
    for x in st[1:]:
        if x - keep[-1] > 0.0010:
            keep.append(x)
    return np.array(keep)


def _wrinkle_phase(s):
    """Fase delle rughe trasversali: passo ~20 µm in collo e immature, ~30 µm
    nella gravida (SEM: rughe fitte, più grossolane sulla gravida)."""
    lam_w = np.where(FINE_S < 0.95, 0.020, 0.020 + 0.010 * smoothstep(0.95, 1.6, FINE_S))
    ph = np.concatenate([[0.0], np.cumsum(np.diff(FINE_S) / lam_w[1:])])
    return np.interp(s, FINE_S, ph)


class Body:
    def __init__(self):
        S = ring_stations()
        th = np.linspace(0, TAU, NT, endpoint=False)
        SS, TT = np.meshgrid(S, th, indexing='ij')
        U, Vv = section_point(SS, TT)
        # piccole asimmetrie del contorno (un verme vero non è simmetrico al micron)
        w = smoothstep(0.26, 0.40, SS)
        U *= 1 + w * np.where(U > 0, 0.030 * np.sin(TAU * SS / 0.41 + 0.7) + 0.015 * np.sin(TAU * SS / 0.17),
                              0.028 * np.sin(TAU * SS / 0.37 + 2.3) + 0.015 * np.sin(TAU * SS / 0.13 + 1.0))
        Vv *= 1 + w * np.where(Vv > 0, 0.03 * np.sin(TAU * SS / 0.53 + 0.4), 0.025 * np.sin(TAU * SS / 0.47 + 1.9))
        P = np.stack([SS, U, Vv], -1)               # (nr, NT, 3)
        dth = np.roll(P, -1, axis=1) - np.roll(P, 1, axis=1)
        ds = np.gradient(P, axis=0)
        n = np.cross(dth, ds)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
        out = np.stack([np.zeros_like(U), U, Vv], -1)
        flip = (np.sum(n * out, -1) < 0)
        n[flip] *= -1
        self.nr = len(S)
        self.S = S
        self.th = th
        self.base = P.reshape(-1, 3)
        self.nrm = n.reshape(-1, 3)
        self.theta = TT.reshape(-1)
        apex = np.array([[0.0, 0.0, 0.0]])
        tail = np.array([[L, 0.0, 0.0]])
        self.base = np.vstack([self.base, apex, tail])
        self.nrm = np.vstack([self.nrm, [[-1, 0, 0]], [[1, 0, 0]]])
        self.theta = np.concatenate([self.theta, [0.0, 0.0]])
        F = []
        nr = self.nr
        for i in range(nr - 1):
            for j in range(NT):
                a = i * NT + j
                b = i * NT + (j + 1) % NT
                F.append((a, b, b + NT, a + NT))
        ia, it = nr * NT, nr * NT + 1
        for j in range(NT):
            F.append((ia, (j + 1) % NT, j))
            last = (nr - 1) * NT
            F.append((last + j, last + (j + 1) % NT, it))
        self.faces = F
        self._prep_features()

    def _prep_features(self):
        P = self.base
        s = P[:, 0]
        th = self.theta
        # ventose: cuscinetti sporgenti con un foro centrale piccolo e profondo (SEM)
        self.suckers = []
        for k in range(4):
            ang = math.radians(45 + 90 * k)
            u, v = section_point(SUCKER_S, ang)
            c = np.array([SUCKER_S, float(u), float(v)])
            i = np.argmin(np.sum((P[:-2] - c) ** 2, axis=1))
            nc = self.nrm[i] / np.linalg.norm(self.nrm[i])
            e1 = np.array([1.0, 0, 0]) - nc[0] * nc
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(nc, e1)
            d = P - c
            near = np.where(np.sum(d ** 2, axis=1) < (1.6 * SUCKER_A) ** 2)[0]
            x = d[near] @ e1
            y = d[near] @ e2
            rho = np.sqrt((x / SUCKER_A) ** 2 + (y / SUCKER_B) ** 2)
            self.suckers.append((near, rho, k))
        self.sucker_zone = np.zeros(len(P))
        for near, rho, k in self.suckers:
            self.sucker_zone[near] = np.maximum(self.sucker_zone[near], 1 - smoothstep(0.85, 1.05, rho))
        # pori genitali
        self.pores = []
        for sg, side in (GP_MATURE, GP_GRAVID):
            ang = 0.0 if side > 0 else math.pi
            u, v = section_point(sg, ang)
            c = np.array([sg, float(u), float(v)])
            d = P - c
            near = np.where(np.sum(d ** 2, axis=1) < 0.06 ** 2)[0]
            rr = np.linalg.norm(d[near], axis=1)
            self.pores.append((near, rr))
        # rughe trasversali (fase legata al corpo: si stringono quando il tessuto si contrae)
        rng = np.random.default_rng(5)
        kf = rng.normal(0, 1, (7, 2)) * np.array([60.0, 2.0])
        ph = rng.uniform(0, TAU, 7)
        field = sum(np.sin(kf[i, 0] * s + np.round(kf[i, 1]) * th + ph[i]) for i in range(7)) / 7
        ps = _wrinkle_phase(s) + 0.9 * field + 0.25 * np.sin(th + 7.3 * s)
        x = ps - np.round(ps)
        self.wr_g = np.exp(-(x / 0.17) ** 2)                 # pieghe strette tra fasce piatte
        kf2 = rng.normal(0, 1, (5, 2)) * np.array([25.0, 2.0])
        ph2 = rng.uniform(0, TAU, 5)
        f2 = sum(np.sin(kf2[i, 0] * s + np.round(kf2[i, 1]) * th + ph2[i]) for i in range(5)) / 5
        self.wr_m = np.clip(0.5 + 1.2 * f2, 0.1, 1.0) * smoothstep(0.21, 0.27, s) \
            * (1 - smoothstep(L - 0.05, L - 0.01, s))
        self.wr_grav = smoothstep(1.50, 1.60, s)
        self.wr_on = smoothstep(0.21, 0.27, s) * (1 - smoothstep(L - 0.05, L - 0.01, s))
        self.s = s

    def displacement(self, t, lam):
        d = np.zeros(len(self.base))
        for near, rho, k in self.suckers:
            o = sucker_open(t, k)
            ap = 0.15 + 0.13 * o                      # foro piccolo che si apre e si chiude
            H = 0.013 + 0.006 * (1 - o)               # il bordo sporge di più quando stringe
            hc = H * np.clip(1 - rho ** 2, 0, 1) ** 0.40             # cuscinetto muscolare
            fun = 0.016 * np.clip(1 - rho / 0.78, 0, 1) ** 1.2         # imbuto verso il foro
            hole = 0.040 * (1 - smoothstep(0.45 * ap, ap, rho))       # foro profondo
            d[near] += hc - fun - hole
        for near, rr in self.pores:
            d[near] += 0.016 * np.exp(-(rr / 0.026) ** 2) - 0.016 * np.exp(-(rr / 0.0085) ** 2)
        # rughe: sempre un poco, molto di più dove passa l'onda di contrazione
        contr = np.clip((1 - lam) / 0.18, 0, 1)
        amp = (0.35 + 0.65 * self.wr_m) * self.wr_on * (0.0032 + 0.0055 * contr + 0.0010 * self.wr_grav)
        d -= amp * self.wr_g
        return d

    def body_coords(self, t, lam_grid):
        lam = np.interp(self.s, SG, lam_grid)
        P = self.base + self.displacement(t, lam)[:, None] * self.nrm
        P = rostellum_shift(P, t)
        return P


def sucker_open(t, k):
    ph = [0.0, 2.1, 4.0, 1.1][k]
    per = [2.7, 3.1, 2.9, 3.4][k]
    x = math.sin(TAU * t / per + ph)
    return 0.5 + 0.5 * math.copysign(abs(x) ** 0.7, x)


ROST_EVENTS = [1.2, 6.6, 11.3, 16.9]     # istanti (s) in cui il rostello si espande


def rostellum_state(t):
    """0 = uncini abbassati, 1 = rostello espanso con gli uncini alzati a disco.
    La fase espansa è momentanea e torna rapidamente indietro (osservazione in
    vitro su E. granulosus, Nature 1963); tempi stimati."""
    e = 0.0
    for t0 in ROST_EVENTS:
        x = t - t0
        if 0 <= x < 0.35:
            e = max(e, float(smoothstep(0, 0.35, x)))
        elif 0.35 <= x < 0.6:
            e = max(e, 1.0)
        elif 0.6 <= x < 1.5:
            e = max(e, 1 - float(smoothstep(0.6, 1.5, x)))
    return e


def rostellum_shift(P, t):
    e = rostellum_state(t)
    P = P.copy()
    s = P[:, 0]
    m = s < 0.07
    w = (1 - s[m] / 0.07) ** 2
    P[m, 0] -= 0.010 * e * w                                   # il rostello sporge
    P[m, 1:] *= (1 + 0.10 * e * (1 - smoothstep(0.035, 0.07, s[m])))[:, None]   # e si allarga
    return P


class Hooks:
    """Due file alternate di uncini; ruotano attorno alla guardia quando il
    rostello si espande (lame alzate a disco) e tornano giù (lame verso il dietro)."""
    TILT_LOW, TILT_HIGH = math.radians(-8), math.radians(40)

    def __init__(self):
        self.rows = []
        F_all, off = [], 0
        for row, (s_g, size, large) in enumerate(((0.010, HOOK_LARGE, True), (0.018, HOOK_SMALL, False))):
            blade_frac = 0.50 if large else 0.41
            V, F = _hook_um(size * 1000, blade_frac)
            a_s = float(prof(s_g)[0])
            ds = 2e-4
            dr = (float(prof(s_g + ds)[0]) - float(prof(s_g - ds)[0])) / (2 * ds)
            T = np.array([1.0, dr]); T /= np.linalg.norm(T)
            Nn = np.array([-T[1], T[0]])
            phis = [TAU * (kk + 0.5 * row) / N_HOOK_ROW + 0.02 * math.sin(7 * kk + row)
                    for kk in range(N_HOOK_ROW)]
            self.rows.append((V * 1e-3, s_g, a_s, T, Nn, phis))
            for _ in phis:
                F_all.extend([tuple(i + off for i in f) for f in F])
                off += len(V)
        self.faces = F_all

    def body_coords(self, t):
        e = rostellum_state(t)
        al = self.TILT_LOW + (self.TILT_HIGH - self.TILT_LOW) * e
        ca, sa = math.cos(al), math.sin(al)
        out = []
        for V, s_g, a_s, T, Nn, phis in self.rows:
            x = V[:, 0] * ca - V[:, 1] * sa
            y = V[:, 0] * sa + V[:, 1] * ca
            z = V[:, 2]
            s = s_g + x * T[0] + y * Nn[0]
            r = a_s + x * T[1] + y * Nn[1]
            for phi in phis:
                out.append(np.stack([s, r * math.cos(phi) - z * math.sin(phi),
                                     r * math.sin(phi) + z * math.cos(phi)], -1))
        return rostellum_shift(np.vstack(out), t)


def _hook_um(total, blade_frac, nside=8):
    """Uncino in µm (x lungo la superficie, y normale esterna, z circonferenziale)."""
    blade_len = total * blade_frac
    hl = total * (1 - blade_frac) * 1.05
    handle = [(-hl + i * hl / 6, -2.4 - 0.8 * math.sin(math.pi * i / 6)) for i in range(7)]
    b = blade_len / 15.0
    blade = [(1.2 * b, -0.4 * b), (2.8 * b, 2.6 * b), (4.8 * b, 5.4 * b), (7.6 * b, 7.6 * b),
             (10.6 * b, 8.5 * b), (13.4 * b, 7.6 * b)]
    pts = np.array(handle + blade)
    fine = []
    for i in range(len(pts) - 1):
        p0 = pts[max(i - 1, 0)]; p1 = pts[i]; p2 = pts[i + 1]; p3 = pts[min(i + 2, len(pts) - 1)]
        for t in np.linspace(0, 1, 5, endpoint=False):
            t2, t3 = t * t, t * t * t
            fine.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                               + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    fine.append(pts[-1])
    fine = np.array(fine)
    x = fine[:, 0]
    bl = 13.4 * b
    rad = np.where(x < 0, 1.9 + 0.6 * (x + hl) / hl,
                   2.7 * (1 - np.clip(x / bl, 0, 1)) ** 0.75 + 0.15)
    path3 = np.stack([fine[:, 0], fine[:, 1] + 2.6, np.zeros(len(fine))], -1)
    V, F = tube_along(path3, rad, nside)
    V[:, 2] *= 0.7
    gs, gf = uv_sphere(8, 6)
    gs = gs * np.array([2.8, 3.0, 1.9]) + np.array([0.6, -1.6, 0.0])
    return merge([(V, F), (gs, gf)])


# ------------------------------------------------------------ organi interni
def inside_section(s, u, v, margin=0.0, p=None):
    a, b, pp = prof(s)
    a = np.maximum(a - margin, 1e-6); b = np.maximum(b - margin, 1e-6)
    return np.abs(u / a) ** pp + np.abs(v / b) ** pp < 1


def build_organs(rng):
    org = {}
    # --- proglottide matura
    s0, s1 = SEGS[2][0], SEGS[2][1]
    Lm = s1 - s0
    sgp, side = GP_MATURE
    aw = float(prof(sgp)[0])
    # testicoli (31), sferici ~32 µm (diametro stimato), nel midollo
    testes = []
    tries = 0
    while len(testes) < N_TESTES and tries < 20000:
        tries += 1
        s = rng.uniform(s0 + 0.05, s0 + 0.80 * Lm)
        a, b, _p = prof(s)
        u = rng.uniform(-0.80, 0.80) * a
        v = rng.uniform(-0.38, 0.38) * b
        # lascia libero il campo dell'ovario e la zona del cirro
        if s > s0 + 0.62 * Lm and abs(u) < 0.55 * a:
            continue
        if abs(s - sgp) < 0.07 and side * u > 0.05:
            continue
        if not inside_section(s, u, v, 0.03):
            continue
        p = np.array([s, u, v])
        if all(np.linalg.norm(p - q) > 0.036 for q in testes):
            testes.append(p)
    parts = []
    sp, sf = uv_sphere(22, 14)
    for c in testes:
        r = rng.uniform(0.014, 0.018)
        parts.append((sp * r * np.array([1.05, 1.0, 0.9]) + c, sf))
    org['testicoli'] = merge(parts)

    # ovario bilobato, vitellogeno, ricettacolo (blob implicitamente fusi)
    so = s0 + 0.76 * Lm
    blobs = []
    for sgn in (-1, 1):
        for j in range(5):
            blobs.append(([so + rng.normal(0, 0.012), sgn * (0.025 + 0.018 * j) + rng.normal(0, 0.006),
                           rng.normal(0, 0.006)], [0.020, 0.016, 0.014], None, 1.0))
    v_, f_, *_ = implicit_mesh(blobs, [so - 0.06, -0.14, -0.05], [so + 0.06, 0.14, 0.05],
                               step=0.004, level=0.45, noise=(0.25, 90.0), rng=rng)
    org['ovario'] = (v_, f_)
    sv = s0 + 0.90 * Lm
    blobs = [([sv + rng.normal(0, 0.008), rng.normal(0, 0.02), rng.normal(0, 0.005)],
              [0.018, 0.020, 0.013], None, 1.0) for _ in range(6)]
    v_, f_, *_ = implicit_mesh(blobs, [sv - 0.05, -0.08, -0.04], [sv + 0.05, 0.08, 0.04],
                               step=0.004, level=0.5, noise=(0.3, 120.0), rng=rng)
    org['vitellogeno'] = (v_, f_)
    sr = s0 + 0.66 * Lm
    rec = uv_sphere(14, 10)
    org['ricettacolo'] = (rec[0] * np.array([0.032, 0.026, 0.020]) + [sr, side * 0.03, 0.0], rec[1])

    # sacco del cirro (216 x 67 µm) dal poro verso il centro, obliquo in avanti
    parts = []
    for (sg, sd, sc) in ((sgp, side, 1.0), (GP_GRAVID[0], GP_GRAVID[1], 0.9)):
        a_ = float(prof(sg)[0])
        pore = np.array([sg, sd * a_ * 0.93, 0.0])
        dirc = np.array([-0.30, -sd * 1.0, 0.05]); dirc /= np.linalg.norm(dirc)
        length = 0.20 * sc
        cs, cf = uv_sphere(16, 10)
        cs = cs * np.array([0.030, 0.030, length / 2]) * sc
        # più largo verso l'interno (pera)
        cs[:, 0] *= 1 + 0.25 * (cs[:, 2] / (length / 2))
        cs[:, 1] *= 1 + 0.25 * (cs[:, 2] / (length / 2))
        R = rot_from_z(dirc)
        parts.append((cs @ R.T + pore + dirc * length / 2, cf))
    org['cirro'] = merge(parts)

    # vagina (245 x 25 µm) e dotto deferente avvolto
    tubes = []
    for (sg, sd, s_rec) in ((sgp, side, sr), (GP_GRAVID[0], GP_GRAVID[1], None)):
        a_ = float(prof(sg)[0])
        p0 = np.array([sg + 0.012, sd * a_ * 0.9, -0.01])
        if s_rec is None:
            p2 = np.array([sg + 0.20, sd * 0.03, -0.01])
        else:
            p2 = np.array([s_rec, sd * 0.03, 0.0])
        p1 = 0.5 * (p0 + p2) + np.array([0.03, sd * 0.03, -0.005])
        tt = np.linspace(0, 1, 30)[:, None]
        path = (1 - tt) ** 2 * p0 + 2 * (1 - tt) * tt * p1 + tt ** 2 * p2
        tubes.append(tube_along(path, np.full(30, 0.0105), 10))
        # dotto deferente: spirale dall'estremità interna del sacco del cirro
        dirc = np.array([-0.30, -sd * 1.0, 0.05]); dirc /= np.linalg.norm(dirc)
        start = np.array([sg, sd * a_ * 0.93, 0.0]) + dirc * 0.20
        k = np.linspace(0, 1, 120)
        cx = start[0] - 0.09 * k
        cy = start[1] - sd * 0.015 * k
        path = np.stack([cx + 0.016 * np.cos(TAU * 5.5 * k), cy + 0.022 * np.sin(TAU * 5.5 * k),
                         0.012 * np.sin(TAU * 3.0 * k) + 0.015], -1)
        tubes.append(tube_along(path, np.full(120, 0.0055), 8))
    org['dotti'] = merge(tubes)

    # utero della matura: cordone mediano
    k = np.linspace(0, 1, 40)
    path = np.stack([s0 + 0.10 * Lm + k * 0.52 * Lm, 0.004 * np.sin(TAU * 2 * k), np.zeros_like(k)], -1)
    ut_m = tube_along(path, np.full(40, 0.011), 10)

    # --- proglottide gravida: utero con sacculazioni laterali pieno di uova
    g0, g1 = SEGS[3][0], SEGS[3][1]
    Lg = g1 - g0
    blobs = []
    for x in np.linspace(0.06, 0.95, 26):
        s = g0 + x * Lg
        a, b, _ = prof(s)
        blobs.append(([s, rng.normal(0, 0.006), 0.0], [0.040, 0.30 * a, 0.55 * b], None, 1.0))
    for side_ in (-1, 1):
        for x in np.linspace(0.10, 0.90, 11):
            s = g0 + (x + rng.normal(0, 0.012)) * Lg
            a, b, _ = prof(s)
            if abs(s - GP_GRAVID[0]) < 0.06 and side_ == GP_GRAVID[1]:
                continue
            blobs.append(([s, side_ * 0.50 * a, rng.normal(0, 0.01)],
                          [0.030, 0.26 * a, 0.48 * b], None, 0.95))
    lo = [g0, -0.26, -0.15]
    hi = [g1, 0.26, 0.15]
    v_, f_, field, axes = implicit_mesh(blobs, lo, hi, step=0.0055, level=0.55, noise=(0.18, 60.0), rng=rng)
    keep = inside_section(v_[:, 0], v_[:, 1], v_[:, 2], 0.012)
    v_[:, 1:] *= np.where(keep, 1.0, 0.88)[:, None]
    org['utero'] = merge([(v_, f_), ut_m])

    # uova: 27.7 x 24.2 µm, ovoidi, impaccate nell'utero
    xs, ys, zs = axes
    step = 0.0265
    eggs = []
    gs = np.arange(lo[0] + step / 2, hi[0], step)
    gu = np.arange(lo[1] + step / 2, hi[1], step * 0.95)
    gv = np.arange(lo[2] + step / 2, hi[2], step * 0.95)
    G = np.stack(np.meshgrid(gs, gu, gv, indexing='ij'), -1).reshape(-1, 3)
    G += rng.normal(0, 0.0032, G.shape)
    ii = np.clip(np.round((G[:, 0] - xs[0]) / (xs[1] - xs[0])).astype(int), 0, len(xs) - 1)
    jj = np.clip(np.round((G[:, 1] - ys[0]) / (ys[1] - ys[0])).astype(int), 0, len(ys) - 1)
    kk = np.clip(np.round((G[:, 2] - zs[0]) / (zs[1] - zs[0])).astype(int), 0, len(zs) - 1)
    inn = field[ii, jj, kk] > 0.75
    inn &= inside_section(G[:, 0], G[:, 1], G[:, 2], 0.02)
    centers = G[inn]
    es, ef = uv_sphere(10, 7)
    parts = []
    for c in centers:
        ax = np.array([0.0138, 0.0121, 0.0121]) * rng.uniform(0.9, 1.08)
        q = rng.normal(0, 1, 3); q /= np.linalg.norm(q)
        R = rot_from_z(q)
        parts.append(((es * ax) @ R.T + c, ef))
    org['uova'] = merge(parts)
    org['n_uova'] = len(centers)

    # canali escretori longitudinali (ventrali più grossi, dorsali sottili) + trasversali
    tubes = []
    ss = np.linspace(0.16, L - 0.05, 400)
    a, b, _ = prof(ss)
    for sgn in (-1, 1):
        tubes.append(tube_along(np.stack([ss, sgn * 0.78 * a, -0.18 * b], -1), np.full(len(ss), 0.0075), 8))
        tubes.append(tube_along(np.stack([ss, sgn * 0.70 * a, 0.22 * b], -1), np.full(len(ss), 0.0035), 6))
    for (s0_, s1_, *_r) in SEGS:
        st = s1_ - 0.018 if s1_ < L - 0.01 else L - 0.09
        a_, b_, _ = prof(st)
        uu = np.linspace(-0.78 * a_, 0.78 * a_, 30)
        tubes.append(tube_along(np.stack([np.full(30, st), uu, np.full(30, -0.18 * b_)], -1),
                                np.full(30, 0.0045), 6))
    org['canali'] = merge(tubes)
    return org


# ------------------------------------------------------------ deformazione
NG = 1600
SG = np.linspace(-0.06, L + 0.06, NG)


def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


# (inizio, fine, cicli/min, ampiezza della contrazione longitudinale)
_GRAD = lambda s_mid: 24.9 - (24.9 - 6.6) * (s_mid - 0.24) / (L - 0.24)
PERISTALSIS = [(0.24, 0.50, _GRAD(0.37), 0.27),
               (0.50, 0.69, _GRAD(0.595), 0.25),
               (0.69, 0.95, _GRAD(0.82), 0.23),
               (0.95, 1.51, _GRAD(1.23), 0.21),
               (1.51, L, _GRAD(2.135), 0.18)]


def fields(s, t):
    neck = window(s, 0.25, 0.50, 0.05)
    strob = smoothstep(0.45, 0.62, s)
    grav = smoothstep(1.45, 1.75, s)
    # onde peristaltiche unidirezionali (dall'avanti all'indietro); ogni regione ha il
    # suo ritmo, con frequenza che cala linearmente lungo lo strobilo da ~25 a ~7
    # cicli/min (Hymenolepis diminuta: Sukhdeo & Kerr 1992) -> qui per segmento
    lam = np.ones_like(s, dtype=float)
    for i, (ra, rb, fpm, A) in enumerate(PERISTALSIS):
        w = window(s, ra, rb, 0.012)
        ph = fpm / 60.0 * t - (s - ra) / (1.3 * (rb - ra)) + 0.27 * i
        x = ph - np.round(ph)
        pulse = np.exp(-(x / 0.20) ** 2)          # zona contratta che scorre indietro
        lam = lam + w * A * 1.4 * (0.354 - pulse)   # media ~0: contratta ~ -0.9A, resto +0.5A
    hv = 0.65 * math.sin(TAU * t / 6.2) + 0.35 * math.sin(TAU * t / 3.1 + 1.3)
    hu = 0.60 * math.sin(TAU * t / 7.4 + 2.1) + 0.40 * math.sin(TAU * t / 2.9 + 0.2)
    kv = (strob * (0.24 * np.sin(TAU * (s / 2.4 - t / 9.0) + 0.4) + 0.20 * np.sin(TAU * s / 3.0 + 0.9))
          + neck * 1.5 * hv)
    ku = (strob * (0.09 * np.sin(TAU * (s / 2.0 - t / 11.0) + 2.0) + 0.10 * np.sin(TAU * s / 2.6 + 2.4))
          + neck * 1.3 * hu)
    tau = neck * 1.3 * math.sin(TAU * t / 8.3 + 0.3) + strob * 0.10 * math.sin(TAU * t / 12.0)
    return lam, kv, ku, tau


def centerline(t):
    lam, kv, ku, tau = fields(SG, t)
    ds = np.diff(SG)
    lm = 0.5 * (lam[1:] + lam[:-1])
    dS = lm * ds
    kvm = 0.5 * (kv[1:] + kv[:-1]); kum = 0.5 * (ku[1:] + ku[:-1]); tm = 0.5 * (tau[1:] + tau[:-1])
    C = np.zeros((NG, 3)); R = np.zeros((NG, 3, 3))
    ia = int(np.searchsorted(SG, S_ANCHOR))
    R[ia] = np.eye(3)
    for i in range(ia, NG - 1):
        w = np.array([tm[i], -kvm[i], kum[i]]) * dS[i]
        Rh = R[i] @ rodrigues(0.5 * w)
        C[i + 1] = C[i] + Rh[:, 0] * dS[i]
        R[i + 1] = R[i] @ rodrigues(w)
    for i in range(ia, 0, -1):
        w = np.array([tm[i - 1], -kvm[i - 1], kum[i - 1]]) * dS[i - 1]
        Rh = R[i] @ rodrigues(-0.5 * w)
        C[i - 1] = C[i] - Rh[:, 0] * dS[i - 1]
        R[i - 1] = R[i] @ rodrigues(-w)
    sig = lam ** -0.5
    return C, R, sig


def world_matrix(t):
    # orientazione del verme nella scena + lenta deriva (galleggia nel mezzo)
    roll = math.radians(18 + 6 * math.sin(TAU * t / 13.0))
    pitch = math.radians(5 + 3 * math.sin(TAU * t / 17.0 + 1.0))
    yaw = math.radians(4 * math.sin(TAU * t / 19.0 + 2.0))
    Rx = np.array([[1, 0, 0], [0, math.cos(roll), -math.sin(roll)], [0, math.sin(roll), math.cos(roll)]])
    Ry = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def to_world(P, CL, M):
    C, R, sig = CL
    s = P[:, 0]
    x = (np.clip(s, SG[0], SG[-1]) - SG[0]) / (SG[-1] - SG[0]) * (NG - 1)
    i0 = np.clip(np.floor(x).astype(int), 0, NG - 2)
    f = (x - i0)[:, None]
    c = C[i0] * (1 - f) + C[i0 + 1] * f
    Rm = R[i0] * (1 - f[:, :, None]) + R[i0 + 1] * f[:, :, None]
    sg = (sig[i0] * (1 - f[:, 0]) + sig[i0 + 1] * f[:, 0])[:, None]
    extra = (s - np.clip(s, SG[0], SG[-1]))[:, None]
    W = c + Rm[:, :, 0] * extra + sg * (P[:, 1:2] * Rm[:, :, 1] + P[:, 2:3] * Rm[:, :, 2])
    return W @ M.T


# ------------------------------------------------------------ Blender: scena
def node(nt, kind, loc=(0, 0), **inputs):
    n = nt.nodes.new(kind)
    n.location = loc
    for k, v in inputs.items():
        if k in n.inputs:
            n.inputs[k].default_value = v
    return n


def mat_new(name):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    out.location = (600, 0)
    return m, nt, out


def mat_body():
    m, nt, out = mat_new('tegumento')
    attr = nt.nodes.new('ShaderNodeAttribute'); attr.attribute_name = 'rest'; attr.location = (-900, 0)
    noise = node(nt, 'ShaderNodeTexNoise', (-650, 100), Scale=55.0, Detail=6.0, Roughness=0.6)
    wave = nt.nodes.new('ShaderNodeTexWave'); wave.location = (-650, -150)
    wave.wave_type = 'BANDS'; wave.bands_direction = 'X'
    wave.inputs['Scale'].default_value = 60.0
    wave.inputs['Distortion'].default_value = 6.0
    wave.inputs['Detail'].default_value = 2.0
    mix = node(nt, 'ShaderNodeMath', (-420, 0)); mix.operation = 'MULTIPLY_ADD'
    mix.inputs[1].default_value = 0.35
    bump = node(nt, 'ShaderNodeBump', (-200, -100), Strength=0.15, Distance=0.003)
    nt.links.new(attr.outputs['Vector'], noise.inputs['Vector'])
    nt.links.new(attr.outputs['Vector'], wave.inputs['Vector'])
    nt.links.new(wave.outputs['Fac'], mix.inputs[0])
    nt.links.new(noise.outputs['Fac'], mix.inputs[2])
    nt.links.new(mix.outputs['Value'], bump.inputs['Height'])
    # superficie: tegumento sottile trasparente con riflesso bagnato (Fresnel) e
    # velluto dei microtrichi; niente rifrazione, così le luci illuminano
    # direttamente il parenchima (ombre trasparenti) e il rumore converge in fretta
    lw = node(nt, 'ShaderNodeLayerWeight', (-200, 300), Blend=0.28)
    nt.links.new(bump.outputs['Normal'], lw.inputs['Normal'])
    fr = node(nt, 'ShaderNodeMapRange', (0, 300))
    fr.inputs['From Min'].default_value = 0.0
    fr.inputs['From Max'].default_value = 1.0
    fr.inputs['To Min'].default_value = 0.025
    fr.inputs['To Max'].default_value = 0.30
    nt.links.new(lw.outputs['Fresnel'], fr.inputs['Value'])
    tr = node(nt, 'ShaderNodeBsdfTransparent', (100, 200))
    gl = node(nt, 'ShaderNodeBsdfGlossy', (100, 100), Roughness=0.38)
    gl.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1)
    sh = node(nt, 'ShaderNodeBsdfSheen', (100, 0), Roughness=0.45)
    sh.inputs['Color'].default_value = (0.95, 0.94, 0.90, 1)
    nt.links.new(bump.outputs['Normal'], gl.inputs['Normal'])
    nt.links.new(bump.outputs['Normal'], sh.inputs['Normal'])
    dif = node(nt, 'ShaderNodeBsdfDiffuse', (100, 300), Roughness=0.8)
    dif.inputs['Color'].default_value = (0.92, 0.88, 0.80, 1)
    nt.links.new(bump.outputs['Normal'], dif.inputs['Normal'])
    dmap = node(nt, 'ShaderNodeMapRange', (-100, 450))
    dmap.inputs['From Min'].default_value = 0.3
    dmap.inputs['From Max'].default_value = 0.7
    dmap.inputs['To Min'].default_value = 0.015
    dmap.inputs['To Max'].default_value = 0.07
    noise2 = node(nt, 'ShaderNodeTexNoise', (-400, 450), Scale=14.0, Detail=4.0, Roughness=0.55)
    nt.links.new(attr.outputs['Vector'], noise2.inputs['Vector'])
    nt.links.new(noise2.outputs['Fac'], dmap.inputs['Value'])
    tmix = node(nt, 'ShaderNodeMixShader', (300, 300))
    nt.links.new(dmap.outputs['Result'], tmix.inputs['Fac'])
    nt.links.new(tr.outputs[0], tmix.inputs[1]); nt.links.new(dif.outputs[0], tmix.inputs[2])
    mix_s = node(nt, 'ShaderNodeMixShader', (300, 50), Fac=0.35)
    nt.links.new(gl.outputs[0], mix_s.inputs[1]); nt.links.new(sh.outputs[0], mix_s.inputs[2])
    mix = node(nt, 'ShaderNodeMixShader', (450, 150))
    nt.links.new(fr.outputs['Result'], mix.inputs['Fac'])
    nt.links.new(tmix.outputs[0], mix.inputs[1]); nt.links.new(mix_s.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs['Surface'])
    sca = node(nt, 'ShaderNodeVolumeScatter', (100, -250), Density=7.0, Anisotropy=0.45)
    sca.inputs['Color'].default_value = (0.95, 0.92, 0.84, 1)
    ab = node(nt, 'ShaderNodeVolumeAbsorption', (100, -420), Density=0.9)
    ab.inputs['Color'].default_value = (0.93, 0.85, 0.70, 1)
    add = node(nt, 'ShaderNodeAddShader', (350, -300))
    nt.links.new(sca.outputs[0], add.inputs[0]); nt.links.new(ab.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs['Volume'])
    return m


def add_tint(ob, rest):
    """Colore di base per vertice: bianco latte leggermente azzurrato, più crema
    dove l'utero pieno di uova sta sotto la superficie (gravida), come nelle foto
    allo stereomicroscopio."""
    s, u, v = rest[:, 0], rest[:, 1], rest[:, 2]
    a, b, _p = prof(s)
    g = smoothstep(1.55, 1.75, s) * (1 - smoothstep(L - 0.12, L - 0.02, s))
    core = np.clip(1 - np.abs(u) / (a + 1e-6), 0, 1) ** 0.8
    k = (0.75 * g * core)[:, None]
    white = np.array([0.92, 0.92, 0.92])
    cream = np.array([0.95, 0.90, 0.76])
    col = white * (1 - k) + cream * k
    at = ob.data.attributes.new('tinta', 'FLOAT_COLOR', 'POINT')
    rgba = np.concatenate([col, np.ones((len(col), 1))], 1).astype(np.float32)
    at.data.foreach_set('color', rgba.ravel())


def mat_body_live():
    """Tessuto vivo/fresco (foto allo stereomicroscopio): bianco latte caldo,
    traslucido ai margini sottili, interno lattiginoso non uniforme, superficie
    opaca e vellutata (microtrichi) senza strato lucido "plastico"."""
    m, nt, out = mat_new('tegumento_vivo')
    attr = nt.nodes.new('ShaderNodeAttribute'); attr.attribute_name = 'rest'; attr.location = (-1100, 0)
    tint = nt.nodes.new('ShaderNodeAttribute'); tint.attribute_name = 'tinta'; tint.location = (-500, 500)
    # nuvolosità interna: densità e colore variano su 40-150 µm
    cloud = node(nt, 'ShaderNodeTexNoise', (-850, 350), Scale=16.0, Detail=6.0, Roughness=0.66)
    nt.links.new(attr.outputs['Vector'], cloud.inputs['Vector'])
    cmix = nt.nodes.new('ShaderNodeMix'); cmix.location = (-250, 450)
    cmix.data_type = 'RGBA'; cmix.blend_type = 'MULTIPLY'
    cmix.inputs['Factor'].default_value = 1.0
    cramp = nt.nodes.new('ShaderNodeValToRGB'); cramp.location = (-550, 300)
    cramp.color_ramp.elements[0].position = 0.25
    cramp.color_ramp.elements[0].color = (0.74, 0.75, 0.78, 1)
    cramp.color_ramp.elements[1].position = 0.75
    cramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1)
    nt.links.new(cloud.outputs['Fac'], cramp.inputs['Fac'])
    nt.links.new(tint.outputs['Color'], cmix.inputs[6])
    nt.links.new(cramp.outputs['Color'], cmix.inputs[7])
    sss_scale = node(nt, 'ShaderNodeMapRange', (-250, 200))
    sss_scale.inputs['To Min'].default_value = 0.65
    sss_scale.inputs['To Max'].default_value = 1.35
    nt.links.new(cloud.outputs['Fac'], sss_scale.inputs['Value'])
    # rilievo: micro-irregolarità (5-20 µm) + ventose rugose
    fine = node(nt, 'ShaderNodeTexNoise', (-850, 0), Scale=160.0, Detail=4.0, Roughness=0.55)
    mid = node(nt, 'ShaderNodeTexNoise', (-850, -200), Scale=45.0, Detail=3.0, Roughness=0.5)
    nt.links.new(attr.outputs['Vector'], fine.inputs['Vector'])
    nt.links.new(attr.outputs['Vector'], mid.inputs['Vector'])
    hsum = node(nt, 'ShaderNodeMath', (-600, -100)); hsum.operation = 'MULTIPLY_ADD'
    hsum.inputs[1].default_value = 0.6
    nt.links.new(fine.outputs['Fac'], hsum.inputs[0])
    nt.links.new(mid.outputs['Fac'], hsum.inputs[2])
    wav = nt.nodes.new('ShaderNodeTexWave'); wav.location = (-850, -650)
    wav.wave_type = 'BANDS'; wav.bands_direction = 'X'; wav.wave_profile = 'SIN'
    wav.inputs['Scale'].default_value = 22.0          # passo ~14 µm lungo l'asse
    wav.inputs['Distortion'].default_value = 5.0
    wav.inputs['Detail'].default_value = 3.0
    wav.inputs['Detail Scale'].default_value = 1.2
    nt.links.new(attr.outputs['Vector'], wav.inputs['Vector'])
    sxyz = nt.nodes.new('ShaderNodeSeparateXYZ'); sxyz.location = (-850, -850)
    nt.links.new(attr.outputs['Vector'], sxyz.inputs[0])
    mask = node(nt, 'ShaderNodeMapRange', (-650, -850))
    mask.inputs['From Min'].default_value = 0.22
    mask.inputs['From Max'].default_value = 0.30
    nt.links.new(sxyz.outputs['X'], mask.inputs['Value'])
    wmul = node(nt, 'ShaderNodeMath', (-600, -650)); wmul.operation = 'MULTIPLY'
    nt.links.new(wav.outputs['Fac'], wmul.inputs[0])
    nt.links.new(mask.outputs['Result'], wmul.inputs[1])
    hsum2 = node(nt, 'ShaderNodeMath', (-450, -300)); hsum2.operation = 'MULTIPLY_ADD'
    hsum2.inputs[1].default_value = 0.9
    nt.links.new(wmul.outputs['Value'], hsum2.inputs[0])
    nt.links.new(hsum.outputs['Value'], hsum2.inputs[2])
    zone = nt.nodes.new('ShaderNodeAttribute'); zone.attribute_name = 'ventose'; zone.location = (-850, -400)
    strength = node(nt, 'ShaderNodeMapRange', (-600, -400))
    strength.inputs['To Min'].default_value = 0.45
    strength.inputs['To Max'].default_value = 0.7
    nt.links.new(zone.outputs['Fac'], strength.inputs['Value'])
    bump = node(nt, 'ShaderNodeBump', (-300, -150), Strength=0.16, Distance=0.002)
    nt.links.new(hsum2.outputs['Value'], bump.inputs['Height'])
    nt.links.new(strength.outputs['Result'], bump.inputs['Strength'])
    b = node(nt, 'ShaderNodeBsdfPrincipled', (150, 100))
    nt.links.new(cmix.outputs[2], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = 0.38
    b.inputs['IOR'].default_value = 1.37
    b.inputs['Specular IOR Level'].default_value = 0.5
    b.inputs['Subsurface Weight'].default_value = 1.0
    b.inputs['Subsurface Radius'].default_value = (0.12, 0.085, 0.05)
    nt.links.new(sss_scale.outputs['Result'], b.inputs['Subsurface Scale'])
    try:
        b.subsurface_method = 'RANDOM_WALK'
    except Exception:
        pass
    b.inputs['Coat Weight'].default_value = 0.0
    b.inputs['Sheen Weight'].default_value = 0.12       # velluto dei microtrichi
    b.inputs['Sheen Roughness'].default_value = 0.3
    nt.links.new(bump.outputs['Normal'], b.inputs['Normal'])
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    return m


def mat_volume(name, color, density, absorb_color, absorb, aniso=0.3):
    """Organo come regione di tessuto più densa: superficie trasparente, volume diffondente."""
    m, nt, out = mat_new(name)
    tr = node(nt, 'ShaderNodeBsdfTransparent', (100, 150))
    nt.links.new(tr.outputs[0], out.inputs['Surface'])
    sca = node(nt, 'ShaderNodeVolumeScatter', (100, -100), Density=density, Anisotropy=aniso)
    sca.inputs['Color'].default_value = (*color, 1)
    ab = node(nt, 'ShaderNodeVolumeAbsorption', (100, -300), Density=absorb)
    ab.inputs['Color'].default_value = (*absorb_color, 1)
    add = node(nt, 'ShaderNodeAddShader', (350, -200))
    nt.links.new(sca.outputs[0], add.inputs[0]); nt.links.new(ab.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs['Volume'])
    return m


def mat_principled(name, color, rough, transmission=0.0, ior=1.45, sss=0.0, sss_r=(0.01, 0.01, 0.01), coat=0.0):
    m, nt, out = mat_new(name)
    b = node(nt, 'ShaderNodeBsdfPrincipled', (100, 0))
    b.inputs['Base Color'].default_value = (*color, 1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Transmission Weight'].default_value = transmission
    b.inputs['IOR'].default_value = ior
    b.inputs['Subsurface Weight'].default_value = sss
    b.inputs['Subsurface Radius'].default_value = sss_r
    b.inputs['Subsurface Scale'].default_value = 1.0
    b.inputs['Coat Weight'].default_value = coat
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    return m


def mesh_object(name, V, F, mat, smooth=True, rest=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], [list(f) for f in F])
    me.update()
    if smooth:
        try:
            me.shade_smooth()
        except Exception:
            me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    if rest is not None:
        a = me.attributes.new('rest', 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set('vector', rest.astype(np.float32).ravel())
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def set_coords(ob, W):
    ob.data.vertices.foreach_set('co', W.astype(np.float32).ravel())
    ob.data.update()


def setup_world():
    w = bpy.data.worlds.new('mezzo')
    bpy.context.scene.world = w
    try:
        w.use_nodes = True
    except Exception:
        pass
    nt = w.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputWorld'); out.location = (500, 0)
    tc = nt.nodes.new('ShaderNodeTexCoord'); tc.location = (-700, 0)
    sep = nt.nodes.new('ShaderNodeSeparateXYZ'); sep.location = (-500, 0)
    ramp = nt.nodes.new('ShaderNodeValToRGB'); ramp.location = (-300, 0)
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (0.0025, 0.0036, 0.0045, 1)
    ramp.color_ramp.elements[1].position = 0.95
    ramp.color_ramp.elements[1].color = (0.016, 0.025, 0.030, 1)
    mapr = nt.nodes.new('ShaderNodeMapRange'); mapr.location = (-420, -150)
    mapr.inputs['From Min'].default_value = -1.0
    mapr.inputs['From Max'].default_value = 1.0
    bg = nt.nodes.new('ShaderNodeBackground'); bg.location = (100, 0)
    nt.links.new(tc.outputs['Generated'], sep.inputs[0])
    nt.links.new(sep.outputs['Z'], mapr.inputs['Value'])
    nt.links.new(mapr.outputs['Result'], ramp.inputs['Fac'])
    nt.links.new(ramp.outputs['Color'], bg.inputs['Color'])
    nt.links.new(bg.outputs[0], out.inputs['Surface'])


def add_light(name, kind, size, energy, color):
    ld = bpy.data.lights.new(name, kind)
    ld.energy = energy
    ld.color = color
    if kind == 'AREA':
        ld.shape = 'DISK'
        ld.size = size
    else:
        ld.shadow_soft_size = size
    ob = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(ob)
    try:
        ob.visible_camera = False
    except Exception:
        pass
    return ob


def look_at(ob, target):
    from mathutils import Vector
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()


class Scene:
    def __init__(self, res, samples, seed=11, cleared=False):
        self.cleared = cleared
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        sc.render.engine = 'CYCLES'
        sc.cycles.device = 'CPU'
        sc.cycles.samples = samples
        sc.cycles.use_adaptive_sampling = True
        sc.cycles.adaptive_threshold = 0.03
        sc.cycles.use_denoising = True
        try:
            sc.cycles.denoiser = 'OPENIMAGEDENOISE'
        except Exception:
            pass
        sc.cycles.max_bounces = 12
        sc.cycles.diffuse_bounces = 3
        sc.cycles.glossy_bounces = 4
        sc.cycles.transmission_bounces = 12
        sc.cycles.volume_bounces = 3
        sc.cycles.transparent_max_bounces = 24
        sc.cycles.sample_clamp_indirect = 8.0
        sc.cycles.seed = 3
        sc.render.resolution_x, sc.render.resolution_y = res
        sc.render.resolution_percentage = 100
        sc.render.image_settings.file_format = 'PNG'
        sc.render.image_settings.color_depth = '8'
        sc.render.film_transparent = False
        try:
            sc.view_settings.view_transform = 'AgX'
            sc.view_settings.look = 'AgX - Medium High Contrast'
        except Exception:
            pass
        sc.view_settings.exposure = 0.35
        setup_world()
        self.sc = sc
        rng = np.random.default_rng(seed)

        # corpo
        self.body = Body()
        rest = self.body.base
        self.m_body = mat_body() if cleared else mat_body_live()
        self.ob_body = mesh_object('verme', rest.copy(), self.body.faces, self.m_body, rest=rest)
        add_tint(self.ob_body, rest)
        za = self.ob_body.data.attributes.new('ventose', 'FLOAT', 'POINT')
        za.data.foreach_set('value', self.body.sucker_zone.astype(np.float32))

        # uncini (dinamici: si alzano a disco quando il rostello si espande)
        self.hooks = Hooks()
        m_hook = mat_principled('uncini', (1.0, 0.86, 0.58), 0.12, transmission=0.85, ior=1.55, coat=0.3)
        self.ob_hooks = mesh_object('uncini', self.hooks.body_coords(0.0), self.hooks.faces, m_hook)

        # puntini brillanti sulla superficie (detriti, cristalli: visibili nelle foto)
        P0 = self.body.base
        cand = np.where((P0[:, 0] > 0.26) & (P0[:, 0] < L - 0.02))[0]
        self.speck_idx = rng.choice(cand, 140, replace=False)
        sp, sf = uv_sphere(8, 6)
        self.speck_r = rng.uniform(0.0015, 0.0045, len(self.speck_idx))
        self.speck_local = sp
        parts = [(sp * r, sf) for r in self.speck_r]
        Vs, Fs = merge(parts)
        m_speck = mat_principled('puntini', (1.0, 1.0, 0.97), 0.2, coat=1.0)
        self.ob_specks = mesh_object('puntini', Vs, Fs, m_speck)

        self.organs = []
        self.n_eggs = 0
        if cleared:
            self._build_organs(rng)

        self._build_particles(rng)
        self._build_lights_camera()

    def _build_organs(self, rng):
        # versione "chiarificata": parenchima traslucido con organi e uova visibili
        org = build_organs(rng)
        self.n_eggs = org['n_uova']
        mats = {
            'testicoli': mat_volume('testicoli', (0.98, 0.97, 0.95), 55.0, (0.95, 0.93, 0.88), 2.0),
            'ovario': mat_volume('ovario', (0.95, 0.92, 0.84), 70.0, (0.85, 0.78, 0.62), 10.0),
            'vitellogeno': mat_volume('vitellogeno', (0.96, 0.92, 0.78), 80.0, (0.85, 0.72, 0.45), 14.0),
            'ricettacolo': mat_volume('ricettacolo', (0.92, 0.92, 0.90), 25.0, (0.9, 0.88, 0.82), 2.0),
            'cirro': mat_volume('cirro', (0.94, 0.90, 0.84), 55.0, (0.82, 0.72, 0.58), 9.0),
            'dotti': mat_volume('dotti', (0.95, 0.93, 0.88), 50.0, (0.88, 0.82, 0.7), 5.0),
            'utero': mat_volume('utero', (0.97, 0.95, 0.89), 22.0, (0.92, 0.88, 0.78), 2.0),
            'uova': mat_principled('uova', (0.80, 0.68, 0.46), 0.45, sss=0.6, sss_r=(0.008, 0.006, 0.003)),
            'canali': mat_volume('canali', (0.90, 0.92, 0.94), 1.0, (0.80, 0.84, 0.88), 9.0),
        }
        for k, m in mats.items():
            V, F = org[k]
            ob = mesh_object(k, V.copy(), F, m)
            self.organs.append((ob, V))

    def _build_particles(self, rng):
        # particelle sospese nel mezzo (detriti, cellule): fuori fuoco, danno profondità
        parts = []
        self.part_rest = []
        sp, sf = uv_sphere(10, 7)
        n = 0
        while n < 48:
            r = rng.uniform(2.4, 3.8) if n < 26 else rng.uniform(8.0, 14.0)
            d = rng.normal(0, 1, 3); d /= np.linalg.norm(d)
            d[2] *= 0.6
            c = d * r
            rad = rng.uniform(0.012, 0.045) * (1 + 0.08 * r)
            q = sp * rad * rng.uniform(0.6, 1.4, 3)
            parts.append((q, sf))
            self.part_rest.append((c, len(q), rng.uniform(0, TAU, 3), rng.uniform(0.02, 0.06)))
            n += 1
        Vp, Fp = merge(parts)
        self.part_local = Vp.copy()
        m_part = mat_volume('particelle', (0.70, 0.70, 0.66), 14.0, (0.80, 0.78, 0.72), 5.0)
        self.ob_part = mesh_object('particelle', Vp.copy(), Fp, m_part)

    def _build_lights_camera(self):
        # luci
        self.key = add_light('key', 'AREA', 2.2, 420.0, (1.0, 0.97, 0.92))     # fibra ottica obliqua: luce radente
        self.fill = add_light('fill', 'AREA', 3.0, 110.0, (0.95, 0.97, 1.0))     # anello attorno all'obiettivo
        self.rim1 = add_light('rim1', 'AREA', 5.0, 110.0, (0.95, 0.97, 1.0))
        self.rim2 = add_light('rim2', 'AREA', 5.0, 90.0, (1.0, 0.96, 0.90))
        self.top = add_light('top', 'AREA', 14.0, 15.0, (1.0, 1.0, 1.0))
        # luce radente dalla parte dello scolice, lungo l'asse: fa leggere le rughe trasversali
        self.rake = add_light('rake', 'AREA', 3.0, 520.0, (1.0, 0.98, 0.95))
        self.rake.location = (-10.0, 1.5, 5.0)
        look_at(self.rake, (0, 0, 0))
        self.rim1.location = (-7.5, 7.0, -2.5)
        self.rim2.location = (8.0, -6.5, -3.0)
        self.top.location = (0.0, 0.0, 12.0)
        for ob in (self.rim1, self.rim2, self.top):
            look_at(ob, (0, 0, 0))

        cam_data = bpy.data.cameras.new('camera')
        cam_data.lens = 50
        cam_data.sensor_width = 36
        cam_data.clip_start = 0.05
        cam_data.clip_end = 200
        cam_data.dof.use_dof = True
        cam_data.dof.aperture_fstop = 1.3
        self.cam = bpy.data.objects.new('camera', cam_data)
        self.sc.collection.objects.link(self.cam)
        self.sc.camera = self.cam

    def update(self, t):
        CL = centerline(t)
        M = world_matrix(t)
        ss = np.linspace(0.05, L - 0.05, 60)
        aa, bb, _ = prof(ss)
        cw = to_world(np.stack([ss, 0 * ss, 0 * ss], -1), CL, M)
        self.centroid = 0.5 * (cw.min(0) + cw.max(0))
        # corpo
        Pb = self.body.body_coords(t, fields(SG, t)[0])
        set_coords(self.ob_body, to_world(Pb, CL, M))
        cs = Pb[self.speck_idx] + self.body.nrm[self.speck_idx] * (0.5 * self.speck_r)[:, None]
        Vs = np.concatenate([self.speck_local * r + c for r, c in zip(self.speck_r, cs)])
        set_coords(self.ob_specks, to_world(Vs, CL, M))
        set_coords(self.ob_hooks, to_world(self.hooks.body_coords(t), CL, M))
        for ob, V in self.organs:
            set_coords(ob, to_world(V, CL, M))
        # particelle: lenta deriva
        out = np.empty_like(self.part_local)
        i = 0
        for c, n, ph, amp in self.part_rest:
            off = amp * np.array([math.sin(TAU * t / 11 + ph[0]), math.sin(TAU * t / 13 + ph[1]),
                                  0.6 * math.sin(TAU * t / 9 + ph[2])]) + np.array([0.012 * t, 0, -0.006 * t])
            out[i:i + n] = self.part_local[i:i + n] + c + off
            i += n
        set_coords(self.ob_part, out)
        # camera in orbita: un giro completo in SECONDS
        az = math.radians(-35) + math.radians(ORBIT_DEG) * t / SECONDS
        el = math.radians(17 + 7 * math.sin(TAU * t / SECONDS + 0.6))
        dist = 5.7 + 0.2 * math.sin(TAU * t / SECONDS * 2 + 1.0)
        tgt = self.centroid
        cp = tgt + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        self.cam.location = cp.tolist()
        look_at(self.cam, tgt.tolist())
        self.cam.data.dof.focus_distance = float(np.linalg.norm(cp - tgt))
        # key e fill solidali con la camera (come un illuminatore ad anello spostato)
        fwd = (tgt - cp) / np.linalg.norm(tgt - cp)
        right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        self.key.location = (cp + (-0.80 * right + 0.55 * up) * dist + fwd * 0.9).tolist()
        self.fill.location = (cp + 0.15 * up * dist + fwd * 0.3).tolist()
        look_at(self.key, tgt.tolist())
        look_at(self.fill, tgt.tolist())

    def override_camera(self, lk):
        dist, az, el, tx, ty, tz = lk
        az, el = math.radians(az), math.radians(el)
        tgt = np.array([tx, ty, tz])
        cp = tgt + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        self.cam.location = cp.tolist()
        look_at(self.cam, tgt.tolist())
        self.cam.data.dof.focus_distance = float(dist)

    def render(self, path):
        self.sc.render.filepath = path
        bpy.ops.render.render(write_still=True)


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', default=None, help='fotogrammi separati da virgola')
    ap.add_argument('--frames', default=None, help='cartella: renderizza tutti i fotogrammi')
    ap.add_argument('--range', default=None, help='a:b sottoinsieme di fotogrammi')
    ap.add_argument('--res', default='1920x1080')
    ap.add_argument('--samples', type=int, default=96)
    ap.add_argument('--outdir', default='anteprime_echino')
    ap.add_argument('--encode', default=None, help='cartella fotogrammi da montare')
    ap.add_argument('--video', default='echinococcus_orbita.mp4')
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--chiarificato', action='store_true',
                    help='parenchima traslucido con organi e uova visibili (come un preparato)')
    ap.add_argument('--look', default=None, help='dist,az,el,tx,ty,tz (solo controllo)')
    ap.add_argument('--closeup', default=None, help='dist,az,el attorno allo scolice (solo controllo)')
    args = ap.parse_args()

    if args.encode:
        # upscaling a 1080p, leggero alone luminoso (come un obiettivo vero), vignettatura, grana
        vf = ('[0:v]scale=1920:1080:flags=lanczos,rgbashift=rh=-1:bh=1,split[a][b];'
              '[b]gblur=sigma=18[g];[a][g]blend=all_mode=screen:all_opacity=0.08,'
              'vignette=angle=0.5,noise=alls=4:allf=t,format=yuv420p')
        cmd = ['ffmpeg', '-y', '-framerate', str(FPS), '-i', os.path.join(args.encode, 'f_%04d.png'),
               '-filter_complex', vf,
               '-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-movflags', '+faststart', args.video]
        subprocess.run(cmd, check=True)
        return

    res = tuple(int(x) for x in args.res.split('x'))
    t0 = time.time()
    S = Scene(res, args.samples, cleared=args.chiarificato)
    if args.threads:
        S.sc.render.threads_mode = 'FIXED'
        S.sc.render.threads = args.threads
    print(f'scena pronta in {time.time() - t0:.1f}s; uova: {S.n_eggs}', flush=True)

    if args.preview is not None:
        os.makedirs(args.outdir, exist_ok=True)
        for f in [int(x) for x in args.preview.split(',')]:
            t1 = time.time()
            S.update(f / FPS)
            if args.look:
                S.override_camera([float(x) for x in args.look.split(',')])
            if args.closeup:
                d, az, el = (float(x) for x in args.closeup.split(','))
                sc_w = to_world(np.array([[0.09, 0.0, 0.0]]), centerline(f / FPS), world_matrix(f / FPS))[0]
                S.override_camera([d, az, el, *sc_w])
            S.render(os.path.abspath(os.path.join(args.outdir, f'prev_{f:04d}.png')))
            print(f'fotogramma {f}: {time.time() - t1:.1f}s', flush=True)
        return

    if args.frames:
        os.makedirs(args.frames, exist_ok=True)
        n = int(round(SECONDS * FPS))
        a, b = 0, n
        if args.range:
            a, b = (int(x) for x in args.range.split(':'))
        for f in range(a, b):
            out = os.path.abspath(os.path.join(args.frames, f'f_{f:04d}.png'))
            if os.path.exists(out):
                continue
            # più processi in parallelo: ognuno prende il primo fotogramma libero
            lock = out + '.lock'
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            t1 = time.time()
            S.update(f / FPS)
            S.render(out)
            os.remove(lock)
            print(f'fotogramma {f}/{n}: {time.time() - t1:.1f}s', flush=True)


if __name__ == '__main__':
    main()
