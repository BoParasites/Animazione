"""
Giovane fasciola: dalla metacercaria che si apre al giovane che cresce nel fegato.

Riferimento visivo: nel video di Bennett e Barlow (2021) l'excistamento e la giovane fasciola sono
ripresi in DIC su fondo rosa-rossastro; la giovane si allunga e si accorcia molto, come una
sanguisuga, e si aggrappa con le ventose (×4).

Ricostruzione (misure stimate, non tratte da una fonte):
  * giovane appena uscita lunga ~290 µm a riposo; si allunga fino a ~1,35 volte e si accorcia a ~0,75;
  * ventosa orale all'estremità anteriore, ventrale a circa un terzo del corpo;
  * intestino a due ciechi semplici, che con la crescita si ramificano e si riempiono di contenuto scuro;
  * due canali escretori laterali con granuli rifrangenti, spine minute lungo il margine del tegumento;
  * con la crescita compaiono il cono cefalico e le "spalle" dell'adulto.
"""
import math

import numpy as np

from .core import ellipsoid, add_shape, granules, tube, rotz, smooth
from .corpo import Axis, splat_groups, sub_patch

JL0 = 290.0       # lunghezza a riposo (µm, stima)
JW0 = 68.0        # semilarghezza massima a riposo
JH0 = 24.0        # semispessore massimo
U_OS, U_VS = 0.075, 0.34
NJ = 48

JUV_ODC = (0.80, 1.00, 1.15)       # tessuto: assorbimento debolissimo, un po' giallastro
GUT_ODC = (0.45, 0.95, 1.40)       # contenuto dell'intestino (sangue digerito): bruno-rossastro scuro
EXC_ODC = (0.85, 0.95, 1.05)
CYST_ODC = (0.45, 0.70, 1.20)


def smooth_arr(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def adult_profile(u):
    """Semilarghezza relativa dell'adulto: cono cefalico, spalle, poi assottigliamento verso la coda."""
    u = np.asarray(u, float)
    cone = 0.13 + 0.15 * np.sqrt(np.clip(u / 0.11, 0, 1))
    u = np.minimum(u, 0.985)
    sh = smooth_arr((u - 0.095) / 0.10)
    body = np.where(u < 0.30, 0.90 + 0.10 * smooth_arr((u - 0.17) / 0.13),
                    np.sqrt(np.clip(1 - np.abs((u - 0.30) / 0.70) ** 2.3, 0, 1)))
    return cone * (1 - sh) + body * sh


def juv_profile(u, g=0.0):
    """Semilarghezza relativa (u=0 anteriore). g: crescita 0 (appena uscita) .. 1 (giovane di ~7 settimane)."""
    u = np.asarray(u, float)
    # due semiellissi: le estremità sono arrotondate perché l'asse è campionato fitto vicino alle punte
    a = np.where(u < 0.56, np.sqrt(np.clip(1 - ((u - 0.56) / 0.56) ** 2, 0, 1)),
                 np.sqrt(np.clip(1 - ((u - 0.56) / 0.44) ** 2, 0, 1)))
    a = a * (0.80 + 0.20 * smooth_arr(u / 0.45))
    k = smooth(g / 0.8)
    return a * (1 - k) + adult_profile(u) * k


class Path2:
    """Polilinea 2D parametrizzata per lunghezza d'arco (estrapolata linearmente oltre gli estremi)."""

    def __init__(self, xy):
        xy = np.asarray(xy, float)
        d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        keep = np.concatenate([[True], d > 1e-6])
        self.xy = xy[keep]
        self.s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.xy, axis=0), axis=1))])
        self.L = float(self.s[-1])
        t0 = self.xy[1] - self.xy[0]
        t1 = self.xy[-1] - self.xy[-2]
        self.t0 = t0 / np.linalg.norm(t0)
        self.t1 = t1 / np.linalg.norm(t1)

    def at(self, s):
        s = np.asarray(s, float)
        x = np.interp(s, self.s, self.xy[:, 0])
        y = np.interp(s, self.s, self.xy[:, 1])
        lo = s < 0
        hi = s > self.L
        x = np.where(lo, self.xy[0, 0] + self.t0[0] * s, np.where(hi, self.xy[-1, 0] + self.t1[0] * (s - self.L), x))
        y = np.where(lo, self.xy[0, 1] + self.t0[1] * s, np.where(hi, self.xy[-1, 1] + self.t1[1] * (s - self.L), y))
        return np.stack([x, y], -1)

    def tangent(self, s, ds=2.0):
        a = self.at(np.asarray(s, float) - ds)
        b = self.at(np.asarray(s, float) + ds)
        d = b - a
        return d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)


def juv_axis(path, s_head, L, lat=None, z=0.0, n=NJ):
    """Asse del corpo lungo il percorso: punta in s_head, coda in s_head - L.
    lat(u) -> spostamento laterale (µm) lungo la normale del percorso. -> (Axis, s dei punti)."""
    u = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, n))     # più fitto alle estremità
    sv = s_head - u * L
    P = path.at(sv)
    if lat is not None:
        Tg = path.tangent(sv)
        N = np.stack([-Tg[:, 1], Tg[:, 0]], -1)
        P = P + N * lat(u)[:, None]
    ax = Axis(np.column_stack([P, np.full(n, z)]))
    ax.u = u
    return ax, sv


class JuvStatic:
    """Disposizione (in coordinate di corpo) dei dettagli della giovane fasciola."""

    def _tree(self, rng, u0, side, outward):
        """Un diverticolo con 1-2 biforcazioni. Ogni ramo: (punti (n,2) in u,v; soglia di crescita; ordine)."""
        v0 = side * float(caecum_v(u0))
        ang = side * outward * (math.pi / 2 - rng.uniform(0.15, 0.55))    # verso il margine, un po' all'indietro
        ang += (-0.25 if outward > 0 else 0.0)
        reach = 0.95 if outward > 0 else 0.12
        thr0 = rng.uniform(0.15, 0.45) if outward > 0 else rng.uniform(0.4, 0.75)
        stack = [(u0, v0 * 0.4, ang, (0.30 if outward > 0 else 0.05) * rng.uniform(0.75, 1.15), 0, thr0)]
        while stack:
            x, y, a, ln, order, thr = stack.pop()
            n = 9
            q = np.linspace(0, 1, n)
            wig = rng.normal(0, 0.28, 3)
            aa = a + wig[0] * np.sin(math.pi * q) + wig[1] * q
            dx = np.cos(aa) * ln / (n - 1)
            dy = np.sin(aa) * ln / (n - 1)
            X = x + np.concatenate([[0], np.cumsum(dx[1:])])
            Y = y + np.concatenate([[0], np.cumsum(dy[1:])])
            V = Y / 0.4
            ok = (np.abs(V) < reach) & (X > 0.16) & (X < 0.985) & (np.sign(V) == side) | (np.arange(n) == 0)
            m = int(np.argmin(ok)) if not ok.all() else n
            if m < 2:
                continue
            self.branch_pts.append(np.column_stack([X[:m], V[:m]]))
            self.branch_thr.append(thr)
            self.branch_ord.append(order)
            if order < 2 and m > 5:
                for sg in (-1, 1):
                    if rng.random() < (0.85 if order == 0 else 0.6):
                        k = int(rng.integers(int(m * 0.45), m - 1))
                        stack.append((X[k], Y[k], a + sg * rng.uniform(0.3, 0.7), ln * rng.uniform(0.45, 0.65),
                                      order + 1, thr + rng.uniform(0.12, 0.25)))

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.seed = seed
        self.branch_pts, self.branch_thr, self.branch_ord = [], [], []
        # nuclei del parenchima
        m = 170
        self.nuc = np.column_stack([rng.uniform(0.05, 0.97, m), rng.uniform(-0.85, 0.85, m), rng.uniform(-0.6, 0.6, m)])
        self.nuc_r = rng.uniform(1.6, 2.6, m)
        # granuli fini del parenchima
        m = 2200
        self.gr = np.column_stack([rng.uniform(0.03, 0.98, m), rng.uniform(-0.92, 0.92, m), rng.uniform(-0.8, 0.8, m)])
        self.gr_r = rng.uniform(0.45, 0.85, m)
        # canali escretori laterali con granuli rifrangenti
        ex = []
        for side in (-1, 1):
            u = np.sort(rng.uniform(0.10, 0.96, 170))
            vc = side * (0.50 + 0.05 * np.sin(9 * u + side)) * smooth_arr((0.985 - u) / 0.16)
            ex.append(np.column_stack([u, vc + rng.normal(0, 0.035, u.size), rng.normal(0, 0.25, u.size)]))
        self.exc = np.vstack(ex)
        self.exc_r = rng.uniform(0.7, 1.5, len(self.exc))
        # spine del tegumento lungo i due margini
        u = np.linspace(0.02, 0.98, 150)
        self.spine_u = np.concatenate([u + rng.normal(0, 0.002, u.size), u + rng.normal(0, 0.002, u.size)])
        self.spine_v = np.concatenate([np.full(u.size, -0.985), np.full(u.size, 0.985)])
        # diverticoli dei ciechi: alberi ramificati che compaiono e si allungano con la crescita.
        # Generati in uno spazio normalizzato (x = u, y = v * 0.4) e riportati in (u, v).
        self.trees = []
        for side in (-1, 1):
            for u0 in np.arange(0.24, 0.94, 0.026) + rng.uniform(-0.007, 0.007, 27):
                self._tree(rng, float(u0), side, 1.0)
                if rng.random() < 0.6:
                    self._tree(rng, float(u0 + 0.013), side, -1.0)
        # follicoli vitellini (campi laterali) e testicoli, solo verso la fine della crescita
        m = 1300
        u = rng.uniform(0.22, 0.97, m)
        v = rng.choice([-1, 1], m) * rng.uniform(0.62, 0.95, m)
        self.vit = np.column_stack([u, v * (1 - 0.35 * smooth_arr((u - 0.75) / 0.25)), rng.uniform(-0.4, 0.4, m)])


def caecum_v(u):
    """Posizione laterale (relativa) dei due ciechi."""
    return 0.10 + 0.27 * smooth_arr((u - 0.19) / 0.12) - 0.08 * smooth_arr((u - 0.80) / 0.2)


def render_juv(cv, ax, st, t, L, g=0.0, z=0.0, wcap=None, wscale=1.0, hscale=1.0, dark=1.0, sucker=(0.0, 0.0)):
    """Disegna la giovane fasciola lungo l'asse ax (u=0 anteriore). L: lunghezza attuale (µm).
    g: crescita (0 appena uscita .. 1 giovane di ~7 settimane, ~17 volte più lunga).
    wcap: semilarghezze massime lungo l'asse (strettoie). sucker: presa (orale, ventrale) 0..1."""
    cam = cv.cam
    u = ax.u
    base = 1.0 + 16.0 * g                 # lunghezza a riposo relativa
    Lr = max(L / (JL0 * base), 0.3)       # allungamento attuale
    W = JW0 * base * wscale / math.sqrt(Lr)
    Hh = JH0 * base ** 0.75 * hscale / Lr ** 0.25
    wprof = W * juv_profile(u, g)
    if wcap is not None:
        # minimo morbido: la strettoia si raccorda al profilo senza spigoli
        kk = 3.0
        m = np.minimum(wprof, wcap)
        wprof = m - kk * np.log(np.exp(-(wprof - m) / kk) + np.exp(-(wcap - m) / kk))
    hprof = Hh * np.maximum(juv_profile(u, g), 0.05) ** 0.55
    if wcap is not None:
        hprof = np.minimum(hprof, np.maximum(wcap, 2.0))
    p = tube(cam, ax.P[:, :2], np.maximum(wprof, 0.8), np.maximum(hprof, 0.5))
    # tessuto: Δn modesto; assorbimento lieve proporzionale allo spessore
    add_shape(cv, z, p, dn=0.021 / (1 + 2.5 * g), od=0.0016 * dark * (1 + 0.6 * g), odc=JUV_ODC)
    T = ax.T
    N = np.column_stack([-T[:, 1], T[:, 0], np.zeros(len(T))])
    ez = np.array([0.0, 0.0, 1.0])

    def B(uu, vv, ww):
        uu = np.clip(uu, 0, 1)
        P = np.column_stack([np.interp(uu, u, ax.P[:, j]) for j in range(3)])
        Nn = np.column_stack([np.interp(uu, u, N[:, j]) for j in range(3)])
        wv = np.interp(uu, u, wprof)
        hv = np.interp(uu, u, hprof)
        return P + Nn * (vv * wv)[:, None] + ez[None, :] * (ww * hv)[:, None]

    def rot_at(u0):
        i0 = int(np.clip(np.searchsorted(u, u0), 1, len(u) - 2))
        return rotz(math.atan2(T[i0, 1], T[i0, 0]))

    rs = base ** 0.7                      # scala delle strutture (ventose, faringe)
    gs = base ** 0.6                      # scala dei granuli
    rel = 1.0 / (1.0 + 4.0 * g)           # rilievo DIC dei dettagli (a basso ingrandimento è minore)
    # granuli fini e nuclei del parenchima
    G = B(st.gr[:, 0], st.gr[:, 1] * np.sqrt(np.clip(1 - st.gr[:, 2] ** 2, 0, 1)), st.gr[:, 2])
    splat_groups(cv, G, st.gr_r * gs, dn=0.06 * rel, od=0.25 * dark, odc=JUV_ODC, ngroups=3)
    C = B(st.nuc[:, 0], st.nuc[:, 1], st.nuc[:, 2])
    splat_groups(cv, C, st.nuc_r * gs, dn=0.045 * rel, ngroups=2)
    # spine del tegumento: puntini rifrangenti lungo il margine
    S = B(st.spine_u, st.spine_v, np.zeros(st.spine_u.size))
    granules(cv, z, S[:, 0], S[:, 1], np.full(len(S), 0.5 * gs), dn=0.10 * rel)
    # canali escretori: granuli rifrangenti, un po' scuri (meno evidenti con la crescita)
    E = B(st.exc[:, 0], st.exc[:, 1], st.exc[:, 2])
    ke = 1.0 - 0.7 * smooth(g / 0.5)
    splat_groups(cv, E, st.exc_r * gs, dn=0.09 * ke * rel, od=0.06 * ke * dark, odc=EXC_ODC, ngroups=2)
    # faringe
    c = B(np.array([0.115]), np.array([0.0]), np.array([0.0]))[0]
    add_shape(cv, z, ellipsoid(cam, c, rot_at(0.115), np.array([11.0, 8.5, 8.0]) * rs), dn=0.03 * rel ** 0.5,
              od=0.002, odc=JUV_ODC)
    # ventose: coppe muscolari con lume; quando fanno presa il lume si apre e il bordo si ispessisce
    for (u0, r, depth, grip) in ((U_OS, 19.0, 0.0, sucker[0]), (U_VS, 23.0, -0.25, sucker[1])):
        rr = r * rs * (1 + 0.08 * grip)
        c = B(np.array([u0]), np.array([0.0]), np.array([depth]))[0]
        Rs = rot_at(u0)
        po = ellipsoid(cam, c, Rs, (rr, rr, rr * 0.85))
        lum = 0.50 + 0.12 * grip
        pi = ellipsoid(cam, c + np.array([0, 0, -rr * 0.35]), Rs, (rr * lum, rr * lum, rr * 0.6))
        add_shape(cv, c[2], sub_patch(po, pi), dn=0.034 * (1 + 0.25 * grip) * rel ** 0.5, od=0.0025 * dark,
                  odc=(0.7, 0.9, 1.1))
        a_ = np.linspace(0, 2 * math.pi, 30, endpoint=False)
        rq = np.linspace(0.58, 0.95, 5)
        A_, RR = np.meshgrid(a_, rq)
        X = c[0] + (RR * rr * np.cos(A_)).ravel()
        Y = c[1] + (RR * rr * np.sin(A_)).ravel()
        granules(cv, c[2], X, Y, np.full(X.size, 0.6 * gs), dn=0.05 * rel)
    # intestino: esofago, biforcazione, due ciechi; con la crescita diverticoli e contenuto scuro
    gut_od = (0.006 + 0.016 * smooth(g / 0.6)) * dark / base ** 0.35
    gw = (5.5 + 4.0 * smooth(g / 0.7)) * base ** 0.85
    ue = np.linspace(0.13, 0.20, 6)
    Pe = B(ue, np.zeros(ue.size), np.zeros(ue.size))
    add_shape(cv, z, tube(cam, Pe[:, :2], np.full(ue.size, gw * 0.6), np.full(ue.size, gw * 0.5)),
              dn=-0.010 * rel, od=gut_od * 0.5, odc=GUT_ODC)
    uc = np.linspace(0.19, 0.93 - 0.03 * (1 - g), 26)
    for side in (-1, 1):
        vv = side * caecum_v(uc)
        Pg = B(uc, vv, np.zeros(uc.size))
        add_shape(cv, z, tube(cam, Pg[:, :2], np.full(uc.size, gw), np.full(uc.size, gw * 0.8)),
                  dn=-0.020 * rel, od=gut_od, odc=GUT_ODC)
    if g > 0.12:
        xs, ys, rr = [], [], []
        for P_uv, thr, order in zip(st.branch_pts, st.branch_thr, st.branch_ord):
            a = smooth((g - thr) / 0.30)
            if a <= 0.02:
                continue
            m = len(P_uv)
            qn = np.linspace(0, a * (m - 1), 12)
            Pw = B(np.interp(qn, np.arange(m), P_uv[:, 0]), np.interp(qn, np.arange(m), P_uv[:, 1]), np.zeros(12))
            seg = np.linalg.norm(np.diff(Pw[:, :2], axis=0), axis=1)
            cs = np.concatenate([[0], np.cumsum(seg)])
            ell = float(cs[-1])
            r = gw * (0.64 - 0.13 * order)
            # granuli a passo r/2: la somma delle gaussiane imita un tubo di raggio r
            n = max(3, int(ell / (0.5 * r)) + 1)
            sd = np.linspace(0, ell, n)
            xs.append(np.interp(sd, cs, Pw[:, 0]))
            ys.append(np.interp(sd, cs, Pw[:, 1]))
            rr.append(r * (1 - 0.35 * sd / max(ell, 1e-6)))
        if xs:
            xs = np.concatenate(xs)
            ys = np.concatenate(ys)
            rr = np.concatenate(rr)
            granules(cv, z, xs, ys, rr, dn=-0.004 * rel, od=gut_od * 0.30, odc=GUT_ODC)
    # follicoli vitellini (solo nelle fasi avanzate): granuli chiari nei campi laterali
    if g > 0.55:
        a = smooth((g - 0.55) / 0.4)
        n = int(len(st.vit) * a)
        V = B(st.vit[:n, 0], st.vit[:n, 1], st.vit[:n, 2])
        splat_groups(cv, V, np.full(n, 1.8 * gs), dn=0.04 * rel, od=0.05, odc=(1.0, 1.0, 1.2), ngroups=2)
    return wprof


class Crawl:
    """Locomozione 'a sanguisuga' lungo un percorso: la ventosa ventrale fa presa e la parte anteriore si
    allunga ed esplora; poi fa presa la ventosa orale e il corpo si accorcia tirando avanti la ventrale."""

    def __init__(self, path, s_vs0, period=1.9, Lc=0.74, Le=1.35, L0=JL0, phase0=0.0, probe=26.0, seed=0):
        self.path = path
        self.s_vs0 = s_vs0
        self.period = period
        self.Lc, self.Le, self.L0 = Lc * L0, Le * L0, L0
        self.phase0 = phase0
        self.probe = probe
        self.rng = np.random.default_rng(seed)
        self.pp = self.rng.uniform(0, 6.28, 64)
        self.dU = U_VS - U_OS

    def state(self, t):
        """-> (s_head, L, lat(u), presa (orale, ventrale))"""
        x = t / self.period + self.phase0
        k = math.floor(x)
        ph = x - k
        Dc, De = self.dU * self.Lc, self.dU * self.Le
        step = De - Dc
        base = self.s_vs0 + k * step
        if ph < 0.5:
            e = smooth(ph / 0.5)
            s_vs = base
            D = Dc + (De - Dc) * e
            grip = (0.0, 1.0)
        else:
            e = smooth((ph - 0.5) / 0.5)
            s_os = base + De
            s_vs = base + step * e
            D = s_os - s_vs
            grip = (1.0, 1.0 - math.sin(math.pi * e) * 0.9)
        L = D / self.dU
        s_head = s_vs + D + U_OS * L
        # esplorazione laterale della parte anteriore mentre si allunga
        env = math.sin(math.pi * min(ph / 0.5, 1.0)) if ph < 0.5 else 0.0
        a = self.probe * env * math.sin(2 * math.pi * (1.3 * t) + self.pp[k % 64])
        uv = U_VS

        def lat(u, a=a):
            return a * np.clip(1 - u / uv, 0, 1) ** 2

        return s_head, L, lat, grip


class MetaCyst:
    """Cisti della metacercaria: parete esterna (con granuli del materiale cistogeno) e cisti interna;
    il tappo ventrale si apre per l'uscita."""

    def __init__(self, seed, R=(108.0, 104.0, 70.0)):
        rng = np.random.default_rng(seed)
        self.R = np.array(R)
        g = rng.normal(0, 1, (2600, 3))
        self.g = g / np.linalg.norm(g, axis=1, keepdims=True)
        self.gr = rng.uniform(0.7, 1.1, len(g))
        self.Rin = self.R - np.array([16.0, 16.0, 12.0])

    def render(self, cv, C, ang, hole_dir=None, hole_r=0.0, z=0.0, bulge=0.0, t=0.0):
        cam = cv.cam
        Rr = rotz(ang)
        cen = np.array([C[0], C[1], z])
        th_o = 9.0
        po = ellipsoid(cam, cen, Rr, self.R)
        pi = ellipsoid(cam, cen, Rr, self.R - th_o)
        wall = sub_patch(po, pi)
        # cisti interna (strati III-IV): più sottile e liscia
        qo = ellipsoid(cam, cen, Rr, self.Rin + 4.0)
        qi = ellipsoid(cam, cen, Rr, self.Rin)
        inner = sub_patch(qo, qi)
        if hole_dir is not None and hole_r > 0.05:
            # foro: si toglie la parete attorno al punto del tappo (cilindro lungo la direzione del foro)
            for pt in (wall, inner):
                if pt is None:
                    continue
                x0, y0, T = pt
                h, w = T.shape
                X = (np.arange(x0, x0 + w) + 0.5)[None, :]
                Y = (np.arange(y0, y0 + h) + 0.5)[:, None]
                wx, wy = cam.world(X, Y)
                dx, dy = wx - C[0], wy - C[1]
                along = dx * hole_dir[0] + dy * hole_dir[1]
                perp = np.abs(-dx * hole_dir[1] + dy * hole_dir[0])
                # un foro nel fianco della sfera, visto dall'alto, interrompe solo il bordo (parete vista di taglio)
                rim = smooth_arr((along - (self.Rin[0] - 14.0)) / 6.0)
                cut = smooth_arr((hole_r - perp) / 3.0 + 0.5) * rim
                T *= (1 - cut).astype(np.float32)
        add_shape(cv, z, wall, dn=0.045, od=0.010, odc=CYST_ODC)
        add_shape(cv, z, inner, dn=0.050, od=0.004, odc=(0.8, 0.9, 1.1))
        # alone mucoso esterno
        add_shape(cv, z, ellipsoid(cam, cen, Rr, self.R + 10.0), dn=0.005)
        # granuli del materiale cistogeno nella parete esterna
        G = cen + (self.g * (self.R - th_o * 0.5)) @ Rr.T
        if hole_dir is not None and hole_r > 0.05:
            d = G[:, :2] - np.asarray(C)[None, :2]
            along = d @ np.asarray(hole_dir)
            perp = np.abs(-d[:, 0] * hole_dir[1] + d[:, 1] * hole_dir[0])
            keep = ~((along > 0) & (perp < hole_r + 2))
            G = G[keep]
            gr = self.gr[keep]
        else:
            gr = self.gr
        splat_groups(cv, G, gr * 0.9, dn=0.09, od=2.0, odc=CYST_ODC, ngroups=4)
