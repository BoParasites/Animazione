"""Corpo a foglia dei vermi piatti (cercaria, giovane, adulto) e organi ramificati.

Il corpo è una superficie parametrica: t lungo il corpo (0 punta posteriore, 1 punta anteriore), phi attorno alla
sezione (0 margine destro, pi/2 dorso, pi margine sinistro, 3pi/2 ventre). La sezione è una lente: spessa al centro,
sottile ai margini. Le ventose sono incavi con un bordo rilevato, scolpiti direttamente nella superficie.

Gli organi ramificati (ciechi intestinali, testicoli, ovario) crescono con un algoritmo di colonizzazione dello
spazio: i rami avanzano verso punti sparsi nel campo che l'organo occupa, finché lo riempiono. Il raggio dei rami
segue la legge di Murray (r³ del ramo padre = somma degli r³ dei figli).
"""
import math

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from .. import core


class Leaf:
    def __init__(self, L, halfwidth, thickness, dorsal=0.58, edge_exp=1.6, y0=None):
        """halfwidth, thickness: liste di (t, valore/L)."""
        self.L = float(L)
        tw, w = zip(*halfwidth)
        tt, th = zip(*thickness)
        self._w = PchipInterpolator(tw, w)
        self._t = PchipInterpolator(tt, th)
        self.dorsal = dorsal
        self.edge_exp = edge_exp
        self.y0 = -L / 2 if y0 is None else y0
        self.suckers = []           # (centro xy, raggio, profondità cavità, rilievo del bordo, lato)

    # -- forme di base
    def w(self, t):
        return np.clip(self._w(np.clip(t, 0, 1)), 1e-4, None) * self.L

    def T(self, t):
        return np.clip(self._t(np.clip(t, 0, 1)), 1e-4, None) * self.L

    def y(self, t):
        return self.y0 + np.asarray(t) * self.L

    def t_of_y(self, y):
        return (np.asarray(y) - self.y0) / self.L

    def z_top(self, t, x):
        u = np.clip(1 - (np.asarray(x) / self.w(t)) ** 2, 0, 1)
        return self.dorsal * self.T(t) * u ** (self.edge_exp / 2)

    def z_bot(self, t, x):
        u = np.clip(1 - (np.asarray(x) / self.w(t)) ** 2, 0, 1)
        return -(1 - self.dorsal) * self.T(t) * u ** (self.edge_exp / 2)

    def add_sucker(self, t, x, radius, depth, rim, side=-1):
        self.suckers.append((float(t), float(x), float(radius), float(depth), float(rim), side))

    # -- superficie
    def raw(self, t, phi):
        t = np.asarray(t, dtype=np.float64)
        phi = np.asarray(phi, dtype=np.float64)
        c, s = np.cos(phi), np.sin(phi)
        w = self.w(t)
        T = self.T(t)
        x = w * c
        h = np.where(s >= 0, self.dorsal * T, (1 - self.dorsal) * T)
        z = h * np.sign(s) * np.abs(s) ** self.edge_exp
        y = np.broadcast_to(self.y(t), x.shape)
        return np.stack([x, y, z], -1)

    def surface(self, t, phi):
        P = self.raw(t, phi)
        if not self.suckers:
            return P
        P = P.copy()
        s = np.sin(np.asarray(phi, dtype=np.float64))
        for (ts, xs, R, depth, rim, side) in self.suckers:
            ys = float(self.y(ts))
            d = np.sqrt((P[..., 0] - xs) ** 2 + (P[..., 1] - ys) ** 2)
            on_side = np.clip(side * s * 3.0, 0, 1)            # solo sul lato giusto (ventre: side=-1)
            bump = (rim * np.exp(-((d - 0.72 * R) / (0.3 * R)) ** 2) -
                    depth * np.exp(-(d / (0.42 * R)) ** 2))
            P[..., 2] += side * bump * on_side
        return P

    def mesh(self, nu=240, nv=160):
        t = core.cos_spacing(nu)
        phi = np.linspace(0, 2 * np.pi, nv, endpoint=False)
        Tg, PH = np.meshgrid(t, phi, indexing='ij')
        P = self.surface(Tg, PH)
        return core.loft_grid(P)

    def normal(self, t, phi, eps=1e-4):
        p = self.surface(t, phi)
        pt = self.surface(np.clip(t + eps, 0, 1), phi) - self.surface(np.clip(t - eps, 0, 1), phi)
        pp = self.surface(t, phi + eps) - self.surface(t, phi - eps)
        n = np.cross(pt, pp)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
        out = p - np.stack([np.zeros_like(p[..., 0]), p[..., 1], np.zeros_like(p[..., 0])], -1)
        n *= np.sign(np.sum(n * out, -1, keepdims=True) + 1e-12)
        return p, n

    def inside_xy(self, x, y, margin=0.0):
        t = self.t_of_y(y)
        return (t > 0) & (t < 1) & (np.abs(x) < self.w(t) - margin)

    def mid_z(self, t, x, frac=0.0):
        """Quota fra ventre (frac=-1) e dorso (frac=1) nel punto (t, x)."""
        zt = self.z_top(t, x)
        zb = self.z_bot(t, x)
        return 0.5 * (zt + zb) + 0.5 * frac * (zt - zb)

    def depth(self, X, Y, Z):
        """Profondità approssimata sotto la superficie (positiva dentro, negativa fuori; non è una distanza
        esatta, ma basta per ritagliare strati e regioni interne)."""
        t = self.t_of_y(Y)
        tc = np.clip(t, 0, 1)
        w = self.w(tc)
        xa = np.abs(X)
        d = w - xa
        d = np.minimum(d, self.z_top(tc, np.minimum(xa, w)) - Z)
        d = np.minimum(d, Z - self.z_bot(tc, np.minimum(xa, w)))
        d = np.minimum(d, t * self.L)
        d = np.minimum(d, (1 - t) * self.L)
        return d

    def perimeter_phi(self, t, n):
        """n angoli phi equidistanti lungo il contorno della sezione t (per gli anelli di spine)."""
        ph = np.linspace(0, 2 * np.pi, 721)
        P = self.raw(np.full_like(ph, t), ph)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        target = np.linspace(0, d[-1], n, endpoint=False)
        return np.interp(target, d, ph)


# ----------------------------------------------------------------------------- spine del tegumento
def spine_points(leaf, rng, rings=(), scattered=0, scatter_t=(0.0, 1.0), scatter_density=None,
                 tilt=0.35, size=(1.0, 1.0), avoid=(), ring_jitter=0.0):
    """Punti, orientamenti e scale delle spine.
    rings: lista di (t, numero di spine) per gli anelli anteriori.
    scattered: numero di spine sparse fra scatter_t; scatter_density(t, phi) → peso relativo.
    avoid: lista di (t, x, raggio) dove non mettere spine (aperture delle ventose)."""
    T, PH = [], []
    for (t, n) in rings:
        ph = leaf.perimeter_phi(t, n) + rng.uniform(0, 2 * np.pi / max(n, 1))
        ph = ph + rng.normal(0, 0.25 * 2 * np.pi / max(n, 1), n) * (ring_jitter > 0)
        T.append(np.full(n, t) + rng.normal(0, ring_jitter, n) if ring_jitter > 0 else np.full(n, t))
        PH.append(ph)
    if scattered:
        k = scattered * 6
        t = rng.uniform(*scatter_t, k)
        ph = rng.uniform(0, 2 * np.pi, k)
        w = np.ones(k) if scatter_density is None else scatter_density(t, ph)
        # peso per area: la sezione è più larga dove w(t) è grande
        w = w * leaf.w(t)
        keep = rng.uniform(0, w.max(), k) < w
        t, ph = t[keep][:scattered], ph[keep][:scattered]
        T.append(t)
        PH.append(ph)
    t = np.concatenate(T) if T else np.zeros(0)
    ph = np.concatenate(PH) if PH else np.zeros(0)
    p, n = leaf.normal(t, ph)
    ok = np.ones(len(t), bool)
    for (ta, xa, ra) in avoid:
        ya = float(leaf.y(ta))
        ok &= np.hypot(p[:, 0] - xa, p[:, 1] - ya) > ra
    p, n, t = p[ok], n[ok], t[ok]
    back = np.array([0.0, -1.0, 0.0])
    tang = back - np.sum(n * back, -1, keepdims=True) * n
    tang /= np.linalg.norm(tang, axis=-1, keepdims=True) + 1e-9
    zdir = np.cos(tilt) * n + np.sin(tilt) * tang
    rot = core.euler_from_frame(zdir, tang)
    scl = rng.uniform(size[0], size[1], len(p))
    ph = rng.uniform(0, 2 * np.pi, len(p))
    return p, rot, scl, ph, t


def spine_mesh(length, width, points=1, thickness=None):
    """Spina: lama piatta che sporge dalla pelle verso dietro (asse Z locale = in fuori, Y = verso la coda).
    Con points > 1 la punta è divisa in denti (spine "a più punte" dell'adulto)."""
    th = thickness or 0.18 * width
    # contorno nel piano (u lungo la spina, v trasversale), poi estruso di th
    us, vs = [0.0], [-0.5 * width]
    if points <= 1:
        us += [0.55 * length, length, 0.55 * length]
        vs += [-0.42 * width, 0.0, 0.42 * width]
    else:
        tooth = width / points
        us.append(0.72 * length)
        vs.append(-0.5 * width)
        for k in range(points):
            v0 = -0.5 * width + k * tooth
            us += [length * (0.95 + 0.05 * math.sin(k * 1.7)), 0.8 * length]
            vs += [v0 + 0.5 * tooth, v0 + tooth]
        us.append(0.72 * length)
        vs.append(0.5 * width)
    us.append(0.0)
    vs.append(0.5 * width)
    U = np.array(us)
    Vv = np.array(vs)
    n = len(U)
    # la spina esce dalla pelle inclinata di ~20°: u va lungo (0, cos, sin) nel piano YZ locale
    a = math.radians(20)
    def place(u, v, w):
        return np.stack([v, u * math.cos(a) - w * math.sin(a), u * math.sin(a) + w * math.cos(a)], -1)
    top = place(U, Vv, np.full(n, th / 2))
    bot = place(U, Vv, np.full(n, -th / 2))
    V = np.concatenate([top, bot])
    F = [list(range(n)), list(range(2 * n - 1, n - 1, -1))]
    for i in range(n):
        j = (i + 1) % n
        F.append([i, j, n + j, n + i])
    return V, F


# ----------------------------------------------------------------------------- crescita dei rami
def colonize(roots, attractors, step, infl, kill, max_iter=400, fixed=None, jitter=0.0, rng=None):
    """Colonizzazione dello spazio in 2D/3D. roots: (k,dim) nodi iniziali (fixed: indici dei nodi del tronco già
    collegati fra loro, con i loro genitori). jitter: deviazione casuale della direzione di crescita (rami meno
    dritti). Restituisce nodi (n,dim) e genitore di ogni nodo (-1 = radice)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    nodes = [np.asarray(r, dtype=np.float64) for r in roots]
    parent = list(fixed) if fixed is not None else [-1] * len(nodes)
    A = np.asarray(attractors, dtype=np.float64)
    alive = np.ones(len(A), bool)
    for _ in range(max_iter):
        if not alive.any():
            break
        tree = cKDTree(np.asarray(nodes))
        idx_alive = np.nonzero(alive)[0]
        d, j = tree.query(A[idx_alive], distance_upper_bound=infl)
        ok = np.isfinite(d)
        if not ok.any():
            break
        grow = {}
        for a, jj in zip(idx_alive[ok], j[ok]):
            v = A[a] - nodes[jj]
            nv = np.linalg.norm(v)
            if nv > 1e-9:
                grow.setdefault(jj, []).append(v / nv)
        new = 0
        for jj, dirs in grow.items():
            dvec = np.sum(dirs, 0)
            nd = np.linalg.norm(dvec)
            if nd < 1e-6:
                continue
            dvec = dvec / nd
            if jitter > 0:
                dvec = dvec + jitter * rng.normal(size=dvec.shape)
                dvec /= np.linalg.norm(dvec) + 1e-12
            p = nodes[jj] + step * dvec
            nodes.append(p)
            parent.append(jj)
            new += 1
        if not new:
            break
        tree = cKDTree(np.asarray(nodes))
        hit = tree.query_ball_point(A[idx_alive], kill)
        for a, h in zip(idx_alive, hit):
            if h:
                alive[a] = False
    return np.asarray(nodes), np.asarray(parent)


def murray_radii(parent, r_tip, exponent=3.0, r_max=None):
    n = len(parent)
    children = [[] for _ in range(n)]
    for i, p in enumerate(parent):
        if p >= 0:
            children[p].append(i)
    r = np.full(n, r_tip, dtype=np.float64)
    order = np.argsort([_depth(parent, i) for i in range(n)])[::-1]
    for i in order:
        if children[i]:
            r[i] = sum(r[c] ** exponent for c in children[i]) ** (1 / exponent)
    if r_max is not None:
        r = np.minimum(r, r_max)
    return r


_depth_cache = {}


def _depth(parent, i):
    d = 0
    while parent[i] >= 0:
        i = parent[i]
        d += 1
    return d


def branches(parent):
    """Spezza l'albero in rami (liste di indici) fra radici, biforcazioni e punte."""
    n = len(parent)
    children = [[] for _ in range(n)]
    for i, p in enumerate(parent):
        if p >= 0:
            children[p].append(i)
    out = []
    starts = [i for i in range(n) if parent[i] < 0]
    stack = [(s, None) for s in starts]
    while stack:
        s, prev = stack.pop()
        path = [prev, s] if prev is not None else [s]
        cur = s
        while len(children[cur]) == 1:
            cur = children[cur][0]
            path.append(cur)
        out.append(path)
        for c in children[cur]:
            stack.append((c, cur))
    return out
