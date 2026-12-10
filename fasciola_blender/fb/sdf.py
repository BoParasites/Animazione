"""Superfici implicite (distanza con segno) su griglia, unioni morbide e marching cubes.

Le forme organiche con raccordi (ventose che sporgono dal corpo, colletto della redia, rami dell'intestino) sono
più naturali come unione morbida di primitive che come mesh incollate. Ogni primitiva aggiorna solo la parte di
griglia attorno a sé, così anche migliaia di rami restano veloci.
"""
import numpy as np
from skimage.measure import marching_cubes


def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(k - np.abs(a - b), 0, None) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k):
    return -smin(-a, -b, k)


class Grid:
    def __init__(self, lo, hi, h, fill=1e4):
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.h = float(h)
        self.n = (np.ceil((self.hi - self.lo) / h).astype(int) + 1)
        self.d = np.full(tuple(self.n), fill, dtype=np.float32)

    def _region(self, lo, hi):
        i0 = np.clip(np.floor((np.asarray(lo) - self.lo) / self.h).astype(int), 0, self.n - 1)
        i1 = np.clip(np.ceil((np.asarray(hi) - self.lo) / self.h).astype(int) + 1, 0, self.n)
        if np.any(i1 <= i0):
            return None
        sl = tuple(slice(a, b) for a, b in zip(i0, i1))
        X = (self.lo[0] + self.h * np.arange(i0[0], i1[0]))[:, None, None]
        Y = (self.lo[1] + self.h * np.arange(i0[1], i1[1]))[None, :, None]
        Z = (self.lo[2] + self.h * np.arange(i0[2], i1[2]))[None, None, :]
        return sl, X, Y, Z

    def all(self):
        return self._region(self.lo, self.hi)

    def apply(self, fn, lo=None, hi=None, op='union', k=0.0):
        r = self._region(self.lo if lo is None else lo, self.hi if hi is None else hi)
        if r is None:
            return
        sl, X, Y, Z = r
        v = fn(X, Y, Z).astype(np.float32)
        cur = self.d[sl]
        if op == 'union':
            self.d[sl] = smin(cur, v, k)
        elif op == 'subtract':
            self.d[sl] = smax(cur, -v, k)
        elif op == 'intersect':
            self.d[sl] = smax(cur, v, k)
        elif op == 'set':
            self.d[sl] = v

    def mesh(self, level=0.0, step=1):
        d = self.d
        if d.min() >= level or d.max() <= level:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
        v, f, _, _ = marching_cubes(d, level=level, step_size=step, allow_degenerate=False)
        v = self.lo + v * self.h
        return v, f[:, ::-1]


# ----------------------------------------------------------------------------- primitive (vettoriali)
def sphere(c, r):
    c = np.asarray(c, dtype=np.float64)

    def f(X, Y, Z):
        return np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) - r
    return f, c - r, c + r


def _rot_apply(R, X, Y, Z, c):
    x, y, z = X - c[0], Y - c[1], Z - c[2]
    # coordinate locali = R^T (p - c)
    return (R[0, 0] * x + R[1, 0] * y + R[2, 0] * z,
            R[0, 1] * x + R[1, 1] * y + R[2, 1] * z,
            R[0, 2] * x + R[1, 2] * y + R[2, 2] * z)


def ellipsoid(c, radii, R=None):
    c = np.asarray(c, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)
    R = np.eye(3) if R is None else np.asarray(R)

    def f(X, Y, Z):
        x, y, z = _rot_apply(R, X, Y, Z, c)
        k0 = np.sqrt((x / r[0]) ** 2 + (y / r[1]) ** 2 + (z / r[2]) ** 2)
        k1 = np.sqrt((x / r[0] ** 2) ** 2 + (y / r[1] ** 2) ** 2 + (z / r[2] ** 2) ** 2)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)
    m = r.max()
    return f, c - m, c + m


def capsule(a, b, ra, rb=None):
    """Cono arrotondato fra a (raggio ra) e b (raggio rb)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    rb = ra if rb is None else rb
    ba = b - a
    l2 = float(ba @ ba)
    L = np.sqrt(l2)

    if abs(ra - rb) < 1e-9 or L < 1e-9:
        def f(X, Y, Z):
            px, py, pz = X - a[0], Y - a[1], Z - a[2]
            t = np.clip((px * ba[0] + py * ba[1] + pz * ba[2]) / max(l2, 1e-12), 0, 1)
            return np.sqrt((px - t * ba[0]) ** 2 + (py - t * ba[1]) ** 2 + (pz - t * ba[2]) ** 2) - (ra + (rb - ra) * t)
    else:
        rr = ra - rb
        a2 = l2 - rr * rr
        il2 = 1.0 / l2

        def f(X, Y, Z):
            # Inigo Quilez, round cone (due sfere)
            px, py, pz = X - a[0], Y - a[1], Z - a[2]
            y = px * ba[0] + py * ba[1] + pz * ba[2]
            z = y - l2
            qx, qy, qz = px * l2 - ba[0] * y, py * l2 - ba[1] * y, pz * l2 - ba[2] * y
            x2 = qx * qx + qy * qy + qz * qz
            y2 = y * y * l2
            z2 = z * z * l2
            k = np.sign(rr) * rr * rr * x2
            out = np.empty_like(x2)
            c1 = np.sign(z) * a2 * z2 > k
            c2 = np.sign(y) * a2 * y2 < k
            out[...] = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - ra
            out = np.where(c2, np.sqrt(x2 + y2) * il2 - ra, out)
            out = np.where(c1, np.sqrt(x2 + z2) * il2 - rb, out)
            return out
    lo = np.minimum(a - ra, b - rb)
    hi = np.maximum(a + ra, b + rb)
    return f, lo, hi


def torus(c, R_major, r_minor, Rm=None):
    """Toro nel piano XY locale (asse Z locale)."""
    c = np.asarray(c, dtype=np.float64)
    Rm = np.eye(3) if Rm is None else np.asarray(Rm)

    def f(X, Y, Z):
        x, y, z = _rot_apply(Rm, X, Y, Z, c)
        q = np.sqrt(x * x + y * y) - R_major
        return np.sqrt(q * q + z * z) - r_minor
    m = R_major + r_minor
    return f, c - m, c + m


def path(points, radii, grid, k=0.0, op='union'):
    """Tubo lungo una polilinea, come catena di coni arrotondati."""
    P = np.asarray(points, dtype=np.float64)
    R = np.broadcast_to(np.asarray(radii, dtype=np.float64), (len(P),))
    for i in range(len(P) - 1):
        f, lo, hi = capsule(P[i], P[i + 1], R[i], R[i + 1])
        pad = k + grid.h
        grid.apply(f, lo - pad, hi + pad, op=op, k=k)


def add(grid, prim, k=0.0, op='union'):
    f, lo, hi = prim
    pad = k + 2 * grid.h
    grid.apply(f, np.asarray(lo) - pad, np.asarray(hi) + pad, op=op, k=k)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def taubin(v, f, iters=10, lam=0.5, mu=-0.53):
    """Levigatura di Taubin (non restringe la forma) su una mesh triangolare."""
    v = np.asarray(v, dtype=np.float64).copy()
    n = len(v)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    deg = np.bincount(e[:, 0], minlength=n).astype(np.float64)
    deg[deg == 0] = 1
    for _ in range(iters):
        for w in (lam, mu):
            acc = np.zeros_like(v)
            np.add.at(acc, e[:, 0], v[e[:, 1]])
            v += w * (acc / deg[:, None] - v)
    return v


def voronoi_field(centers, X, Y, Z, gap=1.2, chunk=2_000_000):
    """Campo con segno delle cellule di Voronoi (negativo dentro una cellula, a gap/2 dal piano che la separa
    dalla vicina più prossima)."""
    from scipy.spatial import cKDTree
    C = np.asarray(centers, dtype=np.float64)
    tree = cKDTree(C)
    X, Y, Z = np.broadcast_arrays(X, Y, Z)
    shape = X.shape
    Xf, Yf, Zf = X.reshape(-1), Y.reshape(-1), Z.reshape(-1)
    cell = np.empty(Xf.shape, dtype=np.float32)
    for a in range(0, len(Xf), chunk):
        P = np.stack([Xf[a:a + chunk], Yf[a:a + chunk], Zf[a:a + chunk]], -1)
        d, j = tree.query(P, k=2)
        sep = np.linalg.norm(C[j[:, 0]] - C[j[:, 1]], axis=1)
        bdist = (d[:, 1] ** 2 - d[:, 0] ** 2) / (2 * np.maximum(sep, 1e-9))
        cell[a:a + chunk] = 0.5 * gap - bdist
    return cell.reshape(shape), tree


def voronoi_cells(centers, inside, lo, hi, h, gap=1.2, smooth=6):
    """Cellule poliedriche accostate (come le cellule vitelline in un uovo o le cellule di una massa germinale).
    centers: (n,3); inside(X,Y,Z) → distanza con segno del contenitore (negativa dentro).
    Ogni cellula è la sua regione di Voronoi ristretta di gap/2 dai vicini; gli spigoli si arrotondano con la
    levigatura della mesh. Restituisce vertici, facce e l'indice della cellula per vertice."""
    g = Grid(lo, hi, h)
    sl, X, Y, Z = g.all()
    cell, tree = voronoi_field(centers, X, Y, Z, gap)
    cont = inside(*np.broadcast_arrays(X, Y, Z))
    g.d[...] = np.maximum(cell, cont).astype(np.float32)
    v, f = g.mesh()
    if smooth:
        v = taubin(v, f, iters=smooth)
    lab = tree.query(v)[1] if len(v) else np.zeros(0, int)
    return v, f, lab


def dart_throw(region, X, Y, Z, n_max, r_min, rng, margin=0.0, oversample=40):
    """Punti sparsi a distanza minima r_min dentro una regione data come campo su una griglia (negativo dentro,
    con almeno margin di profondità)."""
    from scipy.spatial import cKDTree
    X, Y, Z = np.broadcast_arrays(X, Y, Z)
    ok = np.nonzero(region.reshape(-1) < -margin)[0]
    if len(ok) == 0:
        return np.zeros((0, 3))
    pick = rng.choice(ok, size=min(len(ok), n_max * oversample), replace=False)
    cand = np.stack([X.reshape(-1)[pick], Y.reshape(-1)[pick], Z.reshape(-1)[pick]], -1)
    pts = []
    tree, n_tree = None, 0
    for p in cand:
        if tree is not None and tree.query(p)[0] < r_min:
            continue
        if len(pts) > n_tree and np.min(np.linalg.norm(np.asarray(pts[n_tree:]) - p, axis=1)) < r_min:
            continue
        pts.append(p)
        if len(pts) >= n_max:
            break
        if len(pts) - n_tree >= 64:
            tree, n_tree = cKDTree(np.asarray(pts)), len(pts)
    return np.asarray(pts)
