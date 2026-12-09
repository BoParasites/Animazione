"""Costruzione procedurale delle griglie: distanze con segno, organi, granuli, rumore."""
import math

import numpy as np
from scipy import ndimage

from .vr import Grid, NCH

# canali
SDF, SCAT, AMB, DARK, TINT, REFR, DIM, KIM, FILL, SURF, CIL, SPARE = range(12)


class Builder:
    """Griglia in costruzione con coordinate di riposo (x larghezza, y spessore, z asse lungo)."""

    def __init__(self, lo, hi, h, pad=4):
        lo = np.asarray(lo, float) - pad * h
        hi = np.asarray(hi, float) + pad * h
        n = np.ceil((hi - lo) / h).astype(int) + 1
        self.h = float(h)
        self.lo = lo
        self.nx, self.ny, self.nz = int(n[0]), int(n[1]), int(n[2])
        self.x = (lo[0] + h * np.arange(self.nx)).astype(np.float32)[None, None, :]
        self.y = (lo[1] + h * np.arange(self.ny)).astype(np.float32)[None, :, None]
        self.z = (lo[2] + h * np.arange(self.nz)).astype(np.float32)[:, None, None]
        self.shape = (self.nz, self.ny, self.nx)
        self.ch = np.zeros((NCH,) + self.shape, np.float32)
        self.ch[SDF] = 1e3
        self.ch[DIM] = 1e3

    # ---- utilità di indice
    def box(self, lo, hi):
        """Fette di indice per un sotto-blocco che copre [lo, hi]."""
        i0 = np.floor((np.asarray(lo) - self.lo) / self.h).astype(int)
        i1 = np.ceil((np.asarray(hi) - self.lo) / self.h).astype(int) + 1
        i0 = np.clip(i0, 0, [self.nx, self.ny, self.nz])
        i1 = np.clip(i1, 0, [self.nx, self.ny, self.nz])
        return (slice(i0[2], i1[2]), slice(i0[1], i1[1]), slice(i0[0], i1[0]))

    def coords(self, sl):
        return self.x[:, :, sl[2]], self.y[:, sl[1], :], self.z[sl[0], :, :]

    def grid(self, nc=None):
        """Griglia con i soli canali usati (gli ultimi, se tutti nulli, si tralasciano)."""
        if nc is None:
            nc = NCH
            while nc > 7 and not np.any(self.ch[nc - 1]):
                nc -= 1
        data = np.moveaxis(self.ch[:nc], 0, -1)
        return Grid(np.ascontiguousarray(data), self.h, self.lo)


# ----------------------------------------------------------------------------- distanze

def smin(a, b, k):
    """Unione morbida (polinomiale)."""
    if k <= 0:
        return np.minimum(a, b)
    hh = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * hh - k * hh * (1 - hh)


def smax(a, b, k):
    return -smin(-a, -b, k)


def ellipsoid(x, y, z, c, r):
    """Distanza approssimata da un ellissoide (formula di Quilez)."""
    px, py, pz = x - c[0], y - c[1], z - c[2]
    k0 = np.sqrt((px / r[0]) ** 2 + (py / r[1]) ** 2 + (pz / r[2]) ** 2)
    k1 = np.sqrt((px / r[0] ** 2) ** 2 + (py / r[1] ** 2) ** 2 + (pz / r[2] ** 2) ** 2)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def sphere(x, y, z, c, r):
    return np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) - r


def capsule(x, y, z, a, b, r):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ab = b - a
    L2 = max(float(ab @ ab), 1e-12)
    px, py, pz = x - a[0], y - a[1], z - a[2]
    t = np.clip((px * ab[0] + py * ab[1] + pz * ab[2]) / L2, 0, 1)
    dx, dy, dz = px - t * ab[0], py - t * ab[1], pz - t * ab[2]
    return np.sqrt(dx * dx + dy * dy + dz * dz) - r


def revolution(x, y, z, zs, rx, ry, offx=None, offy=None):
    """Corpo allungato lungo z con sezione ellittica di semiassi rx(z), ry(z) (tabelle su zs) e asse
    eventualmente spostato (offx, offy). Distanza approssimata, da rinormalizzare."""
    zz = np.broadcast_to(z, np.broadcast(x, y, z).shape)
    a = np.interp(zz, zs, rx)
    b = np.interp(zz, zs, ry)
    ox = 0 if offx is None else np.interp(zz, zs, offx)
    oy = 0 if offy is None else np.interp(zz, zs, offy)
    a = np.maximum(a, 1e-3)
    b = np.maximum(b, 1e-3)
    q = np.sqrt(((x - ox) / a) ** 2 + ((y - oy) / b) ** 2)
    d = (q - 1.0) * np.minimum(a, b)
    # chiusura alle estremità
    z0, z1 = zs[0], zs[-1]
    dz = np.maximum(z0 - zz, zz - z1)
    return np.maximum(d, dz)


def renorm(d, h, band=6.0):
    """Rende |grad d| ~ 1 vicino alla superficie (le distanze approssimate la deformano)."""
    gz, gy, gx = np.gradient(d, h)
    g = np.sqrt(gx * gx + gy * gy + gz * gz)
    g = np.clip(g, 0.2, 5.0)
    out = d / g
    far = np.abs(d) > band * h
    out[far] = d[far]
    return out


def tube(B, pts, rad, k=0.0, into=None):
    """Tubo lungo una polilinea (pts (n,3)) con raggio rad (scalare o (n,)): distanza nel sotto-blocco."""
    pts = np.asarray(pts, float)
    rad = np.broadcast_to(np.asarray(rad, float), (len(pts),))
    lo = pts.min(0) - rad.max() - 3 * B.h
    hi = pts.max(0) + rad.max() + 3 * B.h
    sl = B.box(lo, hi)
    x, y, z = B.coords(sl)
    shape = (sl[0].stop - sl[0].start, sl[1].stop - sl[1].start, sl[2].stop - sl[2].start)
    if min(shape) <= 0:
        return sl, None
    d = np.full(shape, 1e3, np.float32)
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ab = b - a
        L2 = max(float(ab @ ab), 1e-12)
        px, py, pz = x - a[0], y - a[1], z - a[2]
        t = np.clip((px * ab[0] + py * ab[1] + pz * ab[2]) / L2, 0, 1)
        dx, dy, dz = px - t * ab[0], py - t * ab[1], pz - t * ab[2]
        r = rad[i] + t * (rad[i + 1] - rad[i])
        di = np.sqrt(dx * dx + dy * dy + dz * dz) - r
        d = smin(d, di, k) if k > 0 else np.minimum(d, di)
    return sl, d


# ----------------------------------------------------------------------------- rumore

def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.int64) * 73856093) ^ (iy.astype(np.int64) * 19349663) ^ (iz.astype(np.int64) * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return ((h & 0xFFFFFF).astype(np.float32) / 16777215.0)


def vnoise(x, y, z, scale, seed=0):
    """Rumore a valori, trilineare, periodo ~scale."""
    x = np.asarray(x) / scale
    y = np.asarray(y) / scale
    z = np.asarray(z) / scale
    x, y, z = np.broadcast_arrays(x, y, z)
    ix, iy, iz = np.floor(x), np.floor(y), np.floor(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)
    fz = fz * fz * (3 - 2 * fz)
    ix, iy, iz = ix.astype(np.int64), iy.astype(np.int64), iz.astype(np.int64)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (fx if dx else 1 - fx) * (fy if dy else 1 - fy) * (fz if dz else 1 - fz)
                out = out + w * _hash(ix + dx, iy + dy, iz + dz, seed)
    return out.astype(np.float32)


def fbm(x, y, z, scale, seed=0, octaves=3):
    v = 0
    a = 1.0
    tot = 0
    for o in range(octaves):
        v = v + a * vnoise(x, y, z, scale / 2 ** o, seed + 31 * o)
        tot += a
        a *= 0.5
    return v / tot


# ----------------------------------------------------------------------------- particelle

def splat(B, chan, pts, rad, amp=1.0, mode='add', mask=None):
    """Somma (o massimo) di gocce gaussiane in un canale: pts (n,3), rad (n,), amp (n,)."""
    pts = np.asarray(pts, float)
    rad = np.broadcast_to(np.asarray(rad, float), (len(pts),))
    amp = np.broadcast_to(np.asarray(amp, float), (len(pts),))
    C = B.ch[chan]
    for p, r, a in zip(pts, rad, amp):
        rr = 2.6 * r + B.h
        sl = B.box(p - rr, p + rr)
        if any(s.stop <= s.start for s in sl):
            continue
        x, y, z = B.coords(sl)
        g = a * np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (r * r))
        if mask is not None:
            g = g * mask[sl]
        if mode == 'max':
            np.maximum(C[sl], g, out=C[sl])
        else:
            C[sl] += g


def shell(d, w):
    """Densità di un guscio sottile attorno alla superficie d = 0."""
    return np.exp(-(d / w) ** 2).astype(np.float32)


def blur(a, sigma_vox):
    return ndimage.gaussian_filter(a, sigma_vox, mode='nearest').astype(np.float32)


def inside(d, w):
    return np.clip(0.5 - d / (2 * w), 0, 1).astype(np.float32)


# ----------------------------------------------------------------------------- composizione

def closest(a, b):
    """Tra due campi di distanza tiene, punto per punto, quello più vicino a zero (con il suo segno):
    così più superfici interne convivono in un solo canale e il gradiente resta quello giusto."""
    return np.where(np.abs(a) <= np.abs(b), a, b)


def put_closest(B, chan, sl, d, strength=None, kchan=None):
    """Inserisce un campo di distanza d (sotto-blocco sl) nel canale delle membrane interne."""
    cur = B.ch[chan][sl]
    sel = np.abs(d) < np.abs(cur)
    cur[sel] = d[sel]
    if kchan is not None and strength is not None:
        k = B.ch[kchan][sl]
        k[sel] = np.broadcast_to(strength, d.shape)[sel] if np.ndim(strength) else strength


def mask_points(B, mask):
    """Coordinate (n,3) dei voxel di una maschera e i loro indici."""
    idx = np.nonzero(mask)
    P = np.stack([B.x[0, 0, idx[2]], B.y[0, idx[1], 0], B.z[idx[0], 0, 0]], 1).astype(np.float64)
    return P, idx


def cells(B, mask, centers, radii, gap=0.6, k=2.5, nuclei=None):
    """Cellule tondeggianti impacchettate: Voronoi ristretto (gap dalla parete) fuso con sfere.
    Ritorna (distanza con segno dalle membrane cellulari nella maschera, indice della cellula)."""
    from scipy.spatial import cKDTree
    centers = np.asarray(centers, float)
    radii = np.broadcast_to(np.asarray(radii, float), (len(centers),))
    P, idx = mask_points(B, mask)
    out = np.full(B.shape, 1e3, np.float32)
    lab = np.full(B.shape, -1, np.int32)
    if len(centers) == 0 or len(P) == 0:
        return out, lab
    kq = 2 if len(centers) > 1 else 1
    dd, ii = cKDTree(centers).query(P, k=kq)
    if kq == 1:
        dd = np.stack([dd, dd + 1e3], 1)
        ii = np.stack([ii, ii], 1)
    wv = (dd[:, 1] - dd[:, 0]) / 2
    dv = gap - wv
    dsph = dd[:, 0] - radii[ii[:, 0]]
    hh = np.clip(0.5 + 0.5 * (dsph - dv) / k, 0, 1)
    dc = dsph * hh + dv * (1 - hh) + k * hh * (1 - hh)
    out[idx] = dc
    lab[idx] = ii[:, 0]
    if nuclei is not None:
        nr = np.broadcast_to(np.asarray(nuclei, float), (len(centers),))
        dn = dd[:, 0] - nr[ii[:, 0]]
        sel = np.abs(dn) < np.abs(out[idx])
        tmp = out[idx]
        tmp[sel] = dn[sel]
        out[idx] = tmp
    return out, lab


def random_in_ellipsoid(rng, n, radii, center=(0, 0, 0), min_dist=0.0, tries=20000, fill=0.9):
    """Punti casuali in un ellissoide con distanza minima (campionamento a rifiuto)."""
    radii = np.asarray(radii, float)
    pts = []
    for _ in range(tries):
        if len(pts) >= n:
            break
        p = rng.uniform(-1, 1, 3)
        if (p ** 2).sum() > fill:
            continue
        q = p * radii + center
        if all(np.linalg.norm(q - r) >= min_dist for r in pts):
            pts.append(q)
    return np.array(pts).reshape(-1, 3)


def merge_dim(B, d, kim, region=None):
    """Aggiunge al canale delle membrane interne un campo di distanza d (tutta la griglia) con intensità kim."""
    cur = B.ch[DIM]
    d = np.broadcast_to(np.asarray(d, np.float32), B.shape)
    sel = np.abs(d) < np.abs(cur)
    if region is not None:
        sel &= region
    cur[sel] = d[sel]
    k = B.ch[KIM]
    k[sel] = (np.broadcast_to(kim, d.shape)[sel] if np.ndim(kim) else kim)


def add_cells(B, mask, centers, radii, nuclei=None, kim=0.6, scat=0.2, fill=0.4, gap=0.5, k=2.0, refr=0.0, rng=None):
    """Cellule impacchettate in una regione: membrane, nuclei, granuli, riempimento. Ritorna (distanza, etichette)."""
    dc, lab = cells(B, mask, centers, radii, gap=gap, k=k, nuclei=nuclei)
    merge_dim(B, dc, kim, region=mask)
    ins = (lab >= 0) & (dc < 0)
    if scat:
        B.ch[SCAT][ins] = np.maximum(B.ch[SCAT][ins], scat)
    if fill:
        B.ch[FILL][ins] = np.maximum(B.ch[FILL][ins], fill)
    if refr and nuclei is not None and rng is not None:
        splat(B, REFR, np.asarray(centers) + rng.normal(0, 0.3, (len(centers), 3)) * np.asarray(nuclei)[:, None],
              np.asarray(nuclei) * 0.35, refr)
    return dc, lab


def balls(B, specs, rng, cell_r=(2.2, 3.2), min_d=None, kim=0.55, scat=0.25, fill=0.45, kball=0.7, refr=0.5):
    """Masse germinali: specs = [(centro, raggio)]. Cellule dentro ogni sfera, più la membrana della sfera."""
    cen, rad, nuc = [], [], []
    mask = np.zeros(B.shape, bool)
    for c, r in specs:
        c = np.asarray(c, float)
        sl = B.box(c - r - 2 * B.h, c + r + 2 * B.h)
        xx, yy, zz = B.coords(sl)
        ds = sphere(xx, yy, zz, c, r).astype(np.float32)
        mask[sl] |= ds < 0
        full = np.full(B.shape, 1e3, np.float32)
        full[sl] = ds
        merge_dim(B, full, kball)
        n = max(1, int((r / np.mean(cell_r)) ** 3 * 0.55))
        pts = random_in_ellipsoid(rng, n, (r * 0.8,) * 3, center=c, min_dist=min_d or cell_r[0] * 1.5, fill=0.95)
        for p in pts:
            rr = rng.uniform(*cell_r)
            cen.append(p)
            rad.append(rr)
            nuc.append(rr * 0.42)
    if cen:
        add_cells(B, mask, np.array(cen), np.array(rad), np.array(nuc), kim=kim, scat=scat, fill=fill, gap=0.35,
                  k=1.2, refr=refr, rng=rng)
    return mask


def body_of_revolution(B, zs, rx, ry=None, offy=None, noise=0.0, seed=0, nscale=8.0):
    """Corpo allungato lungo z con sezione ellittica (tabelle su zs), rinormalizzato, con un poco di rumore."""
    ry = rx if ry is None else ry
    d = revolution(B.x, B.y, B.z, zs, rx, ry, offy=offy).astype(np.float32)
    if noise:
        d = d + noise * (fbm(B.x, B.y, B.z, nscale, seed) - 0.5) * 2
    return renorm(d.astype(np.float32), B.h)
