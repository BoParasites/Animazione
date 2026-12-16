"""Atlante degli organi interni, visti per trasparenza attraverso il tegumento.

Ogni tessera è una proglottide in coordinate (u lungo, v trasversale), con il poro
genitale sul lato v > 0 (le proglottidi col poro dall'altra parte la usano specchiata).

  R: utero delle gravide — tronco mediano e 15–20 rami laterali principali per lato
     (tabella CDC DPDx; altre fonti 12–30), sottili e fitti, che si biforcano
     verso il margine (in T. solium erano 7–13, meno ramificati).
  G: organi delle mature, schematici — testicoli (follicoli sparsi), ovaio
     bilobato (senza il lobo accessorio di T. solium), ghiandola vitellina, vagina
     e dotto deferente. Lo sfintere vaginale di T. saginata non si vede per trasparenza
     e non è disegnato. Disposizione indicativa: serve a dare la giusta "grana", non è
     una tavola anatomica.
"""
import math
import numpy as np

TILE = 512


def _segments_mask(X, Y, segs, soft=0.06):
    """Maschera morbida di segmenti spessi: segs = [(x0, y0, x1, y1, r0, r1)] in mm."""
    m = np.zeros_like(X)
    for x0, y0, x1, y1, r0, r1 in segs:
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy + 1e-12
        t = np.clip(((X - x0) * dx + (Y - y0) * dy) / L2, 0, 1)
        d = np.hypot(X - (x0 + t * dx), Y - (y0 + t * dy))
        r = r0 + (r1 - r0) * t
        m = np.maximum(m, np.clip((r + soft - d) / (2 * soft), 0, 1))
    return m


def _blob(X, Y, cx, cy, rx, ry, soft=0.06):
    d = np.hypot((X - cx) / rx, (Y - cy) / ry)
    return np.clip((1 + soft / min(rx, ry) - d) / (2 * soft / min(rx, ry)), 0, 1)


def _noise2(rng, shape, scale):
    g = rng.random((shape[0] // scale + 3, shape[1] // scale + 3))
    yi = np.arange(shape[0]) / scale; xi = np.arange(shape[1]) / scale
    y0 = yi.astype(int); x0 = xi.astype(int); fy = yi - y0; fx = xi - x0
    fy = fy * fy * (3 - 2 * fy); fx = fx * fx * (3 - 2 * fx)
    a = g[y0][:, x0]; b = g[y0][:, x0 + 1]; c = g[y0 + 1][:, x0]; d = g[y0 + 1][:, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy)[:, None] + (c * (1 - fx) + d * fx) * fy[:, None]


def utero(rng, L=18.0, W=6.4):
    """Utero gravido in una tessera; X lungo (0..L), Y trasversale (-W/2..W/2).

    Proporzioni di una gravida di T. saginata (16–20 × 5–7 mm). I rami principali sono
    più sottili e fitti che in solium e si biforcano (dicotomia) a metà strada e vicino al
    margine. Spessori e angoli dei rami sono stime a occhio.
    """
    n = TILE
    X, Y = np.meshgrid(np.linspace(0, L, n), np.linspace(-W / 2, W / 2, n))
    segs = []
    # tronco mediano, leggermente sinuoso
    pts = np.linspace(0.05 * L, 0.95 * L, 16)
    wob = rng.normal(0, 0.04, 16)
    for i in range(15):
        segs.append((pts[i], wob[i], pts[i + 1], wob[i + 1], 0.24, 0.24))
    for side in (-1, 1):
        nb = rng.integers(15, 21)                         # 15–20 rami principali per lato
        us = np.linspace(0.08, 0.92, nb) + rng.normal(0, 0.006, nb)
        for k in range(nb):
            x0 = us[k] * L
            reach = W / 2 * rng.uniform(0.76, 0.88)
            bend = rng.normal(0, 0.50)                    # verso avanti/indietro
            fs = rng.uniform(0.45, 0.68)                  # punto della prima biforcazione
            m = 5
            prev = (x0, 0.0)
            for j in range(1, m + 1):
                f = fs * j / m
                x = x0 + bend * f * f + 0.10 * math.sin(f * 3 + k)
                y = side * reach * f
                r0 = 0.16 * (1 - 0.30 * (j - 1) / m)
                r1 = 0.16 * (1 - 0.30 * j / m)
                segs.append((prev[0], prev[1], x, y, r0, r1))
                prev = (x, y)
            # biforcazione: due rami che divergono verso il margine, a volte divisi ancora
            rest = reach * (1 - fs)
            for sgn in (-1, 1):
                ang = sgn * rng.uniform(0.30, 0.60) + 0.4 * bend / L
                ln = rest * rng.uniform(0.85, 1.15)
                ex = prev[0] + math.sin(ang) * ln
                ey = prev[1] + side * math.cos(ang) * ln
                mx = 0.5 * (prev[0] + ex) + rng.normal(0, 0.05)
                my = 0.5 * (prev[1] + ey)
                segs.append((prev[0], prev[1], mx, my, 0.11, 0.095))
                segs.append((mx, my, ex, ey, 0.095, 0.07))
                if rng.random() < 0.5:                    # rametti terminali
                    a2 = ang + rng.choice([-1, 1]) * rng.uniform(0.35, 0.6)
                    l2 = ln * rng.uniform(0.3, 0.45)
                    segs.append((mx, my, mx + math.sin(a2) * l2, my + side * math.cos(a2) * l2, 0.07, 0.05))
    m = _segments_mask(X, Y, segs, soft=0.05)
    # uova: grana fine dentro l'utero
    grain = _noise2(rng, (n, n), 3)
    m = m * (0.82 + 0.18 * grain)
    # visto attraverso il tegumento spesso: contorni molto sfumati. Sfocatura in pixel della
    # tessera: lungo la proglottide un pixel è più lungo che in solium (18 vs 12 mm), quindi
    # 6 px qui ≈ 9 px là in millimetri (stessa morbidezza, rami più fitti ancora distinti)
    return _sfoca(m, 6.0)


def _sfoca(a, sig):
    """Sfocatura gaussiana separabile (sig in pixel), bordi a specchio."""
    r = int(3 * sig)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2); k /= k.sum()
    p = np.pad(a, r, mode='reflect')
    p = np.apply_along_axis(lambda v: np.convolve(v, k, 'valid'), 0, p)
    return np.apply_along_axis(lambda v: np.convolve(v, k, 'valid'), 1, p)


def organi(rng, L=4.5, W=6.0):
    """Organi della proglottide matura (schematici)."""
    n = TILE
    X, Y = np.meshgrid(np.linspace(0, L, n), np.linspace(-W / 2, W / 2, n))
    g = np.zeros((n, n))
    # testicoli: follicoli sparsi nel campo dorsale, lontano dall'ovaio
    nt = 170
    tx = rng.uniform(0.10 * L, 0.82 * L, nt * 2); ty = rng.uniform(-0.42 * W, 0.42 * W, nt * 2)
    keep = ~((tx > 0.58 * L) & (np.abs(ty) < 0.30 * W))
    tx, ty = tx[keep][:nt], ty[keep][:nt]
    for x, y in zip(tx, ty):
        r = rng.uniform(0.055, 0.075)
        g = np.maximum(g, 0.55 * _blob(X, Y, x, y, r, r, 0.02))
    # ovaio bilobato: due lobi ai lati della linea mediana, quasi uguali, niente lobo
    # accessorio (che c'è in T. solium)
    g = np.maximum(g, 0.9 * _blob(X, Y, 0.74 * L, -0.14 * W, 0.11 * L, 0.115 * W))
    g = np.maximum(g, 0.9 * _blob(X, Y, 0.74 * L, 0.13 * W, 0.105 * L, 0.11 * W))
    # istmo sottile fra i due lobi
    g = np.maximum(g, 0.6 * _segments_mask(X, Y, [(0.75 * L, -0.06 * W, 0.75 * L, 0.06 * W, 0.05, 0.05)]))
    # ghiandola vitellina: massa compatta posteriore
    g = np.maximum(g, 0.85 * _blob(X, Y, 0.88 * L, -0.02 * W, 0.05 * L, 0.16 * W))
    # utero ancora semplice: tubo mediano
    g = np.maximum(g, 0.5 * _segments_mask(X, Y, [(0.12 * L, 0, 0.68 * L, 0, 0.09, 0.09)]))
    # vagina e dotto deferente verso il poro (lato v > 0, a metà lunghezza)
    g = np.maximum(g, 0.7 * _segments_mask(X, Y, [(0.50 * L, 0.47 * W, 0.62 * L, 0.20 * W, 0.04, 0.035),
                                                    (0.62 * L, 0.20 * W, 0.72 * L, 0.05 * W, 0.035, 0.03)])
                   )
    g = np.maximum(g, 0.6 * _segments_mask(X, Y, [(0.46 * L, 0.47 * W, 0.40 * L, 0.30 * W, 0.035, 0.03),
                                                    (0.40 * L, 0.30 * W, 0.36 * L, 0.18 * W, 0.03, 0.03)]))
    return _sfoca(g, 2.0)


def genera(seed=11, n_tiles=4):
    """RGBA float32 (n_tiles·TILE)², righe dal basso (convenzione di Blender)."""
    rng = np.random.default_rng(seed)
    N = n_tiles * TILE
    img = np.zeros((N, N, 4), np.float32)
    img[..., 3] = 1
    for ty in range(n_tiles):
        for tx in range(n_tiles):
            # l'immagine: asse x = U (lungo la proglottide), asse y = V (trasversale)
            r = utero(rng)            # [iy, ix] con iy = trasversale, ix = lungo
            g = organi(rng)
            sl = (slice(ty * TILE, (ty + 1) * TILE), slice(tx * TILE, (tx + 1) * TILE))
            img[sl[0], sl[1], 0] = r
            img[sl[0], sl[1], 1] = g
    return img
