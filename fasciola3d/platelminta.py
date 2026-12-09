"""Corpo dei distomi (cercaria, metacercaria, giovane, adulto) in unità normalizzate: lunghezza del corpo 150,
asse z (bocca verso +z), larghezza lungo x, spessore lungo y (ventre verso -y).

Un solo costruttore con parametri per stadio, così le trasformazioni fra stadi restano coerenti.
Anatomia dai manuali e dal primo video (fasciola/adulto.py, giovane.py, cercaria.py); proporzioni stimate
dove non indicato:
  cercaria: corpo 280 x 190 µm (stima), ventosa orale e ventrale, faringe, due ciechi semplici, cellule
            cistogene granulose ai lati, vescica escretrice; coda semplice ~560 µm (stima);
  giovane appena uscito dalla cisti ~290 µm: come il corpo della cercaria, senza cellule cistogene;
  adulto 27 x 12 mm: cono cefalico e spalle, ciechi molto ramificati, due testicoli ramificati uno dietro
            l'altro, ovario ramificato, vitellogeni ai lati, utero avvolto con uova fra ventosa e ovario.
"""
import math

import numpy as np

from . import campi as C

ZH = 75.0


def leaf(z, p):
    """Mezza larghezza del corpo lungo l'asse."""
    u = (np.asarray(z, float) + ZH) / (2 * ZH)          # 0 coda, 1 bocca
    w = p['w']
    if p.get('cone', 0) > 0:
        # adulto: cono cefalico stretto, spalle, corpo che si allarga e si restringe verso la coda
        cone = p['cone']
        body = np.sin(np.clip(u / 0.80, 0, 1) * math.pi * 0.62) ** 0.85
        body = body * (1 - 0.15 * np.clip((u - 0.55) / 0.25, 0, 1))
        head = 0.30 * np.sqrt(np.clip(1 - ((u - 0.86) / 0.145) ** 2, 0, 1))
        sh = 1 / (1 + np.exp(-(0.835 - u) / 0.012))
        r = body * sh + head * (1 - sh)
        r = r * cone + (1 - cone) * np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1)) ** 0.9
        return w * np.maximum(r, 0.0)
    a = p.get('front', 0.85)
    s = 2 * u - 1
    e = np.sqrt(np.clip(1 - s ** 2, 0, 1))
    # più pieno di un'ellisse nel mezzo, ellittico alle estremità (un profilo più tozzo di un'ellisse
    # fino in punta dà un'estremità piatta, che sembra tagliata)
    q = np.abs(s) ** 6
    r = e ** a * (1 - q) + e * q
    r = r * (1 - p.get('taper', 0.1) * np.clip(1 - 2 * u, 0, 1))
    return w * r


def thick(z, p):
    u = (np.asarray(z, float) + ZH) / (2 * ZH)
    s = 2 * u - 1
    e = np.sqrt(np.clip(1 - s ** 2, 0, 1))
    q = np.abs(s) ** 6
    return p['t'] * (e ** 0.6 * (1 - q) + e * q) + 0.5 * e


def body_sdf(B, p):
    if p.get('cone', 0) == 0:
        return _oval_sdf(B, p)
    zs = C.zspace(-ZH - 0.2, ZH + 0.2, 1000)
    rx = np.maximum(leaf(zs, p), 0.3)
    ry = np.maximum(thick(zs, p), 0.3)
    # sezione: ellisse un poco appiattita (il bordo è sottile nell'adulto)
    d = C.revolution(B.x, B.y, B.z, zs, rx, ry, offy=np.full_like(zs, p.get('arch', 0.0)))
    d = d.astype(np.float32)
    if p.get('flat', 0) > 0:
        # bordo sottile: superellisse verso l'esterno
        a = np.interp(B.z, zs, rx)
        b = np.interp(B.z, zs, ry)
        q = np.abs(B.x) / np.maximum(a, 1e-3)
        yy = b * np.sqrt(np.clip(1 - q ** 2.6, 0, 1)) ** 0.75
        d2 = np.maximum(np.abs(B.y - p.get('arch', 0.0)) - yy, (q - 1) * np.minimum(a, 30))
        d = (1 - p['flat']) * d + p['flat'] * d2
    if p.get('noise', 0):
        d = d + p['noise'] * (C.fbm(B.x, B.y, B.z, 6.0, p.get('seed', 1)) - 0.5) * 2
    return C.renorm(d.astype(np.float32), B.h)


def _oval_sdf(B, p):
    """Corpi ovali (cercaria, giovane): ellissoide deformato lungo l'asse. Vicino alle punte il profilo è
    esattamente quello dell'ellissoide, la cui distanza è buona; la distanza dei corpi di rivoluzione
    generici invece si piega alle estremità (normali rumorose, doppi bordi)."""
    w, t = p['w'], p['t'] + 0.5
    zs = np.linspace(-ZH, ZH, 1201)
    e = np.sqrt(np.clip(1 - (zs / ZH) ** 2, 0, 1))
    ok = e > 0.02
    f = np.interp(zs, zs[ok], leaf(zs[ok], p) / (w * e[ok]))
    g = np.interp(zs, zs[ok], thick(zs[ok], p) / (t * e[ok]))
    F = np.interp(B.z, zs, f).astype(np.float32)
    G = np.interp(B.z, zs, g).astype(np.float32)
    ar = p.get('arch', 0.0)
    d = C.ellipsoid(B.x / F, (B.y - ar) / G, B.z, (0, 0, 0), (w, t, ZH)) * np.minimum(F, G)
    if p.get('noise', 0):
        d = d + p['noise'] * (C.fbm(B.x, B.y, B.z, 6.0, p.get('seed', 1)) - 0.5) * 2
    return C.renorm(d.astype(np.float32), B.h)


def tree(rng, start, ang, length, width, depth, zlim, xlim, out, side):
    """Ramificazione in 2D (x, z) per i ciechi dell'adulto: segmenti (a, b, raggio)."""
    x, z = start
    seg = max(2.0, length / 5)
    pts = [(x, z)]
    a = ang
    for k in range(5):
        a += rng.normal(0, 0.18)
        x2 = x + seg * math.sin(a)
        z2 = z + seg * math.cos(a)
        lim = xlim(z2)
        if abs(x2) > lim - width - 0.6:
            break
        x, z = x2, z2
        pts.append((x, z))
        if depth > 0 and k in (1, 3) and rng.uniform() < 0.85:
            na = a + side * rng.uniform(0.35, 0.8)
            tree(rng, (x, z), na, length * 0.62, width * 0.72, depth - 1, zlim, xlim, out, side)
    out.append((np.array(pts), width))


def build(p, lo, hi, h, seed=7):
    """Griglia di uno stadio. p: dizionario dei parametri (vedi STAGES)."""
    rng = np.random.default_rng(seed)
    B = C.Builder(lo, hi, h)
    x, y, z = B.x, B.y, B.z
    d = body_sdf(B, p)
    # ventosa ventrale: un poco sporgente sul ventre
    vs = p['vs']            # (z, raggio)
    vsc = np.array([0.0, -thick(vs[0], p) * 0.55 + p.get('arch', 0.0), vs[0]])
    dvs_out = C.sphere(x, y, z, vsc + np.array([0, -vs[1] * 0.25, 0]), vs[1] * 0.92)
    d = C.smin(d, dvs_out.astype(np.float32), 3.0 * vs[1] / 20)
    if p.get('socket', 0):
        # incavo per l'attacco della coda (cercaria)
        ds = C.ellipsoid(x, y, z, (0, 0, -ZH - 1.0), (5.5, 4.5, 3.5))
        d = C.smax(d, -ds, 1.0)
    d = C.renorm(d.astype(np.float32), h)
    B.ch[C.SDF] = d
    inside = d < 0
    # tegumento: superficie interna
    teg = p.get('teg', 1.2)
    C.merge_dim(B, -(d + teg), 0.35)
    # ventose: sfere muscolari con lume
    os_ = p['os']           # (z, raggio)
    osc = np.array([0.0, -thick(os_[0], p) * 0.15 + p.get('arch', 0.0), os_[0]])
    for c, r, op in ((osc, os_[1], np.array([0, -0.4, 1.0])), (vsc, vs[1], np.array([0, -1.0, 0.1]))):
        op = op / np.linalg.norm(op)
        dm = C.sphere(x, y, z, c, r).astype(np.float32)
        lum = C.ellipsoid(x, y, z, c + op * r * 0.55, (r * 0.42, r * 0.42, r * 0.42)).astype(np.float32)
        dm = C.smax(dm, -lum, r * 0.15)
        C.merge_dim(B, dm, 0.85)
        C.merge_dim(B, lum, 0.55)
        mm = (dm < 0) & inside
        B.ch[C.FILL][mm] = 0.85
        B.ch[C.SCAT][mm] = 0.05
        B.ch[C.TINT][mm] = 1.0
        for k in (0.55, 0.78):
            dk = C.sphere(x, y, z, c, r * k).astype(np.float32)
            C.merge_dim(B, dk, 0.22, region=mm)
        # bocca / apertura della ventosa: il corpo si apre un poco
    # faringe ed esofago
    phz, phr = p['ph']
    phc = np.array([0.0, osc[1], phz])
    dph = C.ellipsoid(x, y, z, phc, (phr, phr * 0.85, phr * 1.25)).astype(np.float32)
    C.merge_dim(B, C.renorm(dph, h), 0.8)
    B.ch[C.FILL][(dph < 0) & inside] = 0.8
    B.ch[C.TINT][(dph < 0) & inside] = 1.0
    zb = p['bif']           # quota della biforcazione
    sl, de = C.tube(B, np.array([[0, osc[1], phz - phr * 1.1], [0, osc[1] * 0.6, zb]]), p['gw'] * 0.45)
    if de is not None:
        full = np.full(B.shape, 1e3, np.float32)
        full[sl] = de
        C.merge_dim(B, full, 0.5)
    # ciechi
    gut = np.full(B.shape, 1e3, np.float32)
    gw = p['gw']
    zt = p.get('gut_end', -ZH * 0.85)
    for sx_ in (-1, 1):
        zz = np.linspace(zb, zt, 26)
        xx = sx_ * (0.18 * leaf(zb, p) + (0.50 * leaf(zz, p) - 0.18 * leaf(zb, p)) * np.clip((zb - zz) / 14, 0, 1))
        pts = np.stack([xx, np.full_like(zz, 0.15 * thick(zz, p).mean() * 0 + p.get('arch', 0.0)), zz], 1)
        pts = np.vstack([[[0, osc[1] * 0.6, zb]], pts])
        sl, dg = C.tube(B, pts, gw, k=gw * 0.5)
        if dg is not None:
            gut[sl] = np.minimum(gut[sl], dg)
        if p.get('branch', 0) > 0:
            segs = []
            for k, zz0 in enumerate(np.linspace(zb - 6, zt + 4, int(p['nbranch']))):
                xa = sx_ * 0.5 * leaf(zz0, p)
                ang = sx_ * (math.pi / 2 + rng.normal(0.25, 0.15))
                tree(rng, (xa, zz0), ang, p['branch'] * leaf(zz0, p), gw * 0.62, p.get('bdepth', 2),
                     lambda q: 0, lambda q: leaf(q, p) * 0.94, segs, -sx_)
                # rami mediali corti
                if p.get('medial', 0) and rng.uniform() < 0.6:
                    tree(rng, (xa, zz0), -ang * 0.6, 0.18 * leaf(zz0, p), gw * 0.5, 0,
                         lambda q: 0, lambda q: leaf(q, p) * 0.94, segs, sx_)
            for pts2, wd in segs:
                P3 = np.stack([pts2[:, 0], np.full(len(pts2), p.get('arch', 0.0)), pts2[:, 1]], 1)
                sl, dg = C.tube(B, P3, np.linspace(wd, wd * 0.75, len(P3)), k=wd * 0.4)
                if dg is not None:
                    gut[sl] = C.smin(gut[sl], dg, wd * 0.5)
    C.merge_dim(B, gut, 0.65)
    ing = (gut < 0) & inside
    B.ch[C.DARK][ing] = p.get('gut_dark', 0.1)
    B.ch[C.AMB][ing] = p.get('gut_amb', 0.3)
    B.ch[C.SCAT][ing] = p.get('gut_scat', 0.4)
    B.ch[C.FILL][ing] = p.get('gut_fill', 0.2)
    B.ch[C.TINT][ing] = 1.0
    # vescica escretrice
    if p.get('bladder', 0):
        bc = np.array([0.0, p.get('arch', 0.0), -ZH * 0.80])
        br = p['bladder']
        db = C.ellipsoid(x, y, z, bc, (br * 1.3, br * 0.8, br)).astype(np.float32)
        C.merge_dim(B, C.renorm(db, h), 0.7)
        if p.get('concr', 0):
            pts = C.random_in_ellipsoid(rng, int(p['concr']), (br * 1.1, br * 0.6, br * 0.8), center=bc, min_dist=1.2)
            C.splat(B, C.REFR, pts, 0.75, 0.9)
    # cellule cistogene (cercaria): molte cellule granulose ai lati e sul dorso
    if p.get('cyst', 0) > 0:
        n = int(p['cyst'])
        pts, rad = [], []
        for _ in range(60000):
            if len(pts) >= n:
                break
            q = np.array([rng.uniform(-1, 1) * p['w'], rng.uniform(-1, 1) * p['t'], rng.uniform(-ZH, ZH)])
            lw, lt = leaf(q[2], p), thick(q[2], p)
            if lw <= 2 or (q[0] / lw) ** 2 + (q[1] / lt) ** 2 > 0.78:
                continue
            if abs(q[0]) < 0.30 * lw and q[1] < 0.2 * lt:
                continue          # lascia libero il centro ventrale (ventose, intestino)
            if np.linalg.norm(q - osc) < os_[1] + 3 or np.linalg.norm(q - vsc) < vs[1] + 3:
                continue
            if all(np.linalg.norm(q - r_) > 4.2 for r_ in pts[-60:]):
                pts.append(q)
                rad.append(rng.uniform(3.6, 5.2))
        pts = np.array(pts)
        rad = np.array(rad)
        mask = inside & (d < -teg - 0.3)
        dc, lab = C.cells(B, mask, pts, rad, gap=0.4, k=1.4, nuclei=rad * 0.32)
        cellm = (lab >= 0) & (dc < 0)
        # solo dove c'è davvero una cellula (vicino al suo centro)
        near = np.zeros(B.shape, bool)
        near[cellm] = True
        C.merge_dim(B, np.where(near, dc, 1e3).astype(np.float32), 0.5 * p.get('cyst_k', 1.0))
        B.ch[C.SCAT][near] = 0.95 * p.get('cyst_k', 1.0)
        B.ch[C.AMB][near] = 0.55 * p.get('cyst_k', 1.0)
        B.ch[C.FILL][near] = 0.35
    # gonadi, vitellogeni, utero (adulto)
    if p.get('gonads', 0) > 0:
        _gonads(B, p, rng, inside, vsc)
    # spine del tegumento: puntini rifrangenti sulla superficie
    if p.get('spines', 0) > 0:
        P, idx = C.mask_points(B, (np.abs(d) < h * 0.8) & (z > -ZH * 0.2))
        if len(P):
            sel = rng.choice(len(P), size=min(len(P), int(p['spines'])), replace=False)
            C.splat(B, C.REFR, P[sel], h * 0.8, 0.6)
    # parenchima
    par = inside & (B.ch[C.SCAT] == 0)
    B.ch[C.SCAT][par] = p.get('par_scat', 0.12)
    B.ch[C.FILL][inside] = np.maximum(B.ch[C.FILL][inside], p.get('par_fill', 0.2))
    B.ch[C.TINT][inside] = np.maximum(B.ch[C.TINT][inside], p.get('tint', 0.4))
    for ch in (C.SCAT, C.FILL, C.TINT, C.AMB, C.DARK, C.REFR):
        B.ch[ch] *= inside
    g = B.grid()
    g.anat = dict(os=osc, vs=vsc, pore=np.array([0.0, vsc[1] + vs[1] * 0.4, vs[0] + vs[1] * 1.25]))
    return g


def _gonads(B, p, rng, inside, vsc):
    x, y, z = B.x, B.y, B.z
    k = p['gonads']
    ar = p.get('arch', 0.0)
    # testicoli: due masse ramificate in serie nella metà posteriore
    segs = []
    for zc in (-ZH * 0.12, -ZH * 0.42):
        for _ in range(9):
            a = rng.uniform(0, 2 * math.pi)
            tree(rng, (rng.normal(0, 2.0), zc), a, 0.35 * leaf(zc, p), 1.1 * k, 1,
                 lambda q: 0, lambda q: leaf(q, p) * 0.55, segs, 1 if rng.uniform() < 0.5 else -1)
    test = np.full(B.shape, 1e3, np.float32)
    for pts2, wd in segs:
        P3 = np.stack([pts2[:, 0], np.full(len(pts2), ar + 0.3), pts2[:, 1]], 1)
        sl, dt = C.tube(B, P3, wd, k=wd * 0.5)
        if dt is not None:
            test[sl] = C.smin(test[sl], dt, wd * 0.6)
    C.merge_dim(B, test, 0.55)
    mt = (test < 0) & inside
    B.ch[C.FILL][mt] = 0.65
    B.ch[C.SCAT][mt] = 0.35
    B.ch[C.TINT][mt] = 0.2
    # ovario: ramificato, a destra, davanti ai testicoli
    segs = []
    zc = ZH * 0.18
    for _ in range(5):
        tree(rng, (leaf(zc, p) * 0.22, zc), rng.uniform(0, 2 * math.pi), 0.18 * leaf(zc, p), 0.9 * k, 1,
             lambda q: 0, lambda q: leaf(q, p) * 0.5, segs, 1)
    ov = np.full(B.shape, 1e3, np.float32)
    for pts2, wd in segs:
        P3 = np.stack([pts2[:, 0], np.full(len(pts2), ar + 0.6), pts2[:, 1]], 1)
        sl, dt = C.tube(B, P3, wd, k=wd * 0.5)
        if dt is not None:
            ov[sl] = C.smin(ov[sl], dt, wd * 0.6)
    C.merge_dim(B, ov, 0.55)
    mo = (ov < 0) & inside
    B.ch[C.FILL][mo] = 0.7
    B.ch[C.TINT][mo] = 0.3
    # vitellogeni: follicoli lungo i margini laterali
    pts = []
    for zz in np.linspace(-ZH * 0.92, ZH * 0.42, 70):
        lw = leaf(zz, p)
        for sx_ in (-1, 1):
            for _ in range(2):
                xx = sx_ * lw * rng.uniform(0.70, 0.90)
                pts.append((xx, ar + rng.normal(0, 0.6), zz + rng.normal(0, 1.0)))
    pts = np.array(pts)
    C.splat(B, C.SCAT, pts, 1.3 * k, 0.9, mode='max', mask=inside)
    C.splat(B, C.AMB, pts, 1.3 * k, 0.35, mode='max', mask=inside)
    C.splat(B, C.FILL, pts, 1.4 * k, 0.6, mode='max', mask=inside)
    # utero: tubo avvolto fra la ventosa ventrale e l'ovario, pieno di uova (puntini ambrati)
    upts = []
    zz = vsc[2] - 3
    xx = 0.0
    for kk in range(60):
        zz -= 0.55
        xx = 0.30 * leaf(zz, p) * math.sin(kk * 0.9)
        upts.append((xx, ar - 0.3, zz))
        if zz < ZH * 0.24:
            break
    upts = np.array(upts)
    sl, du = C.tube(B, upts, 1.5 * k, k=1.0)
    if du is not None:
        full = np.full(B.shape, 1e3, np.float32)
        full[sl] = du
        C.merge_dim(B, full, 0.4)
        mu = (full < 0) & inside
        B.ch[C.AMB][mu] = 1.0
        B.ch[C.DARK][mu] = 0.15
        eggs = upts[rng.choice(len(upts), size=160, replace=True)] + rng.normal(0, 0.6, (160, 3))
        C.splat(B, C.REFR, eggs, 0.55 * k, 0.55)


# ----------------------------------------------------------------------------- stadi
CERC = dict(w=51.0, t=19.0, front=0.75, taper=0.18, os=(58.0, 14.0), vs=(-4.0, 15.5), ph=(42.0, 5.0), bif=30.0,
            gw=3.6, gut_end=-58.0, bladder=7.0, cyst=230, socket=1, par_scat=0.10, par_fill=0.22, tint=0.45,
            gut_scat=0.3, gut_amb=0.2)
JUV = dict(CERC, cyst=0, socket=0, w=47.0, t=15.0, front=0.8, taper=0.25, spines=1500, bladder=7.5, concr=40,
           par_scat=0.10, gut_scat=0.45, gut_amb=0.4, gut_dark=0.15)
# la giovane fasciola contratta nella cisti: corpo tondo (in unità della cercaria)
CONTR = dict(JUV, w=44.0, t=30.0, front=0.6, taper=0.0, spines=0, concr=60)
J1 = dict(JUV, w=44.0, t=10.0, branch=0.25, nbranch=7, bdepth=0, gw=3.0, spines=2500, gut_dark=0.35, gut_amb=0.6)
J2 = dict(J1, w=38.0, t=6.0, cone=0.6, branch=0.5, nbranch=12, bdepth=1, gw=2.2, os=(66.0, 5.5), vs=(48.0, 7.0),
          ph=(60.0, 2.6), bif=55.0, gonads=0.5, bladder=0, concr=0, flat=0.5, gut_dark=0.55, spines=3000)
ADULT = dict(J2, w=33.0, t=4.2, cone=1.0, branch=0.62, nbranch=22, bdepth=2, gw=1.6, os=(70.0, 3.2), vs=(56.0, 4.6),
             ph=(66.5, 1.7), bif=63.0, gonads=1.0, flat=0.8, gut_dark=1.0, gut_amb=0.9, gut_scat=0.04,
             gut_fill=0.0, spines=5000, medial=1, par_scat=0.18, par_fill=0.26, tint=0.7, noise=0.25)

# materiali: corpo dei distomi; l'adulto, sottile, ha bisogno di un assorbimento più forte (ln piccolo)
# perché l'intestino pieno di sangue digerito risalti scuro
FLUKE_MAT = dict(kmem=0.95, cmem=(1.0, 0.95, 0.86), f0=0.05, pang=1.5, wb=0.45, wbi=0.45, kim=0.55,
                 cim=(1.0, 0.95, 0.88), ksc=0.8, csc=(1.0, 0.92, 0.80), gs=1.5, gr=0.34, kfill=0.10,
                 cfill=(0.95, 0.9, 0.82), ln=20, a0=0.12, aamb=(0.3, 0.7, 1.5), adark=(3.0, 3.4, 3.9),
                 kref=1.8, cref=(1.0, 0.95, 0.85), kspec=1.0, pspec=70, kspec2=0.12, pspec2=8, ktint=0.6,
                 ctint=(1.0, 0.84, 0.64), stepin=0.55)
ADULT_MAT = dict(FLUKE_MAT, ln=7.0, a0=0.05, adark=(3.4, 3.9, 4.4), aamb=(0.25, 0.6, 1.3), kfill=0.13,
                 ktint=0.8, ctint=(1.0, 0.80, 0.62))
