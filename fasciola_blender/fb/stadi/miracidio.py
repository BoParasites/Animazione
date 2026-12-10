"""Miracidio.

Dal video di riferimento (Bennett & Barlow 2021): appena uscito dall'uovo (1:26–1:28) e mentre nuota (1:43) è
quasi cilindrico, circa 3,5–4 volte più lungo che largo, con la testa arrotondata e la parte posteriore che si
assottiglia appena prima della punta; traslucido e granuloso; la macchia oculare è una X scura nel terzo
anteriore; le ciglia si vedono come un bordo sfrangiato corto che tremola. Attaccati alla lumaca (1:41–2:05)
sembrano più tozzi (circa 2,3:1), forse perché già contratti. Nuota veloce ruotando sul suo asse e si piega a
banana quando cambia direzione.

Dati: lunghezza 136 µm (Hussein et al. 2010, che danno 74 µm di larghezza su esemplari fissati: qui 37 µm,
cioè le proporzioni del video); ciglia con coordinazione metacronale dexioplettica, circa 12 onde attorno
alla circonferenza (Bennett 2001); 21 placche ciliate in 5 ordini 6-6-3-4-2 (fonte secondaria, non verificata);
papilla apicale senza ciglia; due macchie oculari fuse a X; ghiandola apicale, ghiandole laterali, massa nervosa,
cellule germinali nella metà posteriore.

Stime mie: profilo del corpo, posizione dei confini fra gli ordini, lunghezza delle ciglia (4,5 µm), densità delle
ciglia, dimensioni degli organi interni.
"""
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from .. import core, gn, mat

APERTURA = 0.08   # raggio dell'apertura / dimensione dell'oggetto: profondità di campo (vedi anima_stadi.fuoco)

L = 136.0
W = 37.0

# profilo: s = 0 punta posteriore, s = 1 punta della papilla apicale; raggio come frazione di W/2 (stima mia sul
# video: quasi cilindrico, testa a cupola, coda che si stringe solo nell'ultimo decimo)
_S = [0.0, 0.006, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.76, 0.84, 0.89, 0.925, 0.950, 0.966, 0.982,
      0.993, 1.0]
_R = [0.0, 0.26, 0.45, 0.62, 0.74, 0.84, 0.92, 0.97, 1.0, 1.0, 0.96, 0.87, 0.72, 0.52, 0.36, 0.24, 0.13, 0.0]
_prof = PchipInterpolator(_S, np.array(_R) * (W / 2.0))

# ordini di placche: (s inizio, s fine, numero di placche, sfasamento angolare)
TIERS = [(0.735, 0.930, 6, 0.0), (0.520, 0.735, 6, math.pi / 6), (0.380, 0.520, 3, 0.35),
         (0.200, 0.380, 4, 0.10), (0.000, 0.200, 2, math.pi / 4)]
PLATE_H = 0.9     # rilievo delle placche (µm)
PLATE_W = 1.1     # metà larghezza del solco fra le placche (µm)


def radius(s):
    return np.clip(_prof(np.clip(s, 0, 1)), 0, None)


def _arc(s_grid):
    y = (s_grid - 0.5) * L
    r = radius(s_grid)
    d = np.sqrt(np.diff(y) ** 2 + np.diff(r) ** 2)
    return np.r_[0, np.cumsum(d)]


_SG = np.linspace(0, 1, 4001)
_ARC = _arc(_SG)


def arc(s):
    return np.interp(s, _SG, _ARC)


def plate_field(s, phi):
    """Distanza (µm) dal bordo della placca, indice dell'ordine e della placca; -1 fuori dalle placche."""
    s = np.asarray(s, dtype=np.float64)
    phi = np.mod(np.asarray(phi, dtype=np.float64), 2 * np.pi)
    d = np.full(np.broadcast(s, phi).shape, -1.0)
    tier = np.full(d.shape, -1)
    plate = np.full(d.shape, -1)
    r = radius(s)
    a = arc(s)
    for ti, (s0, s1, n, off) in enumerate(TIERS):
        inside = (s >= s0) & (s < s1)
        if not np.any(inside):
            continue
        ds = np.minimum(a - arc(s0), arc(s1) - a)
        if s0 <= 0.0:
            ds = arc(s1) - a                       # la calotta posteriore non ha bordo verso la punta
        u = np.mod(phi - off, 2 * np.pi) / (2 * np.pi / n)
        k = np.floor(u)
        frac = u - k
        dphi = np.minimum(frac, 1 - frac) * (2 * np.pi / n) * r
        dd = np.minimum(ds, dphi)
        d = np.where(inside, dd, d)
        tier = np.where(inside, ti, tier)
        plate = np.where(inside, k.astype(int), plate)
    return d, tier, plate


def surface(s, phi):
    """Punti della superficie con il rilievo delle placche."""
    d, _, _ = plate_field(s, phi)
    r = radius(s)
    bump = np.where(d >= 0, PLATE_H * (1 - np.exp(-np.clip(d, 0, None) / PLATE_W)) - 0.35, 0.0)
    bump = bump * np.clip(r / 6.0, 0, 1)            # niente rilievo vicino alle punte
    rr = r + bump
    y = (s - 0.5) * L
    return np.stack([rr * np.cos(phi), np.broadcast_to(y, rr.shape), rr * np.sin(phi)], -1)


def body_mesh(nu=320, nv=256):
    s = core.cos_spacing(nu)
    phi = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    S, PH = np.meshgrid(s, phi, indexing='ij')
    P = surface(S, PH)
    V, F = core.loft_grid(P)
    return V, F


def _normal(s, phi, eps=1e-4):
    p = surface(s, phi)
    ps = surface(np.clip(s + eps, 0, 1), phi) - surface(np.clip(s - eps, 0, 1), phi)
    pp = surface(s, phi + eps) - surface(s, phi - eps)
    n = np.cross(pp, ps)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    # verso l'esterno
    out = p - np.stack([np.zeros_like(s), (s - 0.5) * L, np.zeros_like(s)], -1)
    n *= np.sign(np.sum(n * out, -1, keepdims=True) + 1e-12)
    return p, n


def cilia_points(rng, density=0.45, margin=1.0):
    """Punti di attacco delle ciglia sulle placche (campionamento uniforme per area)."""
    # area per unità di (s, phi): d(arc)/ds * r
    s_lo, s_hi = 0.0, TIERS[0][1]
    n_try = 400000
    s = rng.uniform(s_lo, s_hi, n_try)
    phi = rng.uniform(0, 2 * np.pi, n_try)
    dads = np.gradient(_ARC, _SG)
    w = np.interp(s, _SG, dads) * radius(s)
    wmax = w.max()
    keep = rng.uniform(0, wmax, n_try) < w
    s, phi = s[keep], phi[keep]
    d, tier, _ = plate_field(s, phi)
    ok = d > margin
    s, phi = s[ok], phi[ok]
    # area totale delle placche, per decidere quanti punti tenere
    sg = np.linspace(s_lo, s_hi, 2000)
    area = np.trapezoid(np.interp(sg, _SG, dads) * radius(sg) * 2 * np.pi, sg)
    n = int(area * density)
    idx = rng.choice(len(s), size=min(n, len(s)), replace=False)
    return s[idx], phi[idx]


def cilium_template(coll, length=4.5, r0=0.08, r1=0.045, curve=0.8):
    t = np.linspace(0, 1, 9)
    P = np.stack([np.zeros_like(t), curve * t ** 2, length * t], -1)
    R = r0 + (r1 - r0) * t
    V, F = core.tube(P, R, nv=6, caps=True, cap_rings=1)
    ob = core.mesh_object('forma · ciglio', V, F, coll)
    ob.location = (-400, 0, 0)
    ob.hide_render = True
    return ob


def build(coll, parent=None, seed=3, cilia=True, materials=None):
    """Costruisce il miracidio nella collezione. Restituisce l'oggetto radice (Empty)."""
    rng = np.random.default_rng(seed)
    M = materials or make_materials()
    root = core.empty('Miracidio', coll, parent=parent, size=40)

    V, F = body_mesh()
    body = core.mesh_object('miracidio · corpo', V, F, coll, parent=root, material=M['corpo'])
    # attributi utili per i materiali: s lungo il corpo
    sv = np.clip(V[:, 1] / L + 0.5, 0, 1)
    core.set_attr(body.data, 's', sv)
    core.membrane_layer(body, 1.6, M['epidermide'], 'miracidio · epidermide')

    # macchie oculari: due coppe di pigmento fuse a X, dorsali, nel terzo anteriore
    ye = 0.755 * L - L / 2
    ze = radius(0.755) - 6.0
    parts = []
    for sgn in (-1, 1):
        R = np.array(_rz(sgn * math.radians(35)))
        parts.append(core.uv_ellipsoid((sgn * 2.0, ye, ze), (2.3, 6.8, 2.9), R=R, nu=12, nv=16))
    V, F = core.join_arrays(parts)
    core.mesh_object('miracidio · macchie oculari', V, F, coll, parent=root, material=M['pigmento'])

    # ghiandola apicale (lungo l'asse, sbocca nella papilla) e ghiandole laterali
    V, F = core.uv_ellipsoid((0, 0.79 * L - L / 2, 1.0), (6.5, 22.0, 7.0), nu=20, nv=24)
    core.mesh_object('miracidio · ghiandola apicale', V, F, coll, parent=root, material=M['ghiandola'])
    parts = []
    for sgn in (-1, 1):
        R = np.array(_rz(-sgn * math.radians(14)))
        parts.append(core.uv_ellipsoid((sgn * 8.5, 0.70 * L - L / 2, -1.5), (3.8, 17.0, 4.6), R=R, nu=16, nv=20))
        # dotto verso la papilla
        P = np.array([[sgn * 8.8, 0.80 * L - L / 2, -1.0], [sgn * 5.5, 0.88 * L - L / 2, 0.0],
                      [sgn * 2.5, 0.935 * L - L / 2, 0.5]])
        parts.append(core.tube(core.smooth_path(P, 12), 1.3, nv=8))
    V, F = core.join_arrays(parts)
    core.mesh_object('miracidio · ghiandole laterali', V, F, coll, parent=root, material=M['ghiandola'])

    # massa nervosa: banda trasversale dietro le ghiandole
    V, F = core.uv_ellipsoid((0, 0.60 * L - L / 2, 0.0), (11.5, 6.0, 8.0), nu=16, nv=24)
    core.mesh_object('miracidio · massa nervosa', V, F, coll, parent=root, material=M['nervi'])

    # cellule germinali nella metà posteriore
    parts = []
    pts = []
    for _ in range(4000):
        if len(pts) >= 22:
            break
        s = rng.uniform(0.12, 0.50)
        rr = radius(s) - 6.5
        if rr < 3:
            continue
        a = rng.uniform(0, 2 * np.pi)
        q = rng.uniform(0, 1) ** 0.5 * rr
        p = np.array([q * math.cos(a), (s - 0.5) * L, q * math.sin(a)])
        rad = rng.uniform(2.6, 3.8)
        if all(np.linalg.norm(p - o[0]) > rad + o[1] + 0.8 for o in pts):
            pts.append((p, rad))
    for p, rad in pts:
        parts.append(core.uv_ellipsoid(p, (rad, rad * rng.uniform(0.9, 1.15), rad), nu=12, nv=16))
    V, F = core.join_arrays(parts)
    core.mesh_object('miracidio · cellule germinali', V, F, coll, parent=root, material=M['germinali'])

    if cilia:
        tmpl = cilium_template(coll)
        tmpl.data.materials.append(M['ciglia'])
        s, phi = cilia_points(rng)
        p, n = _normal(s, phi)
        # le ciglia si piegano all'indietro (verso -Y) di ~30°
        back = np.array([0.0, -1.0, 0.0])
        tang = back - np.sum(n * back, -1, keepdims=True) * n
        tang /= np.linalg.norm(tang, axis=-1, keepdims=True) + 1e-9
        zdir = np.cos(0.5) * n + np.sin(0.5) * tang
        rot = core.euler_from_frame(zdir, tang)
        scl = rng.uniform(0.85, 1.1, len(s))
        # onde metacronali: ~12 attorno alla circonferenza, oblique (dexioplettiche)
        ph = -12.0 * phi + 2 * np.pi * p[:, 1] / 26.0 + rng.normal(0, 0.25, len(s))
        pc = core.point_cloud('miracidio · ciglia', coll, p, parent=root, rot=rot, scl=scl, ph=ph)
        gn.add_instancer(pc, tmpl, scale=1.0, amp=0.45, freq=0.0)
    return root


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]]


def make_materials():
    return {
        'corpo': mat.tissue('miracidio · tessuto', density=0.003, color=(0.9, 0.88, 0.82),
                            absorption=(0.88, 0.84, 0.76), granules=(1.3, 1.4), ior=1.37, roughness=0.25),
        'epidermide': mat.membrane('miracidio · epidermide', density=0.05, color=(0.95, 0.94, 0.9),
                                   absorption=(0.92, 0.9, 0.86)),
        'ghiandola': mat.organ('miracidio · ghiandole', density=0.016, color=(0.9, 0.88, 0.8),
                               absorption=(0.75, 0.7, 0.6), granules=(0.9, 2.0)),
        'nervi': mat.organ('miracidio · nervi', density=0.006, color=(0.85, 0.85, 0.85),
                           absorption=(0.9, 0.9, 0.9)),
        'germinali': mat.organ('miracidio · cellule germinali', density=0.012, color=(0.92, 0.9, 0.85),
                               absorption=(0.8, 0.76, 0.7), granules=(1.1, 1.2)),
        'pigmento': mat.pigment('miracidio · pigmento'),
        'ciglia': mat.translucent('miracidio · ciglia', color=(0.85, 0.85, 0.82), scatter=0.02, roughness=0.3,
                                  gloss=0.18),
    }
