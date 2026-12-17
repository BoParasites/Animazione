"""Scolici di Taenia solium, T. saginata e T. asiatica: superficie implicita (SDF)
poligonizzata con marching cubes, più gli uncini del rostello (solo solium) come tubi
a sezione ellittica. Copiato da taenia_solium/blender/scolice.py; cambia solo l'apice.

Sistema locale (mm): z = asse anteriore, x = larghezza dello strobilo, y = spessore.
Il collo prosegue verso z negativo e qui finisce chiuso in Z_FINE (fuori campo).

Riferimenti (vedi confronto_scolici/FONTI.md):
  - solium: 4 ventose, rostello con 22–32 uncini in due corone (in genere 13 + 13);
    uncini grandi ~140–180 µm, piccoli ~110–130 µm (le fonti non concordano)
  - saginata: 4 ventose, niente rostello, niente uncini
  - asiatica (adulto): 4 ventose, rostello presente e inerme (Eom & Rim 1993). Le
    "formazioni a verruca" della descrizione originale stanno sulla vescicola del
    cisticerco, non sullo scolice adulto, e qui non ci sono. Forma e dimensioni del
    rostello non le ho trovate: è un rilievo basso e discreto (stima)
Il diametro delle ventose non l'ho trovato: è proporzionato a occhio (indicativo).
Le dimensioni dello scolice sono le stesse per le tre specie (vedi FONTI.md).
"""
import math
import numpy as np

# collo: stessi semiassi del nastro della solium (modello.py)
NECK_HW, NECK_HT = 0.23, 0.17
NECK_LEN = 6.0
S_NECK0 = 1.0
Z_FINE = -2.9           # il collo finisce qui, chiuso (resta fuori campo)


def _sstep(a, b, x):
    t = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def neck_scale(s):
    """fattore di scala della sezione del collo (1 = NECK_HW × NECK_HT), come in modello.py."""
    return 0.955 + 0.045 * _sstep(0.75, 1.4, s) + 0.04 * _sstep(NECK_LEN - 1.2, NECK_LEN, s)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


# ------------------------------------------------------------------ rumore 3D liscio
class Rumore3D:
    def __init__(self, seed=3, n=64):
        r = np.random.default_rng(seed)
        self.g = r.uniform(-1, 1, (n, n, n)).astype(np.float32)
        self.n = n

    def __call__(self, x, y, z):
        n = self.n
        xi, yi, zi = np.floor(x).astype(int), np.floor(y).astype(int), np.floor(z).astype(int)
        fx, fy, fz = x - xi, y - yi, z - zi
        fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy); fz = fz * fz * (3 - 2 * fz)
        g = self.g
        def G(a, b, c):
            return g[(xi + a) % n, (yi + b) % n, (zi + c) % n]
        x00 = G(0, 0, 0) * (1 - fx) + G(1, 0, 0) * fx
        x10 = G(0, 1, 0) * (1 - fx) + G(1, 1, 0) * fx
        x01 = G(0, 0, 1) * (1 - fx) + G(1, 0, 1) * fx
        x11 = G(0, 1, 1) * (1 - fx) + G(1, 1, 1) * fx
        y0 = x00 * (1 - fy) + x10 * fy
        y1 = x01 * (1 - fy) + x11 * fy
        return y0 * (1 - fz) + y1 * fz


NOISE = Rumore3D()

# ------------------------------------------------------------------ parametri di forma
Z_JOIN = Z_FINE - 0.08              # fondo del volume di calcolo (sotto la fine del collo)
BODY_C = np.array([0.0, 0.0, 0.42])
BODY_R = np.array([0.385, 0.365, 0.38])
BODY_P = 2.5                         # un po' squadrato (scolice "quadrangolare")
SUCK_Z = 0.43
SUCK_BETA = math.radians(22)         # le aperture guardano un po' in avanti
ROST_ZC, ROST_RR, ROST_RZ = 0.875, 0.135, 0.10   # rostello: cupola a "fungo" ben sporgente
# ventose (lungo l'asse a, da c sulla superficie del corpo): apertura, labbro, cavità
# cavità: ellissoide più largo dell'apertura (la ventosa contratta si chiude a bocca);
# l'apertura è dove l'ellissoide taglia la sommità della coppa (w ≈ 0.125)
CAV_R, CAV_W, CAV_D = 0.12, 0.03, 0.11
LIP_W, LIP_R = 0.12, 0.085                        # labbro: anello attorno all'apertura
# aperture a fessura o ovali (ventose più o meno contratte, come nelle foto al microscopio);
# rapporto fra asse corto e asse lungo, che è orientato lungo lo scolice
SUCK_ASP = (0.55, 0.28, 0.42, 0.33)

# ------------------------------------------------------------------ le tre specie
# Cambia solo l'apice. Le aperture delle ventose e il rumore delle grinze cambiano da un
# individuo all'altro (stati di contrazione diversi), così i tre non sembrano copie:
# è una scelta estetica, non un carattere di specie.
SPECIE = {
    'solium':   dict(rostello='armato', asp=(0.55, 0.28, 0.42, 0.33), seme=3),
    'saginata': dict(rostello=None,     asp=(0.36, 0.50, 0.30, 0.44), seme=11),
    # rostello inerme: forma e dimensioni non trovate nelle fonti; rilievo basso (stima)
    'asiatica': dict(rostello='inerme', asp=(0.46, 0.34, 0.52, 0.30), seme=23,
                     rost=(0.80, 0.115, 0.075)),
}
ROSTELLO = 'armato'


def imposta(specie):
    """Sceglie la specie: aggiorna i parametri globali usati da sdf() e pesi_ventose()."""
    global ROSTELLO, SUCK_ASP, NOISE, ROST_ZC, ROST_RR, ROST_RZ
    p = SPECIE[specie]
    ROSTELLO = p['rostello']
    SUCK_ASP = p['asp']
    NOISE = Rumore3D(seed=p['seme'])
    ROST_ZC, ROST_RR, ROST_RZ = p.get('rost', (0.875, 0.135, 0.10))


def _body(x, y, z):
    px = np.abs(x / BODY_R[0]); py = np.abs(y / BODY_R[1]); pz = np.abs((z - BODY_C[2]) / BODY_R[2])
    q = (px ** BODY_P + py ** BODY_P + pz ** BODY_P) ** (1 / BODY_P)
    return (q - 1) * 0.39


def suckers():
    out = []
    for k in range(4):
        phi = math.pi / 4 + k * math.pi / 2
        a = np.array([math.cos(SUCK_BETA) * math.cos(phi), math.cos(SUCK_BETA) * math.sin(phi), math.sin(SUCK_BETA)])
        o = np.array([0, 0, SUCK_Z])
        # distanza della superficie del corpo lungo a (bisezione)
        lo, hi = 0.0, 1.0
        for _ in range(40):
            m = (lo + hi) / 2
            p = o + a * m
            if _body(p[0], p[1], p[2]) < 0:
                lo = m
            else:
                hi = m
        out.append((o + a * lo, a))
    return out


SUCKERS = suckers()


def _assi_ventosa(a):
    """Assi del piano dell'apertura: e1 trasversale, e2 lungo lo scolice."""
    e1 = np.cross(a, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1); e2 /= np.linalg.norm(e2)
    return e1, e2


def sdf(x, y, z):
    """Distanza (approssimata) dalla superficie dello scolice + primo tratto del collo."""
    d = _body(x, y, z)
    # collo: sezione identica a quella del nastro (stesso neck_scale), che si allarga nello scolice
    sn = np.clip(-z, 0.0, 2.0)
    k = neck_scale(sn)
    ax, ay = NECK_HW * k, NECK_HT * k
    dn = (np.sqrt((x / ax) ** 2 + (y / ay) ** 2) - 1) * np.minimum(ax, ay)
    neck = np.maximum(dn, z - 0.3)
    neck = smax(neck, Z_FINE - z, 0.08)                 # fine del collo, arrotondata
    d = smin(d, neck, 0.20)
    # ventose: coppa muscolare in rilievo, cavità profonda, labbro arrotondato
    for (c, a), asp in zip(SUCKERS, SUCK_ASP):
        rx, ry, rz = x - c[0], y - c[1], z - c[2]
        w = rx * a[0] + ry * a[1] + rz * a[2]
        rho = np.sqrt(np.maximum(rx * rx + ry * ry + rz * rz - w * w, 0))
        e1, e2 = _assi_ventosa(a)
        pu = rx * e1[0] + ry * e1[1] + rz * e1[2]
        pv = rx * e2[0] + ry * e2[1] + rz * e2[2]
        # la fessura c'è solo alla bocca: dentro la cavità torna rotonda
        aw = 1 + (asp - 1) * smoothstep_np(CAV_W - 0.02, 0.12, w)
        rhoe = np.sqrt((pu / aw) ** 2 + pv * pv)           # "raggio" ellittico dell'apertura
        # coppa muscolare: rilievo a cupola raccordato al corpo (niente pareti a tubo)
        # coppa a pareti spesse: fianchi ripidi e sommità quasi piana (superellissoide)
        cup = (((rho / 0.23) ** 3 + (np.abs(w + 0.02) / 0.15) ** 3) ** (1 / 3) - 1) * 0.15
        d = smin(d, cup, 0.10)
        # labbro: anello muscolare spesso attorno all'apertura
        rl = CAV_R * np.sqrt(aw)                           # scala locale del bordo
        lip = np.sqrt(((rhoe / LIP_R - 1) * LIP_R * np.sqrt(aw)) ** 2 + (w - LIP_W) ** 2) - 0.03
        d = smin(d, lip, 0.03)
        # anelli muscolari concentrici appena accennati sulla coppa
        d = d + 0.0025 * np.sin(2 * np.pi * rho / 0.028) * smoothstep_np(0.17, 0.2, rho) * (1 - smoothstep_np(0.22, 0.26, rho))
        # cavità: scodella con apertura a fessura/ovale; bordo netto
        cav = (np.sqrt((rhoe / CAV_R) ** 2 + ((w - CAV_W) / CAV_D) ** 2) - 1) * rl
        d = smax(d, -cav, 0.015)
    # rostello: cupola appiattita in cima; i manici degli uncini restano sotto il tegumento,
    # le lame escono dal bordo e piegano all'indietro
    r = np.sqrt(x * x + y * y)
    if ROSTELLO == 'armato':
        rq = ((r / ROST_RR) ** 2.6 + (np.abs(z - ROST_ZC) / ROST_RZ) ** 2.6) ** (1 / 2.6)
        rost = (rq - 1) * ROST_RZ
        d = smin(d, rost, 0.07)
        # sotto il tegumento sottile del rostello si indovinano i manici degli uncini:
        # costole radiali (13 lunghe per i grandi, 13 corte sfalsate per i piccoli)
        phi = np.arctan2(y, x) * (13 / (2 * np.pi))
        tg = np.abs(phi - np.round(phi)) * (2 * np.pi / 13) * r
        tp = np.abs(phi - 0.5 - np.round(phi - 0.5)) * (2 * np.pi / 13) * r
        on_r = smoothstep_np(0.86, 0.91, z)
        cost = (np.exp(-(tg / 0.012) ** 2) * smoothstep_np(0.02, 0.05, r) * (1 - smoothstep_np(0.11, 0.13, r))
                + 0.8 * np.exp(-(tp / 0.011) ** 2) * smoothstep_np(0.07, 0.095, r) * (1 - smoothstep_np(0.125, 0.14, r)))
        d = d - on_r * 0.006 * cost + on_r * 0.0015 * NOISE(x * 31 + 5.5, y * 31 + 2.2, z * 31 + 9.9)
    elif ROSTELLO == 'inerme':
        # rostello senza uncini (asiatica): cupola bassa e liscia, raccordata morbidamente;
        # niente costole (non ci sono manici di uncini sotto il tegumento)
        rq = ((r / ROST_RR) ** 2.2 + (np.abs(z - ROST_ZC) / ROST_RZ) ** 2.2) ** (1 / 2.2)
        rost = (rq - 1) * ROST_RZ
        d = smin(d, rost, 0.06)
        on_r = smoothstep_np(ROST_ZC - 0.02, ROST_ZC + 0.03, z)
        d = d + on_r * 0.0015 * NOISE(x * 31 + 5.5, y * 31 + 2.2, z * 31 + 9.9)
    # (saginata: niente rostello, l'apice è quello del corpo)
    # superficie rugosa: rete di grinze sottili (solchi lungo le linee di zero di un rumore)
    # e pieghe trasversali sul collo; spente verso la fine del collo e sul rostello
    # senza la cupola armata le grinze arrivano fino all'apice (niente calotta liscia da cera)
    z_ap = (0.70, 0.80) if ROSTELLO == 'armato' else (0.80, 0.92)
    fade = smoothstep_np(Z_FINE + 0.15, Z_FINE + 0.45, z) * (1 - smoothstep_np(z_ap[0], z_ap[1], z))
    d = d + fade * (0.003 * NOISE(x * 7 + 3.1, y * 7 + 1.7, z * 7 + 5.3) + 0.0015 * NOISE(x * 19, y * 19, z * 19))
    n1 = NOISE(x * 13 + 11.3, y * 13 + 4.1, z * 13 + 7.7)
    n2 = NOISE(x * 29 + 2.9, y * 29 + 8.3, z * 29 + 1.1)
    d = d + fade * (0.006 * (1 - np.abs(n1)) ** 6 + 0.003 * (1 - np.abs(n2)) ** 6)
    # pieghe trasversali (anelli irregolari): forti sul collo, accennate sotto le ventose
    collo = np.clip((0.15 - z) / 0.35, 0, 1) + 0.35 * np.clip((0.30 - z) / 0.25, 0, 1) * (1 - np.clip((0.15 - z) / 0.35, 0, 1))
    pieghe = 1 - np.abs(np.sin(np.pi * z / 0.06 + 5 * NOISE(x * 4, y * 4, z * 3)))
    d = d + fade * collo * 0.013 * pieghe ** 6
    return d


def smoothstep_np(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def poligonizza(h=0.005, chunk=40):
    """Marching cubes sullo SDF; il volume comincia esattamente in Z_JOIN."""
    from skimage.measure import marching_cubes
    xs = np.arange(-0.64, 0.64 + h, h, dtype=np.float32)
    ys = np.arange(-0.64, 0.64 + h, h, dtype=np.float32)
    nz = int(math.ceil((1.06 - Z_JOIN) / h)) + 1
    zs = (Z_JOIN + np.arange(nz) * h).astype(np.float32)
    vol = np.empty((len(xs), len(ys), len(zs)), np.float32)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    for k0 in range(0, len(zs), chunk):
        zz = zs[k0:k0 + chunk]
        Z = np.broadcast_to(zz[None, None, :], (len(xs), len(ys), len(zz)))
        vol[:, :, k0:k0 + chunk] = sdf(X[..., None], Y[..., None], Z)
    V, F, Nn, _ = marching_cubes(vol, level=0.0, spacing=(h, h, h))
    V = V.astype(np.float64) + np.array([xs[0], ys[0], zs[0]], np.float64)
    V[:, 2] = np.where(np.abs(V[:, 2] - Z_JOIN) < 1e-5, Z_JOIN, V[:, 2])
    return V, F.astype(np.int64)


def normali_sdf(V, e=0.002):
    gx = sdf(V[:, 0] + e, V[:, 1], V[:, 2]) - sdf(V[:, 0] - e, V[:, 1], V[:, 2])
    gy = sdf(V[:, 0], V[:, 1] + e, V[:, 2]) - sdf(V[:, 0], V[:, 1] - e, V[:, 2])
    gz = sdf(V[:, 0], V[:, 1], V[:, 2] + e) - sdf(V[:, 0], V[:, 1], V[:, 2] - e)
    g = np.stack([gx, gy, gz], -1)
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def proietta(V, it=2):
    """Newton: riporta i vertici sulla superficie (tranne il bordo della cucitura)."""
    free = V[:, 2] > Z_JOIN + 1e-6
    for _ in range(it):
        n = normali_sdf(V[free])
        V[free] = V[free] - sdf(V[free, 0], V[free, 1], V[free, 2])[:, None] * n
    return V


def bordo(F):
    """Anello di bordo (aperto) della mesh, ordinato."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(E, 1)
    u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bd = E[cnt[inv.ravel()] == 1]                  # spigoli orientati di bordo
    nxt = {int(a): int(b) for a, b in bd}
    start = int(bd[0, 0]); loop = [start]
    while True:
        n = nxt[loop[-1]]
        if n == start:
            break
        loop.append(n)
    assert len(loop) == len(bd), (len(loop), len(bd))
    return np.array(loop)


# ------------------------------------------------------------------ uncini
def _curva_uncino(L, handle, blade_up):
    """Linea mediana nel piano (r, z): manico verso l'interno, lama a falce verso l'esterno."""
    # manico: da (-handle·L) a 0, leggermente arcuato
    th = np.linspace(0, 1, 22)
    hx = -handle * L * (1 - th)
    hz = -0.04 * L * np.sin(np.pi * th)
    # lama ad artiglio: prosegue verso l'esterno e piega in giù (all'indietro, verso il collo)
    ctrl = np.array([[0.0, 0.0], [0.12, 0.04], [0.24, 0.05], [0.35, 0.02], [0.43, -0.04],
                     [0.47, -0.12], [0.48, -0.19]]) * L
    ctrl[:, 1] *= blade_up
    pts = [ctrl[0]]
    for i in range(len(ctrl) - 1):
        p0 = ctrl[max(i - 1, 0)]; p1 = ctrl[i]; p2 = ctrl[i + 1]; p3 = ctrl[min(i + 2, len(ctrl) - 1)]
        for t in np.linspace(0, 1, 9)[1:]:
            t2, t3 = t * t, t * t * t
            pts.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    blade = np.array(pts)
    P = np.concatenate([np.column_stack([hx, hz])[:-1], blade])
    nh = len(hx) - 1
    return P, nh


def uncino(L, wid, handle=0.55, blade_up=1.0, flat=0.62, nseg=12):
    """Mesh di un uncino nel piano locale (r = x, z = z, spessore lungo y)."""
    C, nh = _curva_uncino(L, handle, blade_up)
    n = len(C)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    sh = seg[nh]; stot = seg[-1]
    # raggio: manico medio con estremità arrotondata, lama che si assottiglia fino alla punta
    r = np.empty(n)
    uh = seg[:nh + 1] / sh
    r[:nh + 1] = wid * (0.30 + 0.14 * uh) * np.sqrt(np.clip(uh / 0.06, 0, 1) * 0.85 + 0.15)
    ub = (seg[nh:] - sh) / (stot - sh)
    r[nh:] = wid * 0.56 * (1 - ub) ** 0.85 + wid * 0.010
    T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    Nn = np.column_stack([-T[:, 1], T[:, 0]])
    ang = np.arange(nseg) / nseg * 2 * np.pi
    ca, sa = np.cos(ang), np.sin(ang)
    V = np.zeros((n, nseg, 3))
    V[..., 0] = C[:, None, 0] + Nn[:, None, 0] * r[:, None] * ca
    V[..., 2] = C[:, None, 1] + Nn[:, None, 1] * r[:, None] * ca
    V[..., 1] = r[:, None] * flat * sa
    V = V.reshape(-1, 3)
    F = []
    for i in range(n - 1):
        for j in range(nseg):
            a = i * nseg + j; b = i * nseg + (j + 1) % nseg
            c = (i + 1) * nseg + (j + 1) % nseg; d = (i + 1) * nseg + j
            F.append([a, d, c, b])
    # tappi
    i0 = len(V); V = np.vstack([V, [[C[0, 0] - r[0] * 0.6, 0, C[0, 1]]]])
    for j in range(nseg):
        F.append([i0, j, (j + 1) % nseg, (j + 1) % nseg])
    i1 = len(V); V = np.vstack([V, [[C[-1, 0], 0, C[-1, 1]]]])
    base = (n - 1) * nseg
    for j in range(nseg):
        F.append([i1, base + (j + 1) % nseg, base + j, base + j])
    # guardia: piccola protuberanza ventrale alla base della lama
    gc = np.array([0.03 * L, 0, -0.055 * L])
    ga = np.array([0.065 * L, 0.5 * wid * flat, 0.06 * L])
    u = np.linspace(0, np.pi, 9); v = np.linspace(0, 2 * np.pi, nseg + 1)[:-1]
    G = np.stack([np.sin(u)[:, None] * np.cos(v)[None], np.sin(u)[:, None] * np.sin(v)[None],
                  np.cos(u)[:, None] * np.ones_like(v)[None]], -1).reshape(-1, 3) * ga + gc
    g0 = len(V); V = np.vstack([V, G])
    for i in range(len(u) - 1):
        for j in range(nseg):
            a = g0 + i * nseg + j; b = g0 + i * nseg + (j + 1) % nseg
            c = g0 + (i + 1) * nseg + (j + 1) % nseg; d = g0 + (i + 1) * nseg + j
            F.append([a, b, c, d])
    return np.array(V, float), np.array(F, int)


def corona(n=13):
    """Due corone alternate: 13 grandi (fila anteriore) e 13 piccoli (fila posteriore)."""
    # lunghezze dentro gli intervalli di letteratura (grandi 140–180 µm, piccoli 110–140 µm)
    big = uncino(0.170, 0.036, handle=0.58, blade_up=1.0, flat=0.75)
    small = uncino(0.130, 0.029, handle=0.45, blade_up=1.0, flat=0.75)
    Vs, Fs = [], []
    off = 0
    def place(geo, phi, r0, z0, tilt):
        nonlocal off
        V, F = geo
        # inclina la lama verso l'esterno (rotazione nel piano r-z), poi ruota attorno a z
        ct, st = math.cos(tilt), math.sin(tilt)
        x = V[:, 0] * ct - V[:, 2] * st
        z = V[:, 0] * st + V[:, 2] * ct
        y = V[:, 1]
        cp, sp = math.cos(phi), math.sin(phi)
        W = np.column_stack([(x + r0) * cp - y * sp, (x + r0) * sp + y * cp, z + z0])
        Vs.append(W); Fs.append(F + off); off += len(W)
    for k in range(n):
        phi = 2 * np.pi * k / n
        # grandi: lama che esce dal bordo superiore della cupola; piccoli: più in basso, dal fianco
        place(big, phi, 0.125, 0.925, math.radians(-8))
        place(small, phi + np.pi / n, 0.135, 0.895, math.radians(-28))
    return np.vstack(Vs), np.vstack(Fs)


def pesi_ventose(V):
    """Per ogni vertice dello scolice: quanto è parete di ventosa (0..1) e quanto è
    dentro la cavità (0..1, più verso il fondo)."""
    ven = np.zeros(len(V)); cav = np.zeros(len(V))
    for (c, a), asp in zip(SUCKERS, SUCK_ASP):
        r = V - c
        w = r @ a
        rho = np.sqrt(np.maximum((r * r).sum(1) - w * w, 0))
        e1, e2 = _assi_ventosa(a)
        aw = 1 + (asp - 1) * smoothstep_np(CAV_W - 0.02, 0.12, w)
        rhoe = np.sqrt(((r @ e1) / aw) ** 2 + (r @ e2) ** 2)
        ven = np.maximum(ven, 1 - smoothstep_np(0.20, 0.27, rho))
        q = np.sqrt((rhoe / CAV_R) ** 2 + ((w - CAV_W) / CAV_D) ** 2)
        dentro = (1 - smoothstep_np(1.0, 1.05, q)) * (1 - smoothstep_np(0.12, 0.135, w))   # pareti della cavità
        cav = np.maximum(cav, dentro * (0.35 + 0.65 * smoothstep_np(0.11, CAV_W - CAV_D * 0.5, w)))
    return ven, cav
