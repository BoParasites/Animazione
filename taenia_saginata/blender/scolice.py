"""Scolice di Taenia saginata: superficie implicita (SDF) poligonizzata con marching cubes.

Sistema locale (mm): z = asse anteriore, x = larghezza dello strobilo, y = spessore.
L'origine coincide con s = 0 del nastro (il collo prosegue verso z negativo).

Riferimenti: scolice 1–2 mm, quadrangolare, 4 ventose grandi, niente rostello e niente
uncini (scolice "inerme", CDC DPDx). Una sola fonte (dispensa universitaria) descrive una
leggera depressione apicale: qui è accennata appena (da confermare sulle foto).

La forma è quella dello scolice di T. solium del modello precedente (già messa a punto contro
l'aspetto "di cera"), calcolata in unità di quel modello e ingrandita di SC_T alla fine.
Cambia: niente rostello, uncini né basi degli uncini; apice largo, appena convesso, con una
lieve depressione; ventose ingrandite di K_V in proporzione (stima a occhio: "4 large suckers").
Il diametro delle ventose non l'ho trovato: è proporzionato a occhio (indicativo).
"""
import math
import numpy as np

from modello import NECK_HW, NECK_HT, SC_T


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
from modello import neck_scale, S_NECK0

# tutte le lunghezze qui sotto sono in "unità solium": la mesh finale è moltiplicata per SC_T
NECK_HW_U, NECK_HT_U = NECK_HW / SC_T, NECK_HT / SC_T
Z_JOIN = -(S_NECK0 - 0.03) / SC_T   # bordo inferiore della mesh: qui si cuce al nastro
BODY_C = np.array([0.0, 0.0, 0.42])
BODY_R = np.array([0.385, 0.365, 0.38])
BODY_P = 2.5                         # un po' squadrato (scolice "quadrangolare")
SUCK_Z = 0.50
SUCK_BETA = math.radians(34)         # aperture rivolte in avanti e di lato (stima: ventose agli angoli anteriori)
K_V = 1.12                           # ventose più grandi in proporzione (stima)
# apice: niente rostello; cupola bassa e larga con una lieve depressione al centro
APEX_RR, APEX_ZC, APEX_RZ = 0.17, 0.775, 0.06
DEP_R, DEP_D = 0.07, 0.012
# ventose (lungo l'asse a, da c sulla superficie del corpo): apertura, labbro, cavità
# cavità: ellissoide più largo dell'apertura (la ventosa contratta si chiude a bocca);
# l'apertura è dove l'ellissoide taglia la sommità della coppa (w ≈ 0.125)
CAV_R, CAV_W, CAV_D = 0.12 * K_V, 0.03 * K_V, 0.11 * K_V
LIP_W, LIP_R = 0.12 * K_V, 0.085 * K_V            # labbro: anello attorno all'apertura
# aperture a fessura o ovali (ventose più o meno contratte, come nelle foto al microscopio);
# rapporto fra asse corto e asse lungo, che è orientato lungo lo scolice
SUCK_ASP = (0.55, 0.28, 0.42, 0.33)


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
    k = neck_scale(sn * SC_T)
    ax, ay = NECK_HW_U * k, NECK_HT_U * k
    dn = (np.sqrt((x / ax) ** 2 + (y / ay) ** 2) - 1) * np.minimum(ax, ay)
    neck = np.maximum(dn, z - 0.3)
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
        aw = 1 + (asp - 1) * smoothstep_np(CAV_W - 0.02, 0.12 * K_V, w)
        rhoe = np.sqrt((pu / aw) ** 2 + pv * pv)           # "raggio" ellittico dell'apertura
        # coppa muscolare: rilievo a cupola raccordato al corpo (niente pareti a tubo)
        # coppa a pareti spesse: fianchi ripidi e sommità quasi piana (superellissoide)
        cup = (((rho / (0.23 * K_V)) ** 3 + (np.abs(w + 0.02) / (0.15 * K_V)) ** 3) ** (1 / 3) - 1) * 0.15 * K_V
        d = smin(d, cup, 0.10)
        # labbro: anello muscolare spesso attorno all'apertura
        rl = CAV_R * np.sqrt(aw)                           # scala locale del bordo
        lip = np.sqrt(((rhoe / LIP_R - 1) * LIP_R * np.sqrt(aw)) ** 2 + (w - LIP_W) ** 2) - 0.03 * K_V
        d = smin(d, lip, 0.03)
        # anelli muscolari concentrici appena accennati sulla coppa
        d = d + 0.0025 * np.sin(2 * np.pi * rho / (0.028 * K_V)) * smoothstep_np(0.17 * K_V, 0.2 * K_V, rho) \
            * (1 - smoothstep_np(0.22 * K_V, 0.26 * K_V, rho))
        # cavità: scodella con apertura a fessura/ovale; bordo netto
        cav = (np.sqrt((rhoe / CAV_R) ** 2 + ((w - CAV_W) / CAV_D) ** 2) - 1) * rl
        d = smax(d, -cav, 0.015)
    # apice inerme (niente rostello): cupola bassa e larga raccordata morbidamente al corpo,
    # con una lieve depressione centrale (una sola fonte; accennata appena)
    r = np.sqrt(x * x + y * y)
    apice = (np.sqrt((r / APEX_RR) ** 2 + ((z - APEX_ZC) / APEX_RZ) ** 2) - 1) * APEX_RZ
    d = smin(d, apice, 0.08)
    d = d + DEP_D * np.exp(-(r / DEP_R) ** 2) * smoothstep_np(0.70, 0.78, z)
    # superficie rugosa: rete di grinze sottili (solchi lungo le linee di zero di un rumore)
    # e pieghe trasversali sul collo; spente vicino alla cucitura, attenuate sull'apice
    fade = smoothstep_np(-0.75, -0.5, z) * (1 - 0.5 * smoothstep_np(0.70, 0.82, z))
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
    nz = int(math.ceil((1.10 - Z_JOIN) / h)) + 1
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


def pesi_ventose(V):
    """Per ogni vertice dello scolice (in mm, già ingrandito): quanto è parete di ventosa
    (0..1) e quanto è dentro la cavità (0..1, più verso il fondo)."""
    V = V / SC_T
    ven = np.zeros(len(V)); cav = np.zeros(len(V))
    for (c, a), asp in zip(SUCKERS, SUCK_ASP):
        r = V - c
        w = r @ a
        rho = np.sqrt(np.maximum((r * r).sum(1) - w * w, 0))
        e1, e2 = _assi_ventosa(a)
        aw = 1 + (asp - 1) * smoothstep_np(CAV_W - 0.02, 0.12 * K_V, w)
        rhoe = np.sqrt(((r @ e1) / aw) ** 2 + (r @ e2) ** 2)
        ven = np.maximum(ven, 1 - smoothstep_np(0.20 * K_V, 0.27 * K_V, rho))
        q = np.sqrt((rhoe / CAV_R) ** 2 + ((w - CAV_W) / CAV_D) ** 2)
        dentro = (1 - smoothstep_np(1.0, 1.05, q)) * (1 - smoothstep_np(0.12 * K_V, 0.135 * K_V, w))   # pareti della cavità
        cav = np.maximum(cav, dentro * (0.35 + 0.65 * smoothstep_np(0.11, CAV_W - CAV_D * 0.5, w)))
    return ven, cav
