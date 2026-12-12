"""Adulto per le riprese ravvicinate: la stessa foglia dell'adulto (adulto.py: sagoma, spessori e colori dal video
di riferimento, margine dal SEM) con il dettaglio che serve quando la camera arriva a pochi decimi di millimetro.

Cosa cambia rispetto ad adulto.py, e da dove viene:
- Ventose scolpite come coppe muscolari (SEM dell'adulto intero e del cono, Parasitol Res 2009, 105:757, figg. 1,
  7, 11): la ventrale è una cupola rilevata con un bordo spesso e un lume profondo, all'altezza delle "spalle";
  l'orale è un'apertura ovale con il labbro rilevato sulla faccia ventrale della punta del cono. Il poro genitale
  è un buchino quasi a filo del tegumento, al bordo anteriore della cupola della ventrale (SEM del cono e della
  ventrale mandato dall'utente, pannello C). Profondità, altezze e diametro del poro sono stime mie.
- La maglia del corpo è infittita attorno alla ventosa ventrale e al poro genitale (deformazione della griglia dei
  parametri, nessun taglio): pareti ripide senza sfaccettature anche da vicino.
- Spine del tegumento come linguette coperte dal tegumento (SEM mandato dall'utente, pannello D, ×300): la parte
  anteriore è sotto la pelle e ci si raccorda senza bordo, quella posteriore si solleva in una punta arrotondata,
  appena appuntita, che fa ombra sotto di sé. Stesso colore del tegumento. In file trasversali a quinconce (fig.
  11 del SEM del 2009; nel video a 0:42–0:51 si vedono come punti chiari in file regolari). Attorno alla ventrale
  e sul corpo sono lunghe circa 35 µm fuori dalla pelle e distanti circa 65 µm (pannelli C e D); sul cono, verso
  la ventosa orale, diventano piccole e fitte (pannello B: circa 20 µm di passo). Più rade e piccole dietro (fig.
  6 del SEM del 2009). Dimensioni e passi sono stime mie, lette sulle barre di scala dei pannelli.
- Nessuna spina sulla cupola della ventosa ventrale e subito davanti, dove il SEM del 2009 mostra un tegumento
  liscio con papille sensoriali sparse (fig. 11): qui sono piccole cupole.
- Tegumento: pieghe trasversali fini fra le spine (figg. 6 e 14 del SEM) e una grana leggera, come rilievo del
  materiale; si attenuano quando un pixel copre più di un quarto del loro passo, così da lontano non sfarfallano.
- Superficie bagnata: velo lucido sopra il tessuto opaco (foto dal vivo dell'adulto fuori dall'acqua).
"""
import math

import bpy
import numpy as np

from .. import core, gn, mat
from . import adulto as A

L = A.L
T_VS = 0.845          # ventosa ventrale: all'altezza delle spalle, come nel SEM dell'adulto intero
T_GP = 0.88           # poro genitale: al bordo anteriore della cupola della ventrale (pannello C)
T_OS = 0.978          # ventosa orale, sulla faccia ventrale della punta del cono
T_CONE = 0.905
PHI_V = 1.5 * math.pi  # linea mediana ventrale

# coppe: (t, raggio esterno, raggio del lume (x, y), altezza della cupola, profondità del lume, larghezza della
# parete, labbro). Stime mie, in µm.
VENTOSE = {
    'ventrale': dict(t=T_VS, R=780.0, a=(290.0, 290.0), H=320.0, D=760.0, w=130.0, labbro=85.0),
    'orale': dict(t=T_OS, R=340.0, a=(150.0, 105.0), H=110.0, D=290.0, w=45.0, labbro=30.0),
    # un buchino di circa 35 × 25 µm con un orlo appena rilevato, non una papilla
    'poro': dict(t=T_GP, R=45.0, a=(17.0, 12.0), H=4.0, D=25.0, w=10.0, labbro=4.0),
}


def _ss(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


class FogliaVicina(A.RuffledLeaf):
    """La foglia dell'adulto con le ventose a coppa al posto delle fossette di Leaf."""

    def __init__(self, *a, **k):
        super().__init__(*a, t_vs=T_VS, t_gp=T_GP, t_cone=T_CONE, **k)
        self.coppe = []
        self.macchia_poro = 0.0      # niente alone scuro dipinto attorno al poro: il buco basta

    def coppa(self, t, R, a, H, D, w, labbro):
        self.coppe.append((float(t), float(R), (float(a[0]), float(a[1])), float(H), float(D), float(w),
                           float(labbro)))

    def altezza_coppe(self, x, y, maschere=False):
        """Rilievo delle coppe verso l'esterno della faccia ventrale (µm), nel punto (x, y) in pianta.
        Con maschere=True restituisce anche, per ogni punto: quanto è sulla cupola muscolare (0–1), quanto è dentro
        il lume (0–1, 1 sul fondo) e (dx, dy, R) rispetto al centro della coppa più vicina (per le strie radiali)."""
        h = np.zeros(np.broadcast(x, y).shape)
        cup = np.zeros_like(h)
        lum = np.zeros_like(h)
        vc = np.zeros(h.shape + (3,))
        best = np.full(h.shape, np.inf)
        for (t, R, (ax, ay), H, D, w, lab) in self.coppe:
            dx = x
            dy = y - float(self.y(t))
            r = np.hypot(dx, dy)
            # cupola: cima piatta fino a 0,45 R, poi una spalla arrotondata fino a R; un solco leggero alla base
            cupola = H * (1.0 - _ss((r / R - 0.42) / 0.6))
            solco = -0.12 * H * np.exp(-((r / R - 1.08) / 0.1) ** 2)
            # lume ellittico: parete ripida larga w, fondo a scodella
            ra = np.hypot(dx / ax, dy / ay)                      # 1 sul bordo del lume
            ae = np.sqrt(ax * ay)
            parete = 1.0 - _ss((ra - 1.0) * ae / w + 0.5)
            fondo = 1.0 - 0.25 * np.clip(ra, 0, 1) ** 2
            lume = D * parete * fondo
            lab_ = lab * np.exp(-(((ra - 1.0) * ae - 0.9 * w) / (0.8 * w)) ** 2)
            h = h + cupola + solco + lab_ - lume
            if maschere:
                cup = np.maximum(cup, 1.0 - _ss((r / R - 0.88) / 0.22))
                lum = np.maximum(lum, parete * fondo)
                vic = r / R < best
                best = np.where(vic, r / R, best)
                vc[vic] = np.stack([dx[vic] if np.ndim(dx) else np.full(vic.sum(), dx), dy[vic],
                                    np.full(vic.sum(), R)], -1)
        if maschere:
            return h, cup, lum, vc
        return h

    def surface(self, t, phi):
        P = super().surface(t, phi)
        if not self.coppe:
            return P
        s = np.sin(np.asarray(phi, dtype=np.float64))
        ventre = np.clip(-s * 3.0, 0, 1)
        P = P.copy()
        P[..., 2] -= self.altezza_coppe(P[..., 0], P[..., 1]) * ventre
        return P


def _punta_tonda(prof, r, scala=1.0):
    """Profilo (t, valore) con la punta anteriore arrotondata ad arco di cerchio di raggio r (in unità di L):
    nel SEM il cono finisce con un apice tondo che porta la ventosa orale, non a spigolo."""
    t0 = 1.0 - r
    out = [(t, scala * v) for t, v in prof if t < t0 - 0.004]
    for q in (0.0, 0.25, 0.45, 0.62, 0.75, 0.85, 0.92, 0.965, 0.99, 1.0):
        t = t0 + q * r
        out.append((t, math.sqrt(max(r * r - (t - t0) ** 2, 0.0))))
    return out


def make_leaf(seed=3):
    hw = _punta_tonda(A._PROFILO, 0.0306, scala=0.9)
    th = [(t, v) for t, v in A._SPESSORE if t < 0.98] + \
        [(t, 2 * v) for t, v in _punta_tonda([(0.0, 0.0)], 0.0142)[1:]]
    leaf = FogliaVicina(L, halfwidth=hw, thickness=th, dorsal=0.55, edge_exp=1.15, seed=seed)
    for k in ('ventrale', 'orale', 'poro'):
        leaf.coppa(**VENTOSE[k])
    return leaf


# ------------------------------------------------------------------------------------------------- maglia
def griglia(leaf, nu=1200, nv=800, infittisci=(('ventrale', 1.25, 0.15), ('poro', 5.0, 0.12))):
    """Parametri (t, phi) della maglia: coseno in t (fitto alle punte), uniforme in phi, poi una deformazione
    radiale liscia della griglia attorno a ogni coppa che avvicina le righe al centro (fattore minimo a: 1/a volte
    più fitta), senza cambiare la topologia. g(r) = r (a + (1 - a)(1 - exp(-(r/R0)^2))) è crescente: niente pieghe."""
    t = core.cos_spacing(nu)
    phi = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    T, PH = np.meshgrid(t, phi, indexing='ij')
    for nome, k, a in infittisci:
        c = VENTOSE[nome]
        tc, R0 = c['t'], k * c['R']
        wref = float(leaf.w(tc))
        Y = (T - tc) * L
        S = (np.mod(PH - PHI_V + np.pi, 2 * np.pi) - np.pi) * wref
        r = np.hypot(Y, S)
        f = a + (1 - a) * (1 - np.exp(-(r / R0) ** 2))
        T = tc + Y * f / L
        PH = PHI_V + S * f / wref
    T[0], T[-1] = 0.0, 1.0
    return T, PH


def mesh_veloce(name, V, quads, tris, coll, parent=None, material=None, riposo=True):
    """Mesh da array numpy senza liste Python (un milione di facce in pochi secondi)."""
    V = np.asarray(V, dtype=np.float64)
    quads = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    # facce verso l'esterno: volume con segno positivo
    c = V.mean(0)
    vol = 0.0
    for Fc in (quads[:, [0, 1, 2]], quads[:, [0, 2, 3]], tris):
        a, b, d = V[Fc[:, 0]] - c, V[Fc[:, 1]] - c, V[Fc[:, 2]] - c
        vol += float(np.einsum('ij,ij->i', a, np.cross(b, d)).sum())
    if vol < 0:
        quads = quads[:, ::-1]
        tris = tris[:, ::-1]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set('co', V.astype(np.float32).ravel())
    loops = np.concatenate([quads.ravel(), tris.ravel()])
    me.loops.add(len(loops))
    me.loops.foreach_set('vertex_index', loops.astype(np.int32))
    starts = np.concatenate([np.arange(len(quads)) * 4, len(quads) * 4 + np.arange(len(tris)) * 3])
    me.polygons.add(len(starts))
    me.polygons.foreach_set('loop_start', starts.astype(np.int32))
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    me.shade_smooth()
    if riposo:
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get('co', co)
        at = me.attributes.new('riposo', 'FLOAT_VECTOR', 'POINT')
        at.data.foreach_set('vector', co)
    ob = bpy.data.objects.new(name, me)
    core.link(ob, coll)
    if parent is not None:
        ob.parent = parent
    if material is not None:
        me.materials.append(material)
    return ob


def corpo_mesh(leaf, nu=1200, nv=800):
    """Vertici, quadrilateri, triangoli e attributi per vertice ('ventosa', 'lume', 'vc': vedi altezza_coppe)."""
    T, PH = griglia(leaf, nu, nv)
    P = leaf.surface(T, PH)
    _, cup, lum, vc = leaf.altezza_coppe(P[..., 0], P[..., 1], maschere=True)
    ventre = np.clip(-np.sin(PH) * 3.0, 0, 1)
    attr = {}
    for k, a in (('ventosa', cup * ventre), ('lume', lum * ventre), ('vc', vc)):
        mid = a[1:-1].reshape((-1,) + a.shape[2:])
        attr[k] = np.concatenate([a[0, :1].reshape((1,) + a.shape[2:]), mid, a[-1, :1].reshape((1,) + a.shape[2:])])
    rings = P[1:-1].reshape(-1, 3)
    V = np.concatenate([P[0].mean(0)[None], rings, P[-1].mean(0)[None]])
    nr = nu - 2
    i = np.arange(nr - 1)[:, None]
    j = np.arange(nv)[None, :]
    a = 1 + i * nv + j
    b = 1 + i * nv + (j + 1) % nv
    quads = np.stack([a, b, b + nv, a + nv], -1).reshape(-1, 4)
    j1 = np.arange(nv)
    last = len(V) - 1
    tris = np.concatenate([np.stack([np.zeros(nv, int), 1 + (j1 + 1) % nv, 1 + j1], -1),
                           np.stack([1 + (nr - 1) * nv + j1, 1 + (nr - 1) * nv + (j1 + 1) % nv,
                                     np.full(nv, last)], -1)])
    return V, quads, tris, attr


# ------------------------------------------------------------------------------------------------- spine
def linguetta(lung=64.0, larg=24.0, alza=7.0, spess=3.2, punta=0.3, nc=64, anelli=14):
    """Spina coperta dal tegumento, come nel pannello D del SEM: una linguetta che nasce sotto la pelle e si solleva
    verso la coda in un bordo libero arrotondato, appena appuntito. Assi locali: Z fuori dalla pelle, Y verso la
    coda, X di traverso. La faccia di sopra attraversa la pelle a circa un quarto della lunghezza con un angolo
    basso (circa 8°), così la parte anteriore si raccorda al tegumento invece di stare appoggiata sopra; la punta
    posteriore sta circa `alza` µm sopra la pelle e lascia un'ombra sotto di sé. Lo spessore va a zero sull'orlo,
    che con le normali lisciate si legge come un bordo arrotondato. Restituisce vertici e facce (chiusa)."""
    th = np.linspace(0.0, 2 * np.pi, nc, endpoint=False)
    u = 0.5 * lung * (1.0 + np.cos(th))                       # 0 davanti, lung in punta
    v = 0.5 * larg * np.sin(th) * (1.0 - punta * np.clip(np.cos(th), 0, 1) ** 3)
    C = np.stack([u, v], -1)
    cen = np.array([0.55 * lung, 0.0])

    def quota(uu, vv, s):
        x = np.clip(uu / lung, 0.0, 1.0)
        z = -1.2 + (alza + 1.2) * np.sin(0.5 * np.pi * x) ** 2     # sale senza spigoli di curvatura
        z_top = z - 0.08 * larg * s ** 2                      # bombata di traverso
        spessore = spess * np.sqrt(np.clip(1.0 - s ** 2, 0.0, 1.0)) * (0.6 + 0.4 * x) + 0.4
        return z_top, z_top - spessore
    Vt, Vb = [], []
    for s in np.linspace(1.0, 0.0, anelli + 1)[:-1]:          # anelli dall'orlo verso il centro
        Q = cen + (C - cen) * s
        zt, zb = quota(Q[:, 0], Q[:, 1], s)
        Vt.append(np.stack([Q[:, 1], Q[:, 0], zt], -1))
        Vb.append(np.stack([Q[:, 1], Q[:, 0], zb], -1))
    zt, zb = quota(np.array([cen[0]]), np.array([0.0]), 0.0)
    Vt.append(np.array([[0.0, cen[0], zt[0]]]))
    Vb.append(np.array([[0.0, cen[0], zb[0]]]))
    Vt, Vb = np.concatenate(Vt), np.concatenate(Vb)
    V = np.concatenate([Vt, Vb])
    # Y locale verso la coda: la linguetta parte a u = 0 davanti; la portiamo con l'attacco attorno all'origine
    V[:, 1] -= 0.4 * lung
    off, n, rings = len(Vt), nc, anelli
    F = []
    for r in range(rings - 1):
        for i in range(n):
            j = (i + 1) % n
            F.append([r * n + i, r * n + j, (r + 1) * n + j, (r + 1) * n + i])
            F.append([off + r * n + i, off + (r + 1) * n + i, off + (r + 1) * n + j, off + r * n + j])
    ci, cbi = rings * n, off + rings * n
    for i in range(n):
        j = (i + 1) % n
        F.append([(rings - 1) * n + i, (rings - 1) * n + j, ci])
        F.append([off + (rings - 1) * n + j, off + (rings - 1) * n + i, cbi])
        F.append([i, off + i, off + j, j])                      # orlo
    return V, F


def papilla(r=9.0, h=6.0, nu=6, nv=16):
    """Papilla sensoriale: cupola bassa (base sotto la pelle)."""
    V = []
    for i in range(nu + 1):
        th = (math.pi / 2) * i / nu
        for j in range(nv):
            ph = 2 * math.pi * j / nv
            V.append((r * math.sin(th) * math.cos(ph), r * math.sin(th) * math.sin(ph), h * math.cos(th) - 1.5))
    V.append((0.0, 0.0, -3.0))
    F = []
    for i in range(nu):
        for j in range(nv):
            k = (j + 1) % nv
            if i == 0:
                continue
            F.append([(i - 1) * nv + j, (i - 1) * nv + k, i * nv + k, i * nv + j])
    for j in range(nv):
        F.append([nu * nv + j, nu * nv + (j + 1) % nv, len(V) - 1])
    # chiusura in cima: il primo anello è collassato (sin 0 = 0), facce degeneri tolte da validate
    return np.array(V), F


def passo_spine(t):
    """Passo fra le spine (µm) e scala della spina lungo il corpo: grandi e distanti circa 65 µm attorno alla
    ventrale e sulle spalle (pannelli C e D del SEM), piccole e fitte sul cono verso la ventosa orale (pannello B),
    rade e piccole dietro (fig. 6 del SEM del 2009)."""
    t = np.asarray(t, dtype=np.float64)
    q = np.clip((0.78 - t) / 0.78, 0, 1)
    cono = 1.0 - 0.62 * _ss((t - 0.90) / 0.06)
    passo = 64.0 * cono * (1.0 + 2.4 * q ** 1.3)
    scala = cono * (1.0 - 0.5 * q)
    return passo, scala


def punti_spine(leaf, rng, t0=0.006, t1=0.995):
    """File trasversali di spine a quinconce su tutto il corpo, con le zone senza spine attorno alle coppe."""
    T, PH = [], []
    t = t0
    riga = 0
    while t < t1:
        passo, _ = passo_spine(t)
        ph = np.linspace(0, 2 * np.pi, 721)
        P = leaf.raw(np.full_like(ph, t), ph)
        per = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
        n = max(8, int(per / passo))
        # mezzo passo di sfasamento fra una fila e l'altra (quinconce), lungo il perimetro
        ph = leaf.perimeter_phi(t, 2 * n)[(riga % 2)::2]
        # scarto casuale del 12 % del passo (sulle facce piatte un arco ds vale circa ds / w in phi)
        ph = ph + rng.normal(0, 0.12, len(ph)) * (per / n) / float(leaf.w(t))
        tt = t + rng.normal(0, 0.1, len(ph)) * passo / L
        T.append(tt)
        PH.append(ph)
        t += 0.85 * passo / L
        riga += 1
    t = np.clip(np.concatenate(T), 0.001, 0.999)
    ph = np.concatenate(PH)
    p, nrm = leaf.normal(t, ph)
    ok = np.ones(len(t), bool)
    # niente spine sulla cupola della ventosa ventrale, attorno al poro genitale e dentro il labbro dell'orale
    ventre = np.sin(ph) < -0.2
    for nome, k in (('ventrale', 1.06), ('poro', 1.6), ('orale', 0.62)):
        c = VENTOSE[nome]
        d = np.hypot(p[:, 0], p[:, 1] - float(leaf.y(c['t'])))
        ok &= ~(ventre & (d < k * c['R']))
    # zona liscia fra poro genitale e ventosa ventrale (SEM, fig. 11)
    yv, yg = float(leaf.y(T_VS)), float(leaf.y(T_GP))
    liscio = ventre & (p[:, 1] > yv) & (p[:, 1] < yg + 150) & (np.abs(p[:, 0]) < 520)
    ok &= ~liscio
    p, nrm, t, ph = p[ok], nrm[ok], t[ok], ph[ok]
    back = np.array([0.0, -1.0, 0.0])
    tang = back - np.sum(nrm * back, -1, keepdims=True) * nrm
    tang /= np.linalg.norm(tang, axis=-1, keepdims=True) + 1e-9
    # un po' di disordine nell'orientamento (il SEM mostra file regolari ma non allineate al grado)
    ang = rng.normal(0, 0.12, len(p))
    side = np.cross(nrm, tang)
    tang = tang * np.cos(ang)[:, None] + side * np.sin(ang)[:, None]
    rot = core.euler_from_frame(nrm, tang)
    _, scala = passo_spine(t)
    scl = scala * rng.uniform(0.85, 1.12, len(p))
    return p, rot, scl, t


def punti_papille(leaf, rng, n=300):
    """Papille sensoriali sparse: zona liscia fra poro e ventosa ventrale, cupola della ventrale, labbro dell'orale."""
    out = []
    yv, yg, yo = (float(leaf.y(VENTOSE[k]['t'])) for k in ('ventrale', 'poro', 'orale'))
    # zona liscia: punti in pianta, poi sulla faccia ventrale
    k = 0
    while k < n:
        x = rng.uniform(-900, 900)
        y = rng.uniform(yv - 900, yg + 250)
        dv = np.hypot(x, y - yv)
        dg = np.hypot(x, y - yg)
        zona = (dv > 560) & (dg > 70) & ((dv < 900) | ((y > yv) & (np.abs(x) < 560)))
        if zona:
            out.append((x, y))
            k += 1
    for th in np.linspace(0, 2 * np.pi, 26, endpoint=False):
        out.append((1.25 * VENTOSE['orale']['a'][0] * math.cos(th), yo + 1.35 * VENTOSE['orale']['a'][1] * math.sin(th)))
    XY = np.array(out)
    t = leaf.t_of_y(XY[:, 1])
    u = np.clip(XY[:, 0] / leaf.w(t), -0.999, 0.999)
    ph = 2 * np.pi - np.arccos(u)                        # faccia ventrale: phi in (pi, 2 pi)
    p, nrm = leaf.normal(t, ph)
    back = np.array([0.0, -1.0, 0.0])
    tang = back - np.sum(nrm * back, -1, keepdims=True) * nrm
    tang /= np.linalg.norm(tang, axis=-1, keepdims=True) + 1e-9
    rot = core.euler_from_frame(nrm, tang)
    scl = rng.uniform(0.8, 1.3, len(p))
    return p, rot, scl


TINTA_SPINE = np.array([1.0, 0.77, 0.68], np.float32)
TINTA_PAPILLE = np.array([1.0, 0.88, 0.8], np.float32)
# il tessuto, che diffonde la luce in profondità, appare più caldo e saturo del colore dipinto; le spine, sottili,
# meno: la tinta compensa (tarata confrontando i pixel del corpo e delle spine nei fotogrammi di prova)


def colore_in(C, box, P):
    """Colore dipinto nei punti P (pianta x, y), lineare (come lo legge il materiale del corpo dall'immagine)."""
    x0, y0, x1, y1 = box
    ny, nx = C.shape[:2]
    ix = np.clip(((P[:, 0] - x0) / (x1 - x0) * (nx - 1)).round().astype(int), 0, nx - 1)
    iy = np.clip(((y1 - P[:, 1]) / (y1 - y0) * (ny - 1)).round().astype(int), 0, ny - 1)
    c = C[iy, ix, :3].astype(np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


# ------------------------------------------------------------------------------------------------- materiali
def _lod(nt, periodo, pix_ang, loc):
    """Fattore 0–1 che spegne un rilievo di passo `periodo` (µm) quando un pixel ne copre più di un quarto:
    pixel = distanza dalla camera × angolo di un pixel."""
    cam = nt.nodes.new('ShaderNodeCameraData')
    cam.location = loc
    m1 = nt.nodes.new('ShaderNodeMath')
    m1.operation = 'MULTIPLY'
    m1.location = (loc[0] + 180, loc[1])
    nt.links.new(cam.outputs['View Distance'], m1.inputs[0])
    m1.inputs[1].default_value = pix_ang
    # f = clamp(periodo / (4 pixel) - 1) : 1 se il pixel è <= periodo/8, 0 se >= periodo/4
    m2 = nt.nodes.new('ShaderNodeMath')
    m2.operation = 'DIVIDE'
    m2.location = (loc[0] + 360, loc[1])
    m2.inputs[0].default_value = periodo / 4.0
    nt.links.new(m1.outputs[0], m2.inputs[1])
    m3 = nt.nodes.new('ShaderNodeMath')
    m3.operation = 'SUBTRACT'
    m3.use_clamp = True
    m3.location = (loc[0] + 540, loc[1])
    nt.links.new(m2.outputs[0], m3.inputs[0])
    m3.inputs[1].default_value = 1.0
    return m3.outputs[0]


def _bagnato(b, peso=0.18, rugosita=0.2):
    mat._set(b, 'Coat Weight', peso)
    mat._set(b, 'Coat Roughness', rugosita)
    mat._set(b, 'Coat IOR', 1.33)


def materiale_corpo(img_c, img_h, box, pix_ang):
    """Tessuto: colore e rilievo dipinti (adulto.dipingi), un po' meno saturi; diffusione sotto la superficie; velo
    bagnato leggero; rilievo a tre scale (ondulazioni di ~200 µm, pieghe trasversali di ~70 µm, pieghe fini di
    16 µm con la grana), le ultime due spente da lontano. Sulle ventose (attributi della maglia): cupola muscolare
    più chiara con strie radiali e concentriche, lume scuro e rossastro."""
    m, nt, out = mat._new('adulto vicino · tegumento')
    N, Lk = nt.nodes, nt.links

    def nodo(kind, x, y, **kw):
        n = N.new(kind)
        n.location = (x, y)
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def op(o, a, b=None, x=0, y=0, clamp=False):
        n = nodo('ShaderNodeMath', x, y, operation=o, use_clamp=clamp)
        for k, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[k].default_value = v
            else:
                Lk.new(v, n.inputs[k])
        return n.outputs[0]

    def attr(nome, x, y):
        a = nodo('ShaderNodeAttribute', x, y, attribute_type='GEOMETRY', attribute_name=nome)
        return a

    x0, y0, x1, y1 = box
    rip = mat.riposo(nt, loc=(-2200, 0))
    mp = nodo('ShaderNodeMapping', -1900, 300)
    mp.inputs['Scale'].default_value = (1.0 / (x1 - x0), 1.0 / (y1 - y0), 1.0)
    mp.inputs['Location'].default_value = (-x0 / (x1 - x0), -y0 / (y1 - y0), 0.0)
    Lk.new(rip, mp.inputs['Vector'])
    tex = []
    for i, img in enumerate((img_c, img_h)):
        n = nodo('ShaderNodeTexImage', -1650, 400 - 300 * i, image=img, extension='EXTEND', interpolation='Cubic')
        Lk.new(mp.outputs['Vector'], n.inputs['Vector'])
        tex.append(n)
    hs = nodo('ShaderNodeHueSaturation', -1350, 450)
    hs.inputs['Saturation'].default_value = 0.9
    hs.inputs['Value'].default_value = 1.0
    # tinta spostata di 6° verso il rosso: nelle parti scure (fianchi visti da sotto) il bruno-ocra dipinto, a 36°,
    # sembrava oliva; i bruni dei fianchi misurati nel video stanno a 28–30°
    hs.inputs['Hue'].default_value = 0.5 - 6.0 / 360.0
    Lk.new(tex[0].outputs['Color'], hs.inputs['Color'])

    # chiazze lente di colore (follicoli vitellini, ciechi, spessore che cambia visti attraverso il tegumento)
    nc = nodo('ShaderNodeTexNoise', -1650, 700)
    nc.inputs['Scale'].default_value = 1.0 / 140.0
    nc.inputs['Detail'].default_value = 3.0
    nc.inputs['Roughness'].default_value = 0.6
    Lk.new(rip, nc.inputs['Vector'])
    mc = nodo('ShaderNodeMix', -1150, 650, data_type='RGBA', blend_type='MULTIPLY')
    mc.inputs['Factor'].default_value = 1.0
    Lk.new(hs.outputs['Color'], mc.inputs['A'])
    rc = nodo('ShaderNodeMapRange', -1400, 700)
    rc.inputs['From Min'].default_value = 0.3
    rc.inputs['From Max'].default_value = 0.7
    rc.inputs['To Min'].default_value = 0.82
    rc.inputs['To Max'].default_value = 1.12
    Lk.new(nc.outputs['Fac'], rc.inputs['Value'])
    cc = nodo('ShaderNodeCombineColor', -1250, 700)
    for k in ('Red', 'Green', 'Blue'):
        Lk.new(rc.outputs['Result'], cc.inputs[k])
    Lk.new(cc.outputs['Color'], mc.inputs['B'])

    # ventose: cupola chiara, lume scuro
    av = attr('ventosa', -1650, -50)
    al = attr('lume', -1650, -200)
    avc = attr('vc', -1650, -350)
    m1 = nodo('ShaderNodeMix', -1050, 450, data_type='RGBA', blend_type='MIX')
    Lk.new(op('MULTIPLY', av.outputs['Fac'], 0.85, -1300, 100), m1.inputs['Factor'])
    Lk.new(mc.outputs['Result'], m1.inputs['A'])
    m1.inputs['B'].default_value = (0.5, 0.33, 0.22, 1.0)
    m2 = nodo('ShaderNodeMix', -850, 450, data_type='RGBA', blend_type='MIX')
    Lk.new(op('MULTIPLY', op('POWER', al.outputs['Fac'], 0.6, -1300, -150), 0.9, -1150, -150), m2.inputs['Factor'])
    Lk.new(m1.outputs['Result'], m2.inputs['A'])
    m2.inputs['B'].default_value = (0.22, 0.09, 0.06, 1.0)

    b = nodo('ShaderNodeBsdfPrincipled', 300, 300)
    Lk.new(m2.outputs['Result'], b.inputs['Base Color'])
    mat._set(b, 'Subsurface Weight', 1.0)
    # raggio moderato e poco diverso fra i canali: con 260 µm e (1; 0,72; 0,48) il margine sottile diventava
    # rosa pallido e le parti spesse arancio-oliva, e il rilievo fine spariva sotto la diffusione
    mat._set(b, 'Subsurface Radius', (1.0, 0.85, 0.7))
    mat._set(b, 'Subsurface Scale', 130.0)
    mat._set(b, 'Roughness', 0.5)
    mat._set(b, 'IOR', 1.4)
    mat._set(b, 'Specular IOR Level', 0.2)
    _bagnato(b)

    # --- rilievo
    sep = nodo('ShaderNodeSeparateXYZ', -1900, -700)
    Lk.new(rip, sep.inputs['Vector'])
    # ondulazioni lente (~200 µm) e pieghe trasversali (~70 µm) con percorso irregolare
    n1 = nodo('ShaderNodeTexNoise', -1650, -650)
    n1.inputs['Scale'].default_value = 1.0 / 200.0
    n1.inputs['Detail'].default_value = 4.0
    n1.inputs['Roughness'].default_value = 0.55
    Lk.new(rip, n1.inputs['Vector'])
    n2 = nodo('ShaderNodeTexNoise', -1650, -900)
    n2.inputs['Scale'].default_value = 1.0 / 260.0
    n2.inputs['Detail'].default_value = 2.0
    Lk.new(rip, n2.inputs['Vector'])
    yw = op('MULTIPLY_ADD', n2.outputs['Fac'], 160.0, -1400, -900)
    yw = op('ADD', yw, sep.outputs['Y'], -1250, -900)
    pieghe = op('SINE', op('MULTIPLY', yw, 2 * math.pi / 70.0, -1100, -900), None, -950, -900)
    # pieghe fini (16 µm) e grana (celle di 9 µm)
    n3 = nodo('ShaderNodeTexNoise', -1650, -1150)
    n3.inputs['Scale'].default_value = 1.0 / 90.0
    n3.inputs['Detail'].default_value = 3.0
    Lk.new(rip, n3.inputs['Vector'])
    yf = op('ADD', op('MULTIPLY', n3.outputs['Fac'], 45.0, -1400, -1150), sep.outputs['Y'], -1250, -1150)
    fini = op('SINE', op('MULTIPLY', yf, 2 * math.pi / 16.0, -1100, -1150), None, -950, -1150)
    vo = nodo('ShaderNodeTexVoronoi', -1650, -1400, feature='F1')
    vo.inputs['Scale'].default_value = 1.0 / 9.0
    Lk.new(rip, vo.inputs['Vector'])
    fine = op('ADD', fini, vo.outputs['Distance'], -800, -1250)
    # strie delle ventose: radiali (una ogni ~6,5 µm di raggio) e concentriche (ogni 22 µm)
    sv = nodo('ShaderNodeSeparateXYZ', -1400, -350)
    Lk.new(avc.outputs['Vector'], sv.inputs['Vector'])
    ang = op('ARCTAN2', sv.outputs['Y'], sv.outputs['X'], -1200, -300)
    rad = op('SINE', op('MULTIPLY', ang, op('DIVIDE', sv.outputs['Z'], 6.5, -1200, -450), -1050, -350), None,
             -900, -350)
    rr = nodo('ShaderNodeVectorMath', -1200, -550, operation='LENGTH')
    cxy = nodo('ShaderNodeCombineXYZ', -1300, -550)
    Lk.new(sv.outputs['X'], cxy.inputs['X'])
    Lk.new(sv.outputs['Y'], cxy.inputs['Y'])
    Lk.new(cxy.outputs['Vector'], rr.inputs[0])
    conc = op('SINE', op('MULTIPLY', rr.outputs['Value'], 2 * math.pi / 22.0, -1050, -550), None, -900, -550)
    strie = op('MULTIPLY', op('ADD', op('MULTIPLY', rad, 0.7, -750, -350), op('MULTIPLY', conc, 0.5, -750, -550),
                              -600, -450),
               op('MULTIPLY', av.outputs['Fac'], op('SUBTRACT', 1.0, al.outputs['Fac'], -1300, -250), -750, -200),
               -450, -400)
    # sulle cupole niente pieghe trasversali: le strie al loro posto
    fuori = op('SUBTRACT', 1.0, av.outputs['Fac'], -750, -750, clamp=True)
    lod70 = _lod(nt, 70.0, pix_ang, (-1100, -1600))
    lod16 = _lod(nt, 16.0, pix_ang, (-1100, -1800))
    lod_s = _lod(nt, 13.0, pix_ang, (-1100, -2000))
    h = op('MULTIPLY', n1.outputs['Fac'], 9.0, -600, -650)
    # pieghe a tratti: l'ampiezza segue il rumore lento (nel SEM sono corte e interrotte, non un'impronta digitale)
    tratti = op('MULTIPLY', op('SUBTRACT', n2.outputs['Fac'], 0.42, -1400, -1000, clamp=True), 4.0, -1250, -1000,
                clamp=True)
    t1 = op('MULTIPLY', op('MULTIPLY', op('MULTIPLY', pieghe, tratti, -800, -950), fuori, -750, -900),
            op('MULTIPLY', lod70, 1.2, -600, -1600), -500, -900)
    h = op('ADD', h, t1, -400, -750)
    t2 = op('MULTIPLY', op('MULTIPLY', fine, fuori, -650, -1250), op('MULTIPLY', lod16, 0.8, -600, -1800),
            -500, -1200)
    h = op('ADD', h, t2, -300, -850)
    t3 = op('MULTIPLY', strie, op('MULTIPLY', lod_s, 1.6, -600, -2000), -400, -1400)
    h = op('ADD', h, t3, -200, -950)
    b1 = nodo('ShaderNodeBump', -100, -300)
    mat._set(b1, 'Strength', 0.6)
    mat._set(b1, 'Distance', 60.0)
    Lk.new(tex[1].outputs['Color'], b1.inputs['Height'])
    b2 = nodo('ShaderNodeBump', 100, -600)
    mat._set(b2, 'Strength', 1.0)
    mat._set(b2, 'Distance', 1.0)
    Lk.new(h, b2.inputs['Height'])
    Lk.new(b1.outputs['Normal'], b2.inputs['Normal'])
    Lk.new(b2.outputs['Normal'], b.inputs['Normal'])
    Lk.new(b.outputs['BSDF'], out.inputs['Surface'])
    m.diffuse_color = (0.85, 0.7, 0.5, 1.0)
    return m


def materiale_spine(nome='adulto vicino · spine'):
    """Spine e papille: coperte dal tegumento (SEM), quindi dello stesso colore del punto in cui stanno (attributo
    'col' dell'istanza), appena più chiare e più lucide; un po' traslucide."""
    m, nt, out = mat._new(nome)
    N, Lk = nt.nodes, nt.links
    at = N.new('ShaderNodeAttribute')
    at.location = (-700, 200)
    at.attribute_type = 'INSTANCER'
    at.attribute_name = 'col'
    hsv = N.new('ShaderNodeHueSaturation')
    hsv.location = (-450, 200)
    # il colore arriva già corretto (vedi TINTA_SPINE): qui solo un po' più chiaro, come nel video
    hsv.inputs['Saturation'].default_value = 1.0
    hsv.inputs['Value'].default_value = 1.05
    Lk.new(at.outputs['Color'], hsv.inputs['Color'])
    b = N.new('ShaderNodeBsdfPrincipled')
    b.location = (0, 200)
    Lk.new(hsv.outputs['Color'], b.inputs['Base Color'])
    # diffusione corta: una spina è spessa pochi µm, con raggi più lunghi la luce la attraversa e la ingrigisce;
    # rugosità e velo bagnato come il corpo, perché la spina è coperta dallo stesso tegumento
    mat._set(b, 'Subsurface Weight', 0.2)
    mat._set(b, 'Subsurface Radius', (1.0, 0.85, 0.7))
    mat._set(b, 'Subsurface Scale', 5.0)
    mat._set(b, 'Roughness', 0.5)
    mat._set(b, 'IOR', 1.4)
    _bagnato(b)
    Lk.new(b.outputs['BSDF'], out.inputs['Surface'])
    m.diffuse_color = (0.9, 0.8, 0.6, 1.0)
    return m


def build(coll, parent=None, seed=3, name='Adulto', nu=1200, nv=800, pix_ang=1e-3, spine=True):
    rng = np.random.default_rng(seed)
    leaf = make_leaf(seed)
    root = core.empty(name, coll, parent=parent, size=2000)
    V, Q, Tr, at = corpo_mesh(leaf, nu, nv)
    C, H, box = A.dipingi(leaf, rng)
    mc = materiale_corpo(A._immagine('adulto · colore', C), A._immagine('adulto · rilievo', H, colore=False),
                         box, pix_ang)
    corpo = mesh_veloce('adulto · corpo', V, Q, Tr, coll, parent=root, material=mc)
    for k, v in at.items():
        core.set_attr(corpo.data, k, v)
    print('adulto vicino: corpo %d vertici, %d facce' % (len(V), len(Q) + len(Tr)))
    pcs = []
    if spine:
        ms = materiale_spine()
        sV, sF = linguetta()
        tmpl = core.mesh_object('forma · spina', sV, sF, coll, smooth=True, material=ms)
        tmpl.location = (-60000, 0, 0)
        tmpl.hide_render = True
        tmpl.hide_viewport = True
        p, rot, scl, t = punti_spine(leaf, rng)
        col = colore_in(C, box, p) * TINTA_SPINE
        pc = core.point_cloud('adulto · spine', coll, p, parent=root, rot=rot, scl=scl, col=col)
        gn.add_instancer(pc, tmpl)
        pcs.append(pc)
        print('adulto vicino: %d spine' % len(p))
        pV, pF = papilla()
        tp = core.mesh_object('forma · papilla', pV, pF, coll, smooth=True, material=ms)
        tp.location = (-60000, 3000, 0)
        tp.hide_render = True
        tp.hide_viewport = True
        p2, rot2, scl2 = punti_papille(leaf, rng)
        col2 = colore_in(C, box, p2)
        # sulle cupole il tessuto è il muscolo chiaro della ventosa, non il colore dell'utero dipinto sotto
        _, cup2, _, _ = leaf.altezza_coppe(p2[:, 0], p2[:, 1], maschere=True)
        col2 = col2 * (1 - cup2[:, None]) + np.array([0.47, 0.33, 0.22], np.float32) * cup2[:, None]
        pp = core.point_cloud('adulto · papille', coll, p2, parent=root, rot=rot2, scl=scl2,
                              col=(col2 * TINTA_PAPILLE).astype(np.float32))
        gn.add_instancer(pp, tp)
        pcs.append(pp)
    root['lunghezza_um'] = L
    return root, leaf, corpo, pcs
