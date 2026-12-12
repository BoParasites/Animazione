"""Adulto (fegato, dotti biliari), modellato sulle riprese dal vivo del video di riferimento (Bennett & Barlow
2021, 0:17–0:23 e 3:33–3:49): verme vivo su fondo nero, illuminato dall'alto.

Dal video: tessuto opaco, giallo-ocra al centro e davanti, bruno-ocra ai fianchi e dietro (colori misurati sui
fotogrammi a 3:43, sotto la luce del video); foglia larga con la larghezza massima a circa un terzo dalla testa;
cono cefalico chiaro, "spalle" arrotondate; il terzo esterno della lamina fa lembi larghi che si piegano in su e in
giù (8–10 per lato) e che la luce dall'alto mostra come bande chiare e scure perpendicolari al bordo; dietro la
ventosa ventrale il corpo fa pieghe ad arco (creste chiare); una macchia rosso-bruna compatta alla base del cono
(l'utero pieno di uova) con il punto chiaro della ventosa ventrale; una linea bianca netta sulla linea mediana
nella metà posteriore; un ventaglio di strie sottili nella punta posteriore. Gli organi interni non si vedono come
oggetti: un adulto vivo non è trasparente. Pieghe e archi sono geometria, non disegno.
Dai manuali: 20–30 × 8–13 mm, spessore ~1–1,5 mm; ventosa orale all'apice del cono, ventrale alla sua base;
tegumento coperto di spine (Bennett 1975, J Parasitol 61:892), che nel video brillano da vicino (0:41–0:51).

Stime mie: lunghezza 22 mm (con il rapporto 1,66, un po' meno largo dell'animale contratto del video), spessori,
ampiezza e numero dei lembi e degli archi, colori dell'albedo (tarati perché il render, con le luci di LUCI, dia
la stessa luminosità media dei fotogrammi del video: mediana ~117 su 255 in entrambi).
"""
import math
import os
import tempfile

import bpy
import numpy as np

from .. import core, gn, mat
from .verme import Leaf, spine_mesh, spine_points

APERTURA = 0.05   # raggio dell'apertura / dimensione dell'oggetto: profondità di campo (vedi anima_stadi.fuoco)

L = 22000.0
T_VS = 0.82           # ventosa ventrale
T_GP = 0.85            # poro genitale, davanti alla ventosa ventrale
T_CONE = 0.905         # base del cono cefalico
LUCI = {'back': 1.1, 'front': 1.45, 'radente': (-62.0, 38.0, 1.35)}   # tarate sulla luminosità del video (3:43); la radente mostra le pieghe

# semilarghezza / L misurata sulla sagoma del video (3:43), dal fondo (t = 0) alla punta del cono (t = 1), poi
# ristretta del 10 % (vedi sopra) e con il cono reso un po' più lungo, come appare negli altri fotogrammi
_PROFILO = [(0.0, 0.0), (0.008, 0.028), (0.025, 0.058), (0.05, 0.082), (0.075, 0.103), (0.1, 0.122),
            (0.15, 0.157), (0.2, 0.187), (0.25, 0.213), (0.3, 0.236), (0.35, 0.256), (0.4, 0.273), (0.45, 0.288),
            (0.5, 0.3), (0.55, 0.312), (0.6, 0.322), (0.65, 0.33),
            (0.7, 0.335), (0.75, 0.332), (0.79, 0.316), (0.82, 0.294), (0.845, 0.262), (0.865, 0.218),
            (0.88, 0.166), (0.892, 0.115), (0.9, 0.077), (0.91, 0.057), (0.95, 0.045), (0.975, 0.034),
            (0.99, 0.022), (0.997, 0.011), (1.0, 0.0)]
_SPESSORE = [(0.0, 0.0), (0.01, 0.012), (0.06, 0.03), (0.25, 0.048), (0.5, 0.058), (0.7, 0.064), (0.8, 0.066),
             (0.86, 0.06), (0.9, 0.048), (0.95, 0.036), (0.985, 0.028), (0.997, 0.016), (1.0, 0.0)]


class RuffledLeaf(Leaf):
    """Foglia con il margine a pieghe: il terzo esterno della lamina si piega in su e in giù in lembi larghi
    (8–10 per lato nel video, 3:43), diversi sui due lati; il contorno in pianta ondeggia con le pieghe. Dietro la
    ventosa ventrale il corpo fa pieghe ad arco (gli archi chiari del video sono creste, non disegni).
    I lembi sono bassi (amp 0,011 L): con lembi alti il margine visto di lato sembrava una lasagna. Il SEM
    dell'adulto intero mostra un margine quasi dritto con pieghe trasversali corte: 'pieghe' per lato, a distanze
    casuali, ognuna un solco stretto in cui la lamina si piega in giù, con una piccola tacca nel contorno."""

    def __init__(self, *a, waves=8.5, amp=0.011, scallop=0.004, crespa=0.0, archi=0.011, pieghe=13, seed=0,
                 t_vs=T_VS, t_gp=T_GP, t_cone=T_CONE, **k):
        super().__init__(*a, **k)
        rng = np.random.default_rng(seed)
        self.t_vs, self.t_gp, self.t_cone = t_vs, t_gp, t_cone
        self.waves = waves
        self.amp = amp
        self.scallop = scallop
        self.crespa = crespa
        self.archi = archi
        self.ph = rng.uniform(0, 2 * np.pi, (2, 4))
        self.jit = rng.uniform(0.85, 1.2, (2, 4))
        # pieghe trasversali del margine (SEM dell'adulto intero: il margine laterale è quasi dritto, interrotto da
        # solchi corti perpendicolari al bordo, a distanze irregolari, diversi sui due lati)
        self.solchi = []
        for side in (0, 1):
            tk = np.sort(rng.uniform(0.06, t_cone - 0.04, pieghe))
            self.solchi.append((tk, rng.uniform(0.5, 1.0, pieghe), rng.uniform(0.12, 0.3, pieghe)))

    def _onda(self, t, side):
        ph, jt = self.ph[side], self.jit[side]
        n = self.waves
        # fase un po' irregolare (lembi di larghezza diversa) e ampiezza che cambia lungo il margine
        f = 2 * np.pi * n * jt[0] * t + ph[0] + 1.5 * np.sin(2 * np.pi * 1.3 * jt[1] * t + ph[1]) + \
            0.7 * np.sin(2 * np.pi * 2.9 * jt[3] * t + ph[3])
        env = 0.6 + 0.4 * np.sin(2 * np.pi * 1.1 * jt[2] * t + ph[2])
        return np.sin(f) * env, f

    def surface(self, t, phi):
        P = super().surface(t, phi)
        t = np.asarray(t, dtype=np.float64)
        c = np.cos(np.asarray(phi, dtype=np.float64))
        side = (c < 0).astype(int)
        u = np.abs(c)
        P = P.copy()
        # solo sul corpo, non sul cono né sulla punta posteriore
        body = np.clip((t - 0.015) / 0.05, 0, 1) * np.clip((self.t_cone - 0.005 - t) / 0.035, 0, 1)
        edge = np.clip((u - 0.38) / 0.62, 0, 1) ** 1.8
        o0, f0 = self._onda(t, 0)
        o1, f1 = self._onda(t, 1)
        dz = np.where(side == 0, o0, o1)
        fase = np.where(side == 0, f0, f1)
        P[..., 2] += self.amp * self.L * dz * edge * body
        # il contorno in pianta: un lembo piegato si accorcia, e il bordo fa un festone sfasato rispetto alla piega
        # più lobi piccoli fra un lembo e l'altro: il contorno del video non è liscio
        lobi = np.sin(2.3 * fase + 3 * self.ph[0, 2] * (1 - 2 * side)) * 0.2
        P[..., 0] *= 1.0 + self.scallop * (np.sin(fase + 1.2) + lobi) * edge ** 1.5 * body
        # solchi trasversali: una gola stretta che entra dal bordo per il 12–30 % della semilarghezza, con una piccola
        # tacca nel contorno
        if self.solchi:
            gola = np.zeros_like(t)
            tacca = np.zeros_like(t)
            for sd in (0, 1):
                tk, hk, lk = self.solchi[sd]
                for tt, hh, ll in zip(tk, hk, lk):
                    g = hh * np.exp(-((t - tt) / 0.0035) ** 2) * np.clip((u - (1.0 - ll)) / ll, 0, 1) ** 1.3
                    g = np.where(side == sd, g, 0.0)
                    gola += g
                    tacca += np.where(side == sd, hh * np.exp(-((t - tt) / 0.005) ** 2) *
                                      np.clip((u - 0.9) / 0.1, 0, 1), 0.0)
            # la lamina si piega in giù lungo il solco (le due facce insieme: nessuna compenetrazione)
            P[..., 2] -= 0.008 * self.L * gola * body
            P[..., 0] *= 1.0 - 0.02 * tacca * body
        if self.crespa:
            orlo = np.clip((u - 0.85) / 0.15, 0, 1) ** 2 * body
            P[..., 0] *= 1.0 + self.crespa * np.sin(2 * np.pi * 61.0 * t + 3 * self.ph[0, 3]) * orlo
        # pieghe ad arco dietro la ventosa ventrale: tutta la lamina sale in creste sottili
        if self.archi:
            yv = float(self.y(self.t_vs))
            dx, dy = P[..., 0], P[..., 1] - yv
            r = np.hypot(dx, dy * 1.05) / self.L
            ang = np.arctan2(-dy, np.abs(dx) + 1e-9)          # +pi/2 = dietro, 0 = di lato
            cresta = np.zeros_like(r)
            for k, (rk, hk) in enumerate(((0.09, 1.0), (0.13, 0.8), (0.175, 0.55))):
                rr = rk * (1 + 0.05 * np.sin(3.0 * ang + k) + 0.025 * np.sin(7.0 * ang + 2.0 * k))
                hh = hk * (0.65 + 0.35 * np.sin(4.0 * ang + 1.7 * k))
                cresta += hh * np.exp(-((r - rr) / 0.009) ** 2)
            cresta *= np.clip((ang + 0.35) / 0.6, 0, 1) * np.clip((t - 0.5) / 0.1, 0, 1) * \
                np.clip(1 - u / 0.95, 0, 1)
            P[..., 2] += self.archi * self.L * cresta
        return P


def make_leaf(seed=3):
    hw = [(t, 0.9 * w) for t, w in _PROFILO]
    leaf = RuffledLeaf(L, halfwidth=hw, thickness=_SPESSORE, dorsal=0.55, edge_exp=1.15, seed=seed)
    leaf.add_sucker(0.985, 0.0, 330.0, 150.0, 60.0)        # ventosa orale, all'apice del cono
    leaf.add_sucker(T_VS, 0.0, 700.0, 300.0, 170.0)         # ventosa ventrale
    leaf.add_sucker(T_GP, 0.0, 130.0, 60.0, 20.0)           # poro genitale
    return leaf


# ----------------------------------------------------------------------------------------------- disegno
def _liscio(x, a, b):
    s = np.clip((x - a) / (b - a), 0, 1)
    return s * s * (3 - 2 * s)


def _rumore(rng, shape, scale_px, ottave=4):
    """Rumore frattale liscio (somma di griglie casuali interpolate), fra circa -1 e 1."""
    from scipy.ndimage import zoom
    out = np.zeros(shape)
    amp, tot = 1.0, 0.0
    s = scale_px
    for _ in range(ottave):
        g = rng.normal(size=(max(2, int(shape[0] / s) + 3), max(2, int(shape[1] / s) + 3)))
        z = zoom(g, (shape[0] / (g.shape[0] - 2), shape[1] / (g.shape[1] - 2)), order=3)
        out += amp * z[:shape[0], :shape[1]]
        tot += amp
        amp *= 0.5
        s /= 2.0
    return out / tot


def dipingi(leaf, rng, nx=1400, ny=2100):
    """Colore (sRGB) e rilievo del tegumento, in una griglia che copre il contorno in pianta (x, y).
    Restituisce (colore uint8 HxWx3, rilievo float HxW, riquadro (xmin, ymin, xmax, ymax)).

    Dal video (3:43, verme intero su fondo nero; colori misurati sui fotogrammi, sotto la luce del video): centro
    e metà anteriore giallo-ocra (~170, 134, 77), più chiaro davanti (~183, 150, 83); fianchi e metà posteriore
    bruno-ocra più scuri (~122–150, 80–100, 45–60); cono chiaro (~189, 160, 103); utero rosso-bruno (~149, 73, 42)
    con il punto chiaro della ventosa ventrale; una linea bianca netta sulla linea mediana nella metà posteriore;
    strie sottili a ventaglio nella punta posteriore. Il resto (pieghe del margine, archi) è rilievo, non disegno.
    I colori qui sono più saturi di quelli misurati: la diffusione sotto la superficie e la luce li schiariscono."""
    T_VS, T_GP, T_CONE = leaf.t_vs, leaf.t_gp, leaf.t_cone
    W = float(leaf.w(np.linspace(0, 1, 400)).max()) * 1.15
    x0, x1 = -W, W
    y0, y1 = float(leaf.y(0)) - 200.0, float(leaf.y(1)) + 200.0
    X, Y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y1, y0, ny))   # riga 0 = davanti (in alto)
    t = np.clip(leaf.t_of_y(Y), 0, 1)
    w = leaf.w(t)
    u = X / np.maximum(w, 1.0)
    au = np.abs(u)
    n1 = _rumore(rng, X.shape, 260)
    n2 = _rumore(rng, X.shape, 60)
    n3 = _rumore(rng, X.shape, 14, ottave=2)

    chiaro = np.array([232.0, 210.0, 142.0])     # metà anteriore
    centro = np.array([204.0, 174.0, 106.0])
    fianco = np.array([148.0, 104.0, 62.0])
    dietro = np.array([112.0, 76.0, 46.0])
    cono_c = np.array([206.0, 180.0, 126.0])
    rosso = np.array([140.0, 60.0, 38.0])
    rosso_scuro = np.array([100.0, 40.0, 26.0])
    bianco = np.array([236.0, 222.0, 178.0])

    def mix(a, b, f):
        return a * (1 - f[..., None]) + b * f[..., None]

    cono = _liscio(t, T_CONE - 0.01, T_CONE + 0.02)
    ant = _liscio(t + 0.05 * n1, 0.38, 0.72) * (1 - 0.5 * _liscio(au, 0.55, 0.95))
    C = mix(np.broadcast_to(centro, X.shape + (3,)), chiaro, ant)
    lat = _liscio(au + 0.12 * n1, 0.35, 0.8) * (1 - 0.5 * ant)
    C = mix(C, fianco, 0.8 * lat)
    post = _liscio(0.5 - t + 0.06 * n1, 0.0, 0.35)
    C = mix(C, dietro, 0.85 * post)
    C = mix(C, cono_c, cono)
    # le pieghe del margine: creste più chiare, solchi più scuri, fino a dentro i campi laterali (nel video le pieghe
    # si vedono come bande chiare e scure perpendicolari al bordo)
    side = (X < 0).astype(int)
    o0, _ = leaf._onda(t, 0)
    o1, _ = leaf._onda(t, 1)
    dz = np.where(side == 0, o0, o1)
    corpo_m = np.clip((t - 0.015) / 0.05, 0, 1) * np.clip((T_CONE - 0.005 - t) / 0.035, 0, 1)
    bordo = np.clip((au - 0.3) / 0.7, 0, 1) ** 1.3 * corpo_m
    C = C * (1.0 + 0.16 * dz * bordo)[..., None]
    # chiazze morbide (campi delle vitellarie, spessore che cambia)
    C = C * (1.0 + 0.07 * n1 + 0.04 * n2 + 0.015 * n3)[..., None]
    # ventaglio di strie sottili nella punta posteriore (rami dei ciechi)
    yf = float(leaf.y(0.22))
    th = np.arctan2(X, -(Y - yf) + 1e-9)
    strie = (0.5 + 0.5 * np.cos(th * 40.0 + 2.5 * n2 + 1.5 * n1)) ** 3
    peso_f = (1 - _liscio(t, 0.08, 0.2)) * _liscio(t, 0.01, 0.04) * (1 - _liscio(au, 0.8, 0.98))
    C = mix(C, bianco * 0.9, 0.16 * strie * peso_f)
    # linea mediana bianca (canale escretore), netta, con qualche interruzione
    xm = L * 0.0025 * np.sin(2 * np.pi * 2.5 * t + 1.0) + L * 0.002 * n1
    largh = L * (0.0022 + 0.001 * _liscio(t, 0.15, 0.45))
    linea = np.exp(-((X - xm) / largh) ** 2) * _liscio(t, 0.1, 0.17) * (1 - _liscio(t, 0.55, 0.64))
    linea *= np.clip(0.9 + 1.5 * n2, 0.15, 1)
    C = mix(C, bianco, np.clip(0.9 * linea, 0, 1))
    # creste degli archi: appena più chiare (il resto lo fa la luce sul rilievo)
    yv = float(leaf.y(T_VS))
    r = np.hypot(X, (Y - yv) * 1.05) / L
    ang = np.arctan2(-(Y - yv), np.abs(X) + 1e-9)
    archi = np.zeros_like(X)
    for k, (rk, hk) in enumerate(((0.09, 1.0), (0.13, 0.8), (0.175, 0.55))):
        rr = rk * (1 + 0.05 * np.sin(3.0 * ang + k) + 0.025 * np.sin(7.0 * ang + 2.0 * k))
        hh = hk * (0.65 + 0.35 * np.sin(4.0 * ang + 1.7 * k)) * np.clip(0.7 + 1.2 * n2, 0, 1)
        archi += hh * np.exp(-((r - rr) / 0.006) ** 2)
    archi *= np.clip((ang + 0.35) / 0.6, 0, 1) * np.clip((t - 0.5) / 0.1, 0, 1) * np.clip(1 - au / 0.95, 0, 1)
    C = mix(C, bianco, np.clip(0.28 * archi, 0, 0.28))
    # utero: macchia rosso-bruna compatta subito dietro il cono, attorno alla ventosa ventrale, con lobi più scuri
    yu = float(leaf.y(T_VS + 0.012))
    du = np.hypot((X - 0.004 * L) / (0.05 * L), (Y - yu) / (0.042 * L))
    utero = 0.9 * (1 - _liscio(du + 0.25 * n2 + 0.12 * n1, 0.5, 1.1))
    lobi = _liscio(0.2 * n2 / 0.25 + 0.3 * n3 + 0.2 - 0.4 * du, 0.0, 0.5)
    tono = mix(np.broadcast_to(rosso, X.shape + (3,)), rosso_scuro, lobi)
    C = mix(C, tono, utero * (1 - cono))
    # ventosa ventrale: anello chiaro dentro l'utero
    rv = np.hypot(X, Y - yv) / 700.0
    rv2 = np.hypot(X - 0.012 * L, Y - yv + 0.004 * L) / 700.0
    C = mix(C, bianco * 0.95, 0.12 * np.exp(-((rv - 0.45) / 0.2) ** 2) + 0.6 * np.exp(-(rv2 / 0.16) ** 2))
    # ventosa orale in punta al cono e poro genitale
    yo = float(leaf.y(0.982))
    ro = np.hypot(X, Y - yo) / 330.0
    C = mix(C, dietro, 0.3 * np.exp(-((ro - 0.6) / 0.2) ** 2))
    yg = float(leaf.y(T_GP))
    rg = np.hypot(X, Y - yg) / 160.0
    C = mix(C, rosso_scuro, getattr(leaf, 'macchia_poro', 0.35) * np.exp(-(rg / 0.6) ** 2))
    # filo del bordo: sottile e chiaro, la luce lo attraversa
    C = mix(C, chiaro, 0.3 * _liscio(au, 0.88, 1.0) * (1 - cono))
    C = mix(C, bianco, 0.25 * _liscio(au, 0.96, 1.0))

    # rilievo fine: solo chiazze, la linea, il ventaglio e la grana delle spine (le pieghe sono geometria)
    H = 0.06 * n2 + 0.025 * n3 + 0.3 * archi + 0.15 * linea + 0.08 * strie * peso_f + 0.1 * utero * (0.5 + n2)
    H[au > 1.05] = 0.0
    return np.clip(C, 0, 255).astype(np.uint8), H.astype(np.float32), (x0, y0, x1, y1)


def _immagine(nome, arr, colore=True):
    """Immagine di Blender dai dati, impacchettata nel .blend (il file resta autonomo)."""
    from PIL import Image
    fd, p = tempfile.mkstemp(suffix='.png')
    os.close(fd)
    if arr.ndim == 2:
        a = np.clip(arr, 0, 1)
        Image.fromarray((a * 65535).astype(np.uint16)).save(p)
    else:
        Image.fromarray(arr).save(p)
    img = bpy.data.images.load(p)
    img.name = nome
    img.pack()
    img.filepath_raw = '//' + nome + '.png'
    img.colorspace_settings.name = 'sRGB' if colore else 'Non-Color'
    os.remove(p)
    return img


def materiale_corpo(img_c, img_h, box):
    """Tessuto opaco: diffusione sotto la superficie (raggi in µm), colore e rilievo dalle immagini dipinte,
    proiettate dall'alto in coordinate dell'oggetto."""
    m, nt, out = mat._new('adulto · tegumento')
    x0, y0, x1, y1 = box
    mp = nt.nodes.new('ShaderNodeMapping')
    mp.location = (-900, 0)
    mp.inputs['Scale'].default_value = (1.0 / (x1 - x0), 1.0 / (y1 - y0), 1.0)
    mp.inputs['Location'].default_value = (-x0 / (x1 - x0), -y0 / (y1 - y0), 0.0)
    nt.links.new(mat.riposo(nt), mp.inputs['Vector'])      # la trama segue il corpo che si allunga
    tex = []
    for i, img in enumerate((img_c, img_h)):
        n = nt.nodes.new('ShaderNodeTexImage')
        n.location = (-650, 200 - 350 * i)
        n.image = img
        n.extension = 'EXTEND'
        n.interpolation = 'Cubic'
        nt.links.new(mp.outputs['Vector'], n.inputs['Vector'])
        tex.append(n)
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    b.location = (150, 150)
    nt.links.new(tex[0].outputs['Color'], b.inputs['Base Color'])
    mat._set(b, 'Subsurface Weight', 1.0)
    mat._set(b, 'Subsurface Radius', (1.0, 0.82, 0.6))
    mat._set(b, 'Subsurface Scale', 220.0)                 # µm: un adulto vivo lascia passare luce ai margini
    mat._set(b, 'Roughness', 0.6)                           # nel video l'adulto è opaco: nessun riflesso netto
    mat._set(b, 'IOR', 1.4)
    mat._set(b, 'Specular IOR Level', 0.18)
    bump = nt.nodes.new('ShaderNodeBump')
    bump.location = (-200, -300)
    mat._set(bump, 'Strength', 0.6)
    mat._set(bump, 'Distance', 60.0)
    nt.links.new(tex[1].outputs['Color'], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], b.inputs['Normal'])
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    m.diffuse_color = (0.85, 0.7, 0.5, 1.0)
    return m


def build(coll, parent=None, seed=3, materials=None, name='Adulto', spines=True, eggs=True):
    rng = np.random.default_rng(seed)
    leaf = make_leaf(seed)
    root = core.empty(name, coll, parent=parent, size=2000)
    V, F = leaf.mesh(nu=820, nv=360)
    C, H, box = dipingi(leaf, rng)
    M = materials or make_materials()
    corpo = materiale_corpo(_immagine('adulto · colore', C), _immagine('adulto · rilievo', H, colore=False), box)
    core.mesh_object('adulto · corpo', V, F, coll, parent=root, material=corpo, riposo=True)

    if spines:
        # spine del tegumento: invisibili da lontano, brillano da vicino (nel video a 0:41–0:51)
        sV, sF = spine_mesh(50.0, 38.0, points=12)
        tmpl = core.mesh_object('forma · spina a più punte', sV, sF, coll, smooth=False, material=M['spine'])
        tmpl.location = (-30000, -2000, 0)
        tmpl.hide_render = True
        rings = [(t, 240) for t in np.linspace(T_GP - 0.005, 0.975, 30)]
        p, rot, scl, ph, _ = spine_points(leaf, rng, rings=rings, scattered=24000, scatter_t=(0.02, T_GP),
                                          scatter_density=lambda t, ph: 0.25 + 0.75 * t ** 1.5,
                                          avoid=[(s[0], s[1], s[2] * 0.6) for s in leaf.suckers], tilt=0.5,
                                          size=(0.7, 1.05), ring_jitter=0.0016)
        pc = core.point_cloud('adulto · spine', coll, p, parent=root, rot=rot, scl=scl, ph=ph)
        gn.add_instancer(pc, tmpl)
    root['lunghezza_um'] = L
    gp = leaf.surface(np.array(T_GP), np.array(-np.pi / 2))
    root['poro_genitale'] = [float(gp[0]), float(gp[1]), float(gp[2])]
    return root, leaf


def make_materials():
    return {
        'spine': mat.translucent('adulto · spine', color=(0.95, 0.92, 0.84), scatter=0.07, roughness=0.3,
                                 gloss=0.8),
    }
