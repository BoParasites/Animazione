"""Adulto (fegato, dotti biliari), modellato sulle riprese dal vivo del video di riferimento (Bennett & Barlow
2021, 0:17–0:23 e 3:33–3:49): verme vivo su fondo nero, illuminato dall'alto.

Dal video: tessuto opaco, color crema-giallo davanti e rosato-bruno dietro; foglia larga (lunghezza/larghezza
~1,5 nell'animale vivo e contratto, misurata sulla sagoma a 3:43), larghezza massima a circa un terzo dalla
testa; cono cefalico corto e chiaro, "spalle" arrotondate; margini sottili e increspati, con solchi radiali fitti;
una macchia rosso-bruna irregolare alla base del cono, attorno alla ventosa ventrale (l'utero pieno di uova); archi
chiari concentrici attorno alla ventosa ventrale; una linea bianca sulla linea mediana nella metà posteriore;
strie sottili che vanno dal centro verso i margini e indietro (rami dei ciechi, vitellarie). Gli organi interni non
si vedono come oggetti: un adulto vivo non è trasparente.
Dai manuali: 20–30 × 8–13 mm, spessore ~1–1,5 mm; ventosa orale all'apice del cono, ventrale alla sua base;
tegumento coperto di spine (Bennett 1975, J Parasitol 61:892), che nel video brillano da vicino (0:41–0:51).

Stime mie: lunghezza 22 mm (con il rapporto 1,66, un po' meno largo dell'animale contratto del video), spessori,
ampiezza e numero delle increspature, colori (presi a occhio dal video, sotto la sua luce), disegno delle strie.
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
LUCI = {'back': 2.6, 'front': 3.2}       # verme opaco: luce dall'alto come nel video, controluce debole

# semilarghezza / L misurata sulla sagoma del video (3:43), dal fondo (t = 0) alla punta del cono (t = 1), poi
# ristretta del 10 % (vedi sopra) e con il cono reso un po' più lungo, come appare negli altri fotogrammi
_PROFILO = [(0.0, 0.0), (0.008, 0.03), (0.025, 0.069), (0.05, 0.089), (0.075, 0.114), (0.1, 0.141),
            (0.125, 0.156), (0.15, 0.163), (0.175, 0.176), (0.2, 0.188), (0.25, 0.205), (0.3, 0.238),
            (0.35, 0.259), (0.4, 0.274), (0.45, 0.281), (0.5, 0.297), (0.55, 0.312), (0.6, 0.324), (0.65, 0.331),
            (0.69, 0.335), (0.74, 0.322), (0.78, 0.298), (0.82, 0.258), (0.85, 0.215), (0.87, 0.178),
            (0.885, 0.14), (0.895, 0.105), (0.902, 0.07), (0.91, 0.055), (0.95, 0.046), (0.975, 0.038), (0.99, 0.027),
            (0.997, 0.014), (1.0, 0.0)]
_SPESSORE = [(0.0, 0.0), (0.01, 0.012), (0.06, 0.03), (0.25, 0.048), (0.5, 0.058), (0.7, 0.064), (0.8, 0.066),
             (0.86, 0.06), (0.9, 0.048), (0.95, 0.036), (0.985, 0.028), (0.997, 0.016), (1.0, 0.0)]


class RuffledLeaf(Leaf):
    """Foglia con il margine increspato: onde verticali che crescono verso il bordo e un leggero festone del
    contorno, diverse sui due lati."""

    def __init__(self, *a, waves=11, amp=0.009, scallop=0.03, seed=0, **k):
        super().__init__(*a, **k)
        rng = np.random.default_rng(seed)
        self.waves = waves
        self.amp = amp
        self.scallop = scallop
        self.ph = rng.uniform(0, 2 * np.pi, (2, 3))
        self.jit = rng.uniform(0.8, 1.25, (2, 3))

    def _onda(self, t, side, k):
        ph, jt = self.ph[side], self.jit[side]
        n = self.waves
        return (np.sin(2 * np.pi * n * jt[0] * t + ph[0]) * 0.65 +
                np.sin(2 * np.pi * n * 1.9 * jt[1] * t + ph[1]) * 0.25 +
                np.sin(2 * np.pi * n * 0.45 * jt[2] * t + ph[2]) * 0.35) * k

    def surface(self, t, phi):
        P = super().surface(t, phi)
        t = np.asarray(t, dtype=np.float64)
        c = np.cos(np.asarray(phi, dtype=np.float64))
        side = (c < 0).astype(int)
        u = np.abs(c)
        # solo sul corpo, non sul cono né sulla punta posteriore
        body = np.clip((t - 0.02) / 0.06, 0, 1) * np.clip((T_CONE - 0.01 - t) / 0.04, 0, 1)
        edge = np.clip((u - 0.55) / 0.45, 0, 1) ** 2
        dz = np.where(side == 0, self._onda(t, 0, 1.0), self._onda(t, 1, 1.0))
        P = P.copy()
        P[..., 2] += self.amp * self.L * dz * edge * body
        sc = np.where(side == 0, np.sin(2 * np.pi * self.waves * 0.8 * self.jit[0, 1] * t + self.ph[0, 1]),
                      np.sin(2 * np.pi * self.waves * 0.8 * self.jit[1, 1] * t + self.ph[1, 1]))
        P[..., 0] *= 1.0 + self.scallop * sc * edge * body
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
    Restituisce (colore uint8 HxWx3, rilievo float HxW, riquadro (xmin, ymin, xmax, ymax))."""
    W = float(leaf.w(np.linspace(0, 1, 400)).max()) * 1.1
    x0, x1 = -W, W
    y0, y1 = float(leaf.y(0)) - 200.0, float(leaf.y(1)) + 200.0
    X, Y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y1, y0, ny))   # riga 0 = davanti (in alto)
    t = np.clip(leaf.t_of_y(Y), 0, 1)
    w = leaf.w(t)
    u = X / w
    au = np.abs(u)
    n1 = _rumore(rng, X.shape, 220)
    n2 = _rumore(rng, X.shape, 40)
    n3 = _rumore(rng, X.shape, 12, ottave=2)

    crema = np.array([232.0, 206.0, 136.0])
    giallo = np.array([222.0, 188.0, 118.0])
    rosato = np.array([176.0, 126.0, 88.0])
    bruno = np.array([128.0, 78.0, 52.0])
    bianco = np.array([246.0, 232.0, 196.0])
    rosso = np.array([186.0, 74.0, 38.0])

    def mix(a, b, f):
        return a * (1 - f[..., None]) + b * f[..., None]

    # fondo: crema davanti, più giallo al centro, rosato-bruno dietro
    C = mix(np.broadcast_to(crema, X.shape + (3,)), giallo, np.clip(0.45 + 0.35 * n1, 0, 1) * np.clip(1 - au, 0, 1) ** 0.5)
    dietro = _liscio(0.56 - t + 0.08 * n1, 0.0, 0.3)
    C = mix(C, rosato, 0.5 * dietro)
    # strie dei rami laterali: dal centro verso il margine e indietro, fitte dietro
    fase = (t + 0.3 * au ** 1.1) * 24.0 + 1.2 * n1 + 0.15 * n2
    stria = (0.5 + 0.5 * np.cos(2 * np.pi * fase)) ** 2
    peso_strie = _liscio(0.86 - t, 0.0, 0.25) * _liscio(au, 0.12, 0.45) * (0.55 + 0.45 * dietro)
    C = mix(C, bruno, 0.34 * stria * peso_strie)
    # chiazze fini (follicoli, granuli)
    C = C * (1.0 + 0.10 * n1 + 0.08 * n2 + 0.02 * n3)[..., None]
    # spalle e cono più chiari
    spalle = _liscio(t, 0.8, 0.9) * _liscio(au, 0.25, 0.7)
    C = mix(C, crema * 1.03, 0.5 * spalle)
    cono = _liscio(t, T_CONE - 0.01, T_CONE + 0.02)
    C = mix(C, bianco * 0.97, 0.55 * cono)
    # archi concentrici attorno alla ventosa ventrale, dalla parte posteriore
    yv = float(leaf.y(T_VS))
    r = np.hypot(X, (Y - yv) * 1.05) / L
    ang = np.arctan2(-(Y - yv), np.abs(X) + 1e-9)          # 0 di lato, pi/2 dietro
    archi = np.zeros_like(X)
    for k, rk in enumerate((0.07, 0.105, 0.15)):
        rr = rk * (1 + 0.06 * n1)
        archi += np.exp(-((r - rr) / 0.006) ** 2) * (0.8 - 0.2 * k) * np.clip(0.6 + n1 * 1.5 + 0.3 * k, 0, 1)
    archi *= _liscio(ang, 0.1, 0.8) * (1 - _liscio(t, 0.9, 0.95))
    C = mix(C, bianco, np.clip(0.6 * archi, 0, 0.6))
    # linea bianca mediana (canale escretore) nella metà posteriore
    xm = L * 0.004 * np.sin(2 * np.pi * 3.0 * t) + L * 0.003 * n1
    largh = L * (0.0042 + 0.002 * _liscio(t, 0.15, 0.5))
    linea = np.exp(-((X - xm) / largh) ** 2) * _liscio(t, 0.1, 0.2) * (1 - _liscio(t, 0.5, 0.62))
    linea *= np.clip(0.95 + 0.9 * n2, 0, 1)
    C = mix(C, bianco, np.clip(linea, 0, 1))
    # utero: massa rosso-bruna irregolare attorno e davanti alla ventosa ventrale, con un lobo verso il cono
    yu = float(leaf.y(T_VS + 0.012))
    du = np.hypot((X - 0.008 * L) / (0.075 * L), (Y - yu) / (0.06 * L))
    du2 = np.hypot((X + 0.012 * L) / (0.025 * L), (Y - float(leaf.y(0.875))) / (0.022 * L))
    utero = np.clip(1.3 - du + 0.25 * n2 + 0.3 * n1, 0, 1) ** 1.2
    utero = np.maximum(utero, 0.8 * np.clip(1.15 - du2 + 0.4 * n2, 0, 1) ** 1.5)
    tono = mix(np.broadcast_to(rosso, X.shape + (3,)), bruno, np.clip(0.15 + 0.6 * n1 + 0.3 * n2, 0, 0.5))
    C = mix(C, tono, np.clip(1.2 * utero, 0, 1))
    # ventosa ventrale: anello chiaro con centro più scuro
    rv = np.hypot(X, Y - yv) / 700.0
    C = mix(C, bianco, 0.12 * np.exp(-((rv - 0.72) / 0.22) ** 2))
    C = mix(C, bruno * 0.6, 0.35 * np.exp(-(rv / 0.3) ** 2))
    # puntini scuri radi
    pt = (n3 > 0.95).astype(float) * _liscio(0.85 - t, 0.0, 0.3)
    
    # margine sottile: un po' più grigio e scuro (si vede il nero dietro, ma solo in parte)
    C = mix(C, np.array([128.0, 98.0, 66.0]), 0.68 * _liscio(au, 0.78, 1.0) * (0.8 + 0.4 * np.clip(n1 + 0.5, 0, 1)))

    # rilievo: solchi radiali al margine, archi, rugosità fine
    solchi = (0.5 + 0.5 * np.cos(2 * np.pi * (t * 75.0 + 2.5 * n1 + 0.6 * n2))) ** 2 * _liscio(au, 0.75, 0.98) \
        * (1 - cono)
    H = 0.04 * solchi * _liscio(au, 0.9, 1.0) + 0.35 * archi + 0.25 * linea + 0.10 * n2 + 0.08 * n3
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
    mat._set(b, 'Subsurface Radius', (1.0, 0.78, 0.5))
    mat._set(b, 'Subsurface Scale', 160.0)                 # µm: un adulto vivo lascia passare luce ai margini
    mat._set(b, 'Roughness', 0.66)                          # nel video l'adulto è opaco: nessun riflesso netto
    mat._set(b, 'IOR', 1.4)
    mat._set(b, 'Specular IOR Level', 0.25)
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
    V, F = leaf.mesh(nu=560, nv=360)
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
