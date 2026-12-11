"""Scena animata del ciclo vitale di Fasciola hepatica: 72 s a 24 fotogrammi al secondo, fondo nero, camera che
gira lentamente attorno all'organismo, che resta al centro e diventa lo stadio successivo (l'uovo, la sporocisti,
la redia e la cisti restano indietro). Niente scritte.

Si costruisce sui file di modelli/ (prima eseguire costruisci_modelli.py): gli oggetti della scena sono copie locali
che si possono animare, mentre mesh, materiali e nodi restano collegati ai file della libreria con percorsi
relativi. Il file della scena resta piccolo, ma va tenuto accanto alla cartella modelli/.

Uso:
    blender -b -P anima_ciclo.py -- [--anteprima 640x360] [--campioni 16]
Salva fasciola_ciclo.blend. Per il film: aprire il file in Blender e fare Render > Render Animation (i fotogrammi
vanno in fotogrammi/), oppure  blender -b fasciola_ciclo.blend -a

Regia (tempi in secondi, gli stessi della bozza da 72 s):
  0–6     uovo: dalle cellule vitelline al miracidio formato
  6–8     si apre l'opercolo, il miracidio esce e lascia indietro l'uovo
  8–14    il miracidio nuota ruotando sul suo asse
  14–18   perde le placche ciliate e diventa sporocisti
  18–22   la sporocisti cresce; dentro maturano le redie
  22–26   una redia esce dalla parete, la sporocisti resta indietro
  26–28   la redia cresce (circa 2 mm): dentro, cercarie ed embrioni
  28–32   una cercaria esce dal poro di nascita
  32–37   la cercaria nuota battendo la coda
  37–42   perde la coda, si arrotonda e si chiude nella cisti (metacercaria)
  42–49   la parete esterna si consuma, la giovane esce dal tappo ventrale; la cisti resta indietro
  49–61   la giovane cresce fino all'adulto (25 mm): la camera si allontana
  61–63   l'adulto intero
  63–67   la camera scende sul poro genitale, da cui escono le uova
  67–72   la camera segue un uovo, l'adulto resta indietro: il film ricomincia
"""
import math
import os
import sys

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, QUI)

import bpy  # noqa: E402
import numpy as np  # noqa: E402
import addon_utils  # noqa: E402
from mathutils import Matrix, Quaternion, Vector  # noqa: E402

from fb import controlli, gn, rig  # noqa: E402
from fb.moto import integrale, rumore  # noqa: E402
from fb.stadi import cercaria as m_ce, redia as m_re  # noqa: E402

FPS = 24
T_TOTAL = 72.0
NF = int(round(T_TOTAL * FPS))
TURNS = 2
FILE = os.path.join(QUI, 'fasciola_ciclo.blend')

TL = dict(
    egg_dev0=0.6, egg_dev1=5.2,
    cap0=6.15, cap1=6.6,
    exit0=6.3, exit1=8.2,
    shed0=14.65, shed1=16.6,
    spor0=16.3, spor1=17.9, sg2=21.8,
    rx0=21.9, rx1=24.3, rc1=25.6, rg1=28.3, rv0=33.2, rv1=34.6,
    cx0=28.4, cx1=30.7, cc1=31.9, sw1=37.3,
    td0=37.65, td1=39.75, ct0=37.9, ct1=40.1, cy0=38.8, cy1=41.5,
    dig0=44.0, ex0=45.8, ex1=48.8, jc1=50.2,
    gr0=52.7, gr3=60.7, mu0=53.4, mu1=57.6, xf0=57.0, xf1=59.8,
    eg0=63.1, eg1=66.8,
    dive0=63.0, dive1=66.5, trk1=69.5, lp0=67.0,
)

# ampiezza dell'inquadratura (µm al centro della scena), interpolata in scala logaritmica
W_KEYS = [(0.0, 250.0), (6.2, 250.0), (7.6, 380.0), (9.6, 265.0), (TL['spor1'], 265.0), (TL['sg2'], 600.0), (TL['rx0'], 600.0), (TL['rx1'], 640.0),
          (TL['rc1'], 330.0), (TL['rg1'], 4900.0), (TL['cx0'], 4900.0), (29.6, 2600.0), (TL['cx1'], 2400.0),
          (TL['cc1'], 2100.0), (34.5, 1500.0), (TL['sw1'], 1500.0),
          (TL['ct1'], 700.0), (TL['cy1'], 520.0), (TL['ex0'], 520.0), (TL['ex1'], 680.0), (TL['jc1'], 580.0),
          (TL['gr0'], 580.0), (TL['gr3'], 46000.0), (TL['dive0'], 46000.0), (TL['dive1'], 5500.0), (71.0, 250.0),
          (T_TOTAL, 250.0)]

# luci (energia dei soli): controluce totale e luce frontale; gli stadi opachi vogliono luce dal davanti
LUCE_DIETRO = [(0.0, 4.0), (TL['cx1'], 4.0), (TL['cc1'], 3.0), (TL['dig0'], 3.0), (TL['ex0'], 4.0), (TL['gr0'], 4.0),
               (TL['xf0'], 4.0), (TL['xf1'], 1.1), (TL['dive1'], 1.1), (70.0, 4.0), (T_TOTAL, 4.0)]
LUCE_DAVANTI = [(0.0, 0.35), (TL['cx1'], 0.35), (TL['cc1'], 2.2), (TL['dig0'], 2.2), (TL['ex0'], 0.6),
                (TL['gr0'], 0.6), (TL['xf0'], 0.6), (TL['xf1'], 1.45), (TL['dive1'], 1.45), (70.0, 0.35), (T_TOTAL, 0.35)]
# luce radente (sole agganciato alla camera, vedi rig.luce_radente): solo sull'adulto, ne mostra le pieghe
LUCE_RADENTE = [(0.0, 0.0), (TL['xf0'], 0.0), (TL['xf1'], 1.35), (TL['dive1'], 1.35), (70.0, 0.0), (T_TOTAL, 0.0)]
# profondità di campo: raggio dell'apertura in frazioni della larghezza inquadrata (vedi anima_stadi.fuoco);
# più piccolo per gli stadi opachi e grandi, che altrimenti sarebbero quasi tutti sfocati
APERTURA = [(0.0, 0.045), (TL['cx1'], 0.045), (TL['cc1'], 0.026), (TL['ex0'], 0.026), (TL['jc1'], 0.04),
            (TL['gr0'], 0.04), (TL['xf0'], 0.04), (TL['xf1'], 0.026), (TL['dive0'], 0.026), (TL['dive1'], 0.03), (70.0, 0.045),
            (T_TOTAL, 0.045)]

# elevazione della camera (radianti sopra l'orizzonte): più alta per i vermi piatti, che dall'alto mostrano la
# forma a foglia; nella discesa passa sotto l'adulto per vedere la faccia ventrale e il poro genitale, poi torna
# al valore iniziale per chiudere l'anello
EL_KEYS = [(0.0, 0.45), (12.0, 0.45), (20.0, 0.55), (31.0, 0.55), (34.0, 0.70), (42.0, 0.75), (49.0, 0.85),
           (56.0, 1.0), (TL['dive0'], 1.0), (TL['dive1'], 0.75), (68.5, 0.6), (71.3, 0.45), (T_TOTAL, 0.45)]

# rotazione comune degli organismi: asse anteriore (+Y del modello) lungo +X del mondo, dorso (+Z) in su, come un
# esemplare adagiato su un piatto girevole; la camera gira attorno all'asse Z e li guarda dall'alto di 23-34°, così
# i vermi piatti (giovane, adulto) non si vedono mai di taglio
RM = Matrix(((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))

# camera: due giri in 72 s, con velocità che varia dolcemente (fra circa 4 e 16 gradi al secondo) perché nei momenti
# principali (cercaria che nuota, giovane, adulto) l'organismo si veda di fianco e non di testa; angolo e
# variazione scelti cercando il massimo di |sin(azimut)| in quei momenti
CAM_AZ0, CAM_A, CAM_PSI = 4.19, 1.2, 4.54


# ----------------------------------------------------------------------------------------------- utilità
def sstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ramp(t, a, b):
    return sstep((t - a) / (b - a))


def lerp(a, b, w):
    return a + (b - a) * w


def logkeys(keys, t):
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            w = ramp(t, t0, t1)
            return math.exp(lerp(math.log(v0), math.log(v1), w))
    return keys[-1][1]


def fade(t, keys):
    """keys = [(t, valore), ...]: valore a gradini raccordati (smoothstep) fra le chiavi."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            return lerp(v0, v1, ramp(t, t0, t1))
    return keys[-1][1]


def mat(R=None, t=(0, 0, 0), s=1.0):
    M = Matrix.Translation(Vector(t))
    if R is not None:
        M = M @ (R.to_4x4() if len(R) == 3 else R)
    if isinstance(s, (int, float)):
        return M @ Matrix.Scale(float(s), 4)
    return M @ Matrix.Diagonal((s[0], s[1], s[2], 1.0))


def rot(axis, ang):
    return Matrix.Rotation(ang, 3, Vector(axis))


def frame_from(y, zhint):
    y = Vector(y).normalized()
    z = Vector(zhint) - Vector(zhint).dot(y) * y
    if z.length < 1e-6:
        z = Vector((0, 0, 1)) - y.z * y
    z.normalize()
    x = y.cross(z)
    return Matrix((x, y, z)).transposed()


def catmull(P, u):
    """Punto su una spline di Catmull-Rom per i punti P (lista di Vector), u in [0, 1]."""
    n = len(P) - 1
    x = min(max(u, 0.0), 1.0) * n
    i = min(int(x), n - 1)
    f = x - i
    p0 = P[max(i - 1, 0)]
    p1, p2 = P[i], P[i + 1]
    p3 = P[min(i + 2, n)]
    return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f +
                  (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)


def curve_di(act):
    fcs = []
    for l in getattr(act, 'layers', ()):
        for st in l.strips:
            for cb in st.channelbags:
                fcs.extend(cb.fcurves)
    if not fcs and hasattr(act, 'fcurves'):
        fcs = list(act.fcurves)
    return fcs


def tutto_lineare():
    """Interpolazione lineare per tutte le chiavi: la riduzione delle chiavi la presuppone (la preferenza
    'keyframe_new_interpolation_type' non vale per keyframe_insert chiamato da uno script)."""
    for act in bpy.data.actions:
        for fc in curve_di(act):
            for k in fc.keyframe_points:
                k.interpolation = 'LINEAR'


# ----------------------------------------------------------------------------------------------- caricamento
def carica(nome_file, titolo, coll, togli=()):
    """Collega la collezione del modello e ne fa copie locali degli oggetti (dati collegati). Restituisce un
    dizionario nome dell'oggetto nella libreria -> oggetto locale."""
    path = os.path.join(QUI, 'modelli', nome_file + '.blend')
    with bpy.data.libraries.load(path, link=True, relative=True) as (src, dst):
        dst.collections = [titolo + ' · modello']
    lc = dst.collections[0]

    def depth(o):
        d, p = 0, o.parent
        while p is not None:
            d, p = d + 1, p.parent
        return d

    obs = sorted(lc.all_objects, key=depth)
    mappa = {}
    for ob in obs:
        if any(s in ob.name for s in togli):
            continue
        if ob.parent is not None and ob.parent.name not in mappa:
            continue
        new = bpy.data.objects.new(ob.name, ob.data)
        coll.objects.link(new)
        if ob.type == 'EMPTY':
            new.empty_display_type = ob.empty_display_type
            new.empty_display_size = ob.empty_display_size
        if ob.parent is not None:
            new.parent = mappa[ob.parent.name]
            new.matrix_parent_inverse = ob.matrix_parent_inverse.copy()
        new.matrix_basis = ob.matrix_basis.copy()
        new.hide_render = ob.hide_render
        new.hide_viewport = ob.hide_viewport
        new.color = ob.color
        for a in ('visible_camera', 'visible_shadow', 'visible_diffuse', 'visible_glossy',
                  'visible_transmission', 'visible_volume_scatter'):
            setattr(new, a, getattr(ob, a))
        for k in ob.keys():
            new[k] = ob[k]
        mappa[ob.name] = new
    for ob in obs:
        new = mappa.get(ob.name)
        if new is None:
            continue
        for m in ob.modifiers:
            m2 = new.modifiers.new(m.name, m.type)
            if m.type == 'NODES':
                m2.node_group = m.node_group
                for it in m.node_group.interface.items_tree:
                    if getattr(it, 'in_out', None) != 'INPUT' or it.socket_type == 'NodeSocketGeometry':
                        continue
                    try:
                        v = gn.get_input(m, it.name)
                        if isinstance(v, bpy.types.Object) and v.name in mappa:
                            v = mappa[v.name]
                        gn.set_input(m2, it.name, v)
                    except Exception:
                        pass
            else:
                for p in m.bl_rna.properties:
                    if p.is_readonly or p.identifier in {'name', 'type'}:
                        continue
                    try:
                        setattr(m2, p.identifier, getattr(m, p.identifier))
                    except Exception:
                        pass
    return mappa


def radice(mappa):
    return [o for o in mappa.values() if o.parent is None and o.type == 'EMPTY'][0]


def sel(mappa, *chiavi, escludi=()):
    return [o for n, o in mappa.items() if o.type != 'EMPTY' and any(k in n for k in chiavi)
            and not any(e in n for e in escludi)]


def tutti(mappa):
    return [o for o in mappa.values() if o.type != 'EMPTY']


def sotto(ob):
    return [o for o in ob.children_recursive if o.type != 'EMPTY']


def relativa(ob, antenato):
    """Matrice che porta le coordinate di ob in quelle di antenato (catena dei genitori, pose correnti)."""
    M = Matrix.Identity(4)
    o = ob
    while o is not None and o != antenato:
        M = o.matrix_parent_inverse @ o.matrix_basis @ M if o.parent is not None else o.matrix_basis @ M
        o = o.parent
    return M


def colpi(ob, origine, direzione, lontano=5000.0):
    """Distanze (lungo direzione, da origine) a cui il raggio attraversa la mesh di ob (coordinate di ob)."""
    from mathutils.bvhtree import BVHTree
    bvh = BVHTree.FromPolygons([v.co.copy() for v in ob.data.vertices], [tuple(p.vertices) for p in ob.data.polygons])
    d = Vector(direzione).normalized()
    p = Vector(origine)
    fatto, out = 0.0, []
    while True:
        h = bvh.ray_cast(p, d, lontano)
        if h[0] is None:
            return out
        fatto += h[3]
        out.append(fatto)
        p = h[0] + d * 0.05
        fatto += 0.05


def profilo_radiale(obs, antenato, passo=2.0):
    """Per un corpo allungato lungo Y (coordinate di antenato): raggio massimo sqrt(x² + z²) per fette di Y.
    Restituisce (y0, passo, raggi)."""
    P = []
    for ob in obs:
        if ob.type != 'MESH':
            continue
        M = np.array(relativa(ob, antenato))
        V = np.empty(len(ob.data.vertices) * 3)
        ob.data.vertices.foreach_get('co', V)
        V = V.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        P.append(V)
    P = np.concatenate(P)
    y0 = P[:, 1].min()
    k = ((P[:, 1] - y0) / passo).astype(int)
    rr = np.zeros(k.max() + 1)
    np.maximum.at(rr, k, np.hypot(P[:, 0], P[:, 2]))
    return y0, passo, rr


def raggio_del_poro(prof, y_al_poro, mezza, margine, rilascio=0.5, t0=0.0, t1=T_TOTAL):
    """Raggio del poro nel tempo: la sezione più larga del corpo che sta attraversando la parete (y del corpo fra
    y_al_poro(t) ± mezza), più un margine; quando il corpo è passato il poro si richiude in ~rilascio s."""
    y0, passo, rr = prof
    ts = np.arange(t0, t1 + 1e-9, 1.0 / 96.0)
    R_ = np.zeros(len(ts))
    for i, tt in enumerate(ts):
        yc = y_al_poro(tt)
        a = int(math.floor((yc - mezza - y0) / passo))
        b = int(math.ceil((yc + mezza - y0) / passo))
        a, b = max(a, 0), min(b, len(rr) - 1)
        r = rr[a:b + 1].max() + margine if b >= a else 0.0
        R_[i] = r if i == 0 else max(r, R_[i - 1] * math.exp(-(1.0 / 96.0) / rilascio))
    return lambda tt: float(np.interp(tt, ts, R_))


def muta_in_sporocisti(S, E, mir, B_mir, M_S):
    """Il miracidio, perse le placche ciliate, diventa la sporocisti: chiave di forma 'miracidio' su parete, cavità
    e resti delle macchie oculari, che nel momento del cambio (TL['spor0']) hanno la forma e il posto del corpo del
    miracidio e poi si gonfiano nel sacco (fino a TL['spor1'] + 1,4 s).

    Corrispondenza fra le due superfici: stessa frazione s della lunghezza e stesso angolo attorno all'asse (le due
    forme sono allungate lungo lo stesso asse, Y del modello); la distanza dall'asse si scala con il rapporto fra il
    raggio del miracidio e quello della parete in quel punto (raggi misurati lanciando raggi dall'esterno verso
    l'asse, su una griglia 120 × 96), così lo spessore della parete e la cavità restano proporzionati."""
    from mathutils.bvhtree import BVHTree
    from scipy.interpolate import RegularGridInterpolator
    from fb.stadi import sporocisti as m_sp

    def mondo(ob, M_radice, sost=None):
        """Matrice nel mondo di ob con la radice della gerarchia a M_radice (e sost = {oggetto: matrix_basis})."""
        if ob.parent is None:
            return M_radice
        B = (sost or {}).get(ob, ob.matrix_basis)
        return mondo(ob.parent, M_radice, sost) @ ob.matrix_parent_inverse @ B

    def vertici(ob):
        V = np.empty(len(ob.data.vertices) * 3)
        ob.data.vertices.foreach_get('co', V)
        return V.reshape(-1, 3)

    def poligoni(ob):
        return [tuple(p.vertices) for p in ob.data.polygons]
    corpo = E['miracidio · corpo']
    radice_m = mir
    while radice_m.parent is not None:
        radice_m = radice_m.parent
    parete = S['sporocisti · parete']
    M_par = mondo(parete, M_S)
    T_ = np.array(M_par.inverted() @ mondo(corpo, radice_m.matrix_basis, {mir: B_mir}))
    Vm = vertici(corpo) @ T_[:3, :3].T + T_[:3, 3]       # il miracidio nel sistema della parete
    cx, cz = 0.5 * (Vm[:, 0].min() + Vm[:, 0].max()), 0.5 * (Vm[:, 2].min() + Vm[:, 2].max())
    y0m, y1m = Vm[:, 1].min(), Vm[:, 1].max()
    Lp = m_sp.L
    bvh_m = BVHTree.FromPolygons([tuple(v) for v in Vm], poligoni(corpo))
    Vp = vertici(parete)
    bvh_p = BVHTree.FromPolygons([tuple(v) for v in Vp], poligoni(parete))
    sg = np.linspace(0.0, 1.0, 120)
    fg = np.linspace(-math.pi, math.pi, 97)

    def raggi(bvh, asse):
        R_ = np.zeros((len(sg), len(fg)))
        for i, s in enumerate(sg):
            a = asse(s)
            for j, f in enumerate(fg):
                d = Vector((math.cos(f), 0.0, math.sin(f)))
                hit = bvh.ray_cast(a + 400.0 * d, -d)
                R_[i, j] = max(400.0 - hit[3], 0.5) if hit[0] is not None else 0.5
        return RegularGridInterpolator((sg, fg), R_)
    r_par = raggi(bvh_p, lambda s: Vector(m_sp.axis_point(min(max(s, 0.01), 0.99))))
    r_mir = raggi(bvh_m, lambda s: Vector((cx, y0m + min(max(s, 0.01), 0.99) * (y1m - y0m), cz)))
    for nome, ob in S.items():
        if ob.type != 'MESH' or not any(k in nome for k in ('parete', 'cavità', 'macchie oculari')):
            continue
        T2 = np.array(M_par.inverted() @ mondo(ob, M_S))
        V = vertici(ob) @ T2[:3, :3].T + T2[:3, 3]       # nel sistema della parete
        s = np.clip((V[:, 1] + Lp / 2) / Lp, 0.0, 1.0)
        A = m_sp.axis_point(s)
        dx, dz = V[:, 0] - A[:, 0], V[:, 2] - A[:, 2]
        f = np.arctan2(dz, dx)
        k = np.clip(r_mir(np.stack([s, f], -1)) / np.maximum(r_par(np.stack([s, f], -1)), 0.5), 0.15, 3.0)
        W = np.stack([cx + dx * k, y0m + s * (y1m - y0m), cz + dz * k], -1)
        iT2 = np.linalg.inv(T2)
        W = W @ iT2[:3, :3].T + iT2[:3, 3]                # di nuovo nel sistema dell'oggetto
        ob.data = ob.data.copy()
        ob.shape_key_add(name='Basis', from_mix=False)
        kb = ob.shape_key_add(name='miracidio', from_mix=False)
        kb.data.foreach_set('co', W.astype(np.float32).ravel())
        for tt, v in ((TL['spor0'], 1.0), (TL['spor1'] + 1.4, 0.0)):
            kb.value = v
            kb.keyframe_insert('value', frame=int(round(tt * FPS)) + 1)


def muta_in_adulto(G, L_G, L_A):
    """La giovane cresce cambiando forma: chiave di forma 'adulta' sul corpo, dall'intestino e dai granuli.

    Il corpo della giovane e quello dell'adulto sono la stessa superficie parametrica (t lungo il corpo, phi
    attorno alla sezione, verme.Leaf): con la stessa griglia (220×144) il vertice i è lo stesso punto (t, phi)
    nei due vermi, e la chiave porta ogni punto dove sta nell'adulto, scalato alla lunghezza della giovane. Il
    corpo si allarga dietro, fa le spalle e il cono, si appiattisce e piega il margine. Intestino e granuli,
    dentro, seguono la stessa deformazione (larghezza e spessore della sezione alla stessa t); i granuli si
    spostano senza deformarsi. La chiave va da 0 a 1 fra TL['mu0'] e TL['mu1']."""
    from fb.stadi import adulto as m_ad, giovane as m_gi
    lg = m_gi.make_leaf()
    la = m_ad.make_leaf(3)                 # stesso seme di modelli/09_adulto (costruisci_modelli)
    s = L_G / L_A

    def campo(P):
        t = np.clip(lg.t_of_y(P[:, 1]), 0.003, 0.997)
        sx = np.clip(s * la.w(t) / lg.w(t), 0.3, 4.0)
        sz = np.clip(s * la.T(t) / lg.T(t), 0.2, 3.0)
        return np.stack([P[:, 0] * sx, P[:, 1], P[:, 2] * sz], -1)

    def chiave(ob, V):
        ob.data = ob.data.copy()               # i dati collegati dalla libreria non prendono chiavi di forma
        ob.shape_key_add(name='Basis', from_mix=False)
        kb = ob.shape_key_add(name='adulta', from_mix=False)
        kb.data.foreach_set('co', np.ascontiguousarray(V, dtype=np.float32).ravel())
        for t, v in ((TL['mu0'], 0.0), (TL['mu1'], 1.0)):
            kb.value = v
            kb.keyframe_insert('value', frame=int(round(t * FPS)) + 1)

    def vertici(ob):
        V = np.empty(len(ob.data.vertices) * 3, dtype=np.float64)
        ob.data.vertices.foreach_get('co', V)
        return V.reshape(-1, 3)

    for nome, ob in G.items():
        if ob.type != 'MESH':
            continue
        if 'corpo' in nome:
            V, _ = la.mesh(nu=220, nv=144)
            assert len(V) == len(ob.data.vertices), 'la griglia del corpo della giovane è cambiata'
            # appena dentro il contorno dell'adulto (3 % in larghezza e spessore): quando l'adulto compare sopra
            # di lei il bordo più scuro della giovane non deve sporgere
            chiave(ob, V * s * np.array([0.97, 0.985, 0.97]))
        elif 'intestino' in nome:
            chiave(ob, campo(vertici(ob)))
        elif 'granuli' in nome:
            P = vertici(ob)
            n = 150                             # giovane.granules: 130 nelle fasce + 20 sparsi, uguali
            if len(P) % n == 0:
                P = P.reshape(n, -1, 3)
                c = P.mean(1)
                chiave(ob, (P + (campo(c) - c)[:, None, :]).reshape(-1, 3))


# ----------------------------------------------------------------------------------------------- animazione
class Regia:
    """Raccoglie le funzioni del tempo (posa, svanito, addensa) e alla fine scrive le chiavi, togliendo quelle
    che l'interpolazione lineare ricostruisce già. Svanito e addensa finiscono nel colore dell'oggetto, che i
    materiali leggono col nodo Object Info (vedi fb/controlli.py): alfa = 1 - svanito, densità × 1/scala."""

    def __init__(self):
        self.pose = {}        # oggetto -> funzione t -> Matrix (matrix_basis)
        self.svaniti = {}     # oggetto -> funzione t -> svanito (0 visibile, 1 sparito)
        self.scale = {}       # oggetto -> funzione t -> scala dell'organismo (la densità va divisa per questa)
        self.ingressi = []    # (oggetto, modificatore a nodi, nome dell'ingresso, funzione t -> valore)

    def posa(self, ob, fn):
        self.pose[ob] = fn

    def svanito(self, obs, keys):
        for ob in obs:
            self.svaniti[ob] = (lambda t, k=keys: fade(t, k))

    def svanito_fn(self, obs, fn):
        for ob in obs:
            self.svaniti[ob] = fn

    def addensa(self, obs, scala_fn):
        for ob in obs:
            self.scale[ob] = scala_fn

    def ingresso(self, ob, mod, nome, fn):
        self.ingressi.append((ob, mod, nome, fn))

    @staticmethod
    def _ridotti(vals, eps):
        """Indici delle chiavi da tenere perché l'interpolazione lineare fra di esse si scosti dai valori di ogni
        fotogramma al massimo di eps (Ramer-Douglas-Peucker sullo scarto verticale)."""
        v = np.asarray(vals, dtype=np.float64)
        n = len(v)
        keep = np.zeros(n, dtype=bool)
        keep[0] = keep[-1] = True
        stack = [(0, n - 1)]
        while stack:
            a, b = stack.pop()
            if b - a < 2:
                continue
            x = np.arange(a + 1, b, dtype=np.float64)
            d = np.abs(v[a + 1:b] - (v[a] + (v[b] - v[a]) * (x - a) / (b - a)))
            i = int(np.argmax(d))
            if d[i] > eps:
                m = a + 1 + i
                keep[m] = True
                stack.append((a, m))
                stack.append((m, b))
        return [int(i) for i in np.nonzero(keep)[0]]

    def scrivi(self):
        frames = list(range(1, NF + 1))
        ts = [(f - 1) / FPS for f in frames]
        for ob in set(self.svaniti) | set(self.scale):
            if ob.hide_render:            # forme da istanziare: le istanze prendono il colore di chi le genera
                continue
            fs, fk = self.svaniti.get(ob), self.scale.get(ob)
            alfa = [1.0 - float(fs(t)) if fs else 1.0 for t in ts]
            rg = [controlli.fattore_in_colore(1.0 / max(float(fk(t)), 1e-6)) if fk else (1.0, 1.0) for t in ts]
            for c, vals in ((0, [v[0] for v in rg]), (1, [v[1] for v in rg]), (3, alfa)):
                if max(vals) - min(vals) < 1e-6:
                    ob.color[c] = vals[0]
                    continue
                for i in self._ridotti(vals, 1e-4):
                    ob.color[c] = vals[i]
                    ob.keyframe_insert('color', index=c, frame=frames[i])
            if fs:
                vis = [a > 1e-3 for a in alfa]
                prev = None
                for i, v in enumerate(vis):
                    if v != prev:
                        ob.hide_render = not v
                        ob.keyframe_insert('hide_render', frame=frames[i])
                        prev = v
        for ob, fn in self.pose.items():
            ob.rotation_mode = 'QUATERNION'
            L, Q, S = [], [], []
            qprev = None
            for t in ts:
                loc, q, s = fn(t).decompose()
                if qprev is not None and qprev.dot(q) < 0:
                    q = -q
                qprev = q
                L.append(loc)
                Q.append(q)
                S.append(s)
            for path, seq, n in (('location', L, 3), ('rotation_quaternion', Q, 4), ('scale', S, 3)):
                for c in range(n):
                    vals = [float(v[c]) for v in seq]
                    eps = {'location': 1e-3, 'rotation_quaternion': 1e-5, 'scale': 1e-5}[path]
                    for i in self._ridotti(vals, eps):
                        getattr(ob, path)[c] = vals[i]
                        ob.keyframe_insert(path, index=c, frame=frames[i])
        for ob, mod, nome, fn in self.ingressi:
            vals = [float(fn(t)) for t in ts]
            if max(vals) - min(vals) < 1e-6:
                gn.set_input(mod, nome, vals[0])
                continue
            ident = gn.socket_id(mod.node_group, nome)
            props = getattr(mod, 'properties', None)
            for i in self._ridotti(vals, 1e-4):
                gn.set_input(mod, nome, vals[i])
                if props is not None and hasattr(props, 'inputs'):       # Blender 5.x
                    getattr(props.inputs, ident).keyframe_insert('value', frame=frames[i])
                else:
                    ob.keyframe_insert('modifiers["%s"]["%s"]' % (mod.name, ident), frame=frames[i])


# ----------------------------------------------------------------------------------------------- scena
def opzioni():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    o = {'anteprima': None, 'campioni': 64}
    i = 0
    while i < len(argv):
        if argv[i] == '--anteprima':
            w, h = argv[i + 1].split('x')
            o['anteprima'] = (int(w), int(h))
            i += 1
        elif argv[i] == '--campioni':
            o['campioni'] = int(argv[i + 1])
            i += 1
        i += 1
    return o


def costruisci(o):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable('cycles', default_set=True)
    prefs = bpy.context.preferences
    prefs.filepaths.save_version = 0
    prefs.edit.keyframe_new_interpolation_type = 'LINEAR'
    sc = bpy.context.scene
    sc.name = 'Ciclo di Fasciola hepatica'
    bpy.ops.wm.save_as_mainfile(filepath=FILE)          # serve un percorso per i collegamenti relativi
    rig.render_settings(sc, samples=o['campioni'], res=(1280, 720))
    rig.black_world(sc)
    sc.cycles.volume_bounces = 4
    # niente dati persistenti: con oggetti che ricompaiono dopo essere stati nascosti, Cycles a volte non li
    # rimette nel rendering (provato qui: le cellule vitelline dell'ultimo uovo sparivano)
    sc.render.use_persistent_data = False
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, NF
    sc.render.image_settings.file_format = 'PNG'
    sc.render.filepath = '//fotogrammi/f_'
    R = Regia()
    C = {}

    def coll(nome):
        c = bpy.data.collections.new(nome)
        sc.collection.children.link(c)
        return c

    # ---------------------------------------------------------------- uovo e miracidio
    U = carica('01_uovo', 'Uovo', coll('01 uovo'))
    E = carica('02_uovo_embrionato', 'Uovo embrionato', coll('02 embrione e miracidio'),
               togli=('uovo · guscio', 'uovo · opercolo'))
    ru, re_ = radice(U), radice(E)
    ru.matrix_basis = mat(RM)
    re_.matrix_basis = mat(RM)
    R.svanito(sel(U, 'cellule vitelline', 'cellula uovo', 'nucleo'),
              [(TL['egg_dev0'], 0.0), (TL['egg_dev1'], 1.0)])
    R.svanito(sel(U, 'guscio', 'opercolo'), [(9.5, 0.0), (12.0, 1.0)])
    R.svanito(sel(E, 'cuscinetto', 'resti vitellini'),
              [(TL['egg_dev0'] + 1.5, 1.0), (TL['egg_dev1'], 0.0), (9.5, 0.0), (12.0, 1.0)])
    # l'opercolo si apre sul suo cardine (l'origine dell'oggetto è sul bordo)
    oper = U['uovo · opercolo']
    B0 = oper.matrix_basis.copy()
    R.posa(oper, lambda t: B0 @ mat(rot((1, 0, 0), 1.75 * ramp(t, TL['cap0'], TL['cap1']))))
    mir = E['Miracidio']
    M0 = mir.matrix_basis.copy()
    p_in = M0.to_translation()
    s_in = M0.to_scale()                                  # nell'uovo è contratto: scala diversa sui tre assi
    M_POS = Vector((0.0, 230.0, 0.0))                     # nel sistema dell'uovo: 230 µm davanti

    # nuota ruotando attorno al suo asse (circa un giro ogni 3 s), con l'asse che oscilla appena; mentre perde le
    # placche rallenta e si ferma: la sporocisti nasce ferma, con la sua forma
    giro = integrale(lambda t: 2 * math.pi / 3.0 * ramp(t, TL['exit0'], TL['exit0'] + 0.3) *
                     (1.0 - ramp(t, TL['shed0'], TL['spor0'])), T_TOTAL)

    def posa_miracidio(t):
        w = ramp(t, TL['exit0'], TL['exit1'])
        p = p_in.lerp(M_POS, w)
        w_s = ramp(t, TL['exit0'], TL['exit1'] + 0.8)
        s = tuple(lerp(s_in[i], 1.0, w_s) for i in range(3))
        a = giro(t)
        prec = 0.06 * ramp(t, TL['exit1'], TL['exit1'] + 1.0) * (1.0 - ramp(t, TL['shed0'], TL['spor0'])) * \
            math.sin(2 * math.pi * t / 3.0)
        Rr = rot((0, 0, 1), prec) @ rot((0, 1, 0), a)
        return mat(Rr, p, s)
    R.posa(mir, posa_miracidio)
    pelle = sel(E, 'epidermide', 'ciglia', 'forma · ciglio')
    interno = [o for o in sotto(mir) if o not in pelle]
    for ob in sel(E, 'epidermide', 'ciglia'):
        B = ob.matrix_basis.copy()
        R.posa(ob, lambda t, B=B: B @ mat(None, (0, 0, 0), 1.0 + 0.14 * ramp(t, TL['shed0'], TL['shed1'])))
    nasce = [(TL['egg_dev0'] + 1.5, 1.0), (TL['egg_dev1'], 0.0)]        # l'embrione prende forma nell'uovo
    R.svanito(pelle, nasce + [(TL['shed0'], 0.0), (TL['shed1'], 1.0)])
    R.svanito(interno, nasce + [(TL['spor0'], 0.0), (TL['spor1'], 1.0)])
    C['M'] = RM @ M_POS                                   # posizione del miracidio nel mondo

    # ---------------------------------------------------------------- sporocisti
    S = carica('04_sporocisti', 'Sporocisti', coll('04 sporocisti'))
    rs = radice(S)

    def scala_spor(t):
        return lerp(0.42, 1.0, ramp(t, TL['spor0'], TL['sg2']))
    R.posa(rs, lambda t: mat(RM, C['M'], scala_spor(t)))
    R.addensa(tutti(S), scala_spor)
    r1 = S['sporocisti · redia 1']
    B1 = r1.matrix_basis.copy()
    ax1 = B1.to_3x3() @ Vector((0, 1, 0))

    def posa_r1(t):
        d = 255.0 * ramp(t, TL['rx0'], TL['rx1'])
        wig = 0.05 * math.sin(2 * math.pi * t / 1.3) * ramp(t, TL['rx0'], TL['rx0'] + 0.5) * \
            (1 - ramp(t, TL['rx1'], TL['rc1']))
        return mat(None, ax1 * d) @ B1 @ mat(rot((0, 0, 1), wig))
    R.posa(r1, posa_r1)
    parete_s = sel(S, 'parete', 'macchie', 'cavità')
    cont_s = sel(S, 'redie', 'masse', escludi=('redia 1',))
    red1 = sotto(r1)
    muta_in_sporocisti(S, E, mir, posa_miracidio(TL['spor0']), mat(RM, C['M'], scala_spor(TL['spor0'])))
    R.svanito(parete_s, [(TL['spor0'], 1.0), (TL['spor1'], 0.0), (TL['rc1'], 0.0), (TL['rc1'] + 2.0, 1.0)])
    R.svanito(cont_s, [(TL['spor1'] + 0.6, 1.0), (TL['spor1'] + 2.4, 0.0), (TL['rc1'], 0.0), (TL['rc1'] + 2.0, 1.0)])
    R.svanito(red1, [(TL['spor1'] + 0.6, 1.0), (TL['sg2'] - 0.5, 0.0), (TL['rc1'], 0.0), (TL['rc1'] + 0.9, 1.0)])
    # la redia esce dalla punta anteriore della sporocisti: lì la parete (e la cavità) si apre attorno alla redia e
    # si richiude dopo, invece di essere attraversata
    pa_s = S['sporocisti · parete']
    iMw = relativa(pa_s, rs).inverted()
    o_l, d_l = iMw @ B1.to_translation(), (iMw.to_3x3() @ ax1).normalized()
    hs = colpi(pa_s, o_l, d_l)
    assert len(hs) >= 2, 'la redia 1 non attraversa la parete della sporocisti'
    w_in, w_out = hs[-2], hs[-1]
    prof_r1 = profilo_radiale(red1, r1)
    raggio_s = raggio_del_poro(prof_r1, lambda tt: 0.5 * (w_in + w_out) - 255.0 * ramp(tt, TL['rx0'], TL['rx1']),
                               0.5 * (w_out - w_in) + 4.0, 6.0, t0=TL['rx0'] - 0.5, t1=TL['rc1'] + 3.0)
    for ob in sel(S, 'parete', 'cavità'):
        Mo = relativa(ob, rs).inverted() @ relativa(pa_s, rs)
        mo = gn.add_poro(ob, Mo @ (o_l + d_l * 0.5 * (w_in + w_out)), Mo.to_3x3() @ d_l, profondita=40.0)
        R.ingresso(ob, mo, 'Raggio', raggio_s)
    print('sporocisti: la redia attraversa la parete fra %.0f e %.0f µm dal suo centro; poro fino a %.0f µm' %
          (w_in, w_out, max(raggio_s(tt) for tt in np.arange(TL['rx0'], TL['rc1'], 0.05))))
    # posa finale della redia 1 nel mondo
    W_S = mat(RM, C['M'], 1.0)
    W_R1 = W_S @ posa_r1(TL['rx1'] + 3.0)
    C['R1'] = W_R1.to_translation()
    R_R1 = W_R1.to_3x3().normalized()

    # ---------------------------------------------------------------- redia
    D = carica('05_redia', 'Redia', coll('05 redia'))
    rd = radice(D)
    L_RD = float(rd.get('lunghezza_um', 2600.0))
    s_r0 = float(r1.get('lunghezza_um', 150.0)) / L_RD * W_R1.to_scale()[0]

    def scala_redia(t):
        return math.exp(lerp(math.log(s_r0), 0.0, ramp(t, TL['rc1'], TL['rg1'])))
    R.posa(rd, lambda t: mat(R_R1, C['R1'], scala_redia(t)))
    R.addensa(tutti(D), scala_redia)
    c1 = D['redia · cercaria 1']
    cerc1 = sotto(c1)
    parete_r = sel(D, 'redia · corpo', 'redia · faringe', 'redia · intestino')
    cont_r = [o for o in tutti(D) if o not in parete_r and o not in cerc1]
    # la redia resta indietro mentre la cercaria si allontana nuotando: svanisce quando è uscita dall'inquadratura
    R.svanito(parete_r, [(TL['rc1'], 1.0), (TL['rc1'] + 0.9, 0.0), (TL['rv0'], 0.0), (TL['rv1'], 1.0)])
    R.svanito(cont_r, [(TL['rc1'] + 0.5, 1.0), (TL['rg1'] - 0.3, 0.0), (TL['rv0'], 0.0), (TL['rv1'], 1.0)])
    W_RD = mat(R_R1, C['R1'], 1.0)
    poro_r = Vector(m_re.axis_point(m_re.S_PORE)) + Vector((-float(m_re.radius(m_re.S_PORE)) - 3.0, 0.0, 0.0))
    C['PORO'] = W_RD @ poro_r                             # la camera si avvicina al poro mentre la cercaria esce

    # ---------------------------------------------------------------- la cercaria esce dal poro di nascita
    # Corpo e coda scorrono lungo un percorso (modificatore Curva): dentro la redia il percorso è l'asse della
    # cercaria a riposo, poi piega verso il poro di nascita (lato -X della redia, a 0,835 L), lo attraversa e fuori
    # va dritto, in avanti e lontano dalla redia. Ogni punto del verme segue il corpo, quindi la coda passa dal poro
    # e non attraversa la parete. La cercaria non cambia dimensione: è la stessa (scala sc0) dentro e fuori.
    C0 = c1.matrix_basis.copy()
    p0 = C0.to_translation()
    sc0 = C0.to_scale()[0]
    a_r = C0.to_3x3().normalized() @ Vector((0.0, 1.0, 0.0))          # asse anteriore, nella redia
    su_r = R_R1.transposed() @ Vector((0.0, 0.0, 1.0))                 # l'alto del mondo, nella redia
    Rq = frame_from(a_r, su_r)                                          # col dorso in su, come la cercaria libera
    c1.matrix_basis = mat(Rq, p0, sc0)
    for ob in cerc1:
        for m in ob.modifiers:
            if m.type == 'NODES' and m.node_group and m.node_group.name.startswith('Flessione'):
                gn.set_input(m, 'Ricciolo', 0.0)
    y_punta = m_ce.TAIL_BASE - m_ce.TAIL                                # punta della coda (modello, µm)
    D0 = -y_punta * sc0                                                 # radice dalla punta, lungo il percorso
    M_CU = mat(Rq, p0 + Rq @ Vector((0.0, y_punta * sc0, 0.0)), 1.0)   # sistema del percorso, nella redia
    iRq = Rq.transposed()
    pl = M_CU.inverted() @ poro_r
    n_l = iRq @ Vector((-1.0, 0.0, 0.0))                                # normale uscente del poro
    # direzione di nuoto: avanti (+X del mondo, come gli altri stadi) e via dalla redia (-Y)
    h_l = iRq @ (R_R1.transposed() @ Vector((0.8, -0.6, 0.0)).normalized())
    h_l.z = 0.0
    h_l.normalize()
    Y = Vector((0.0, 1.0, 0.0))
    t_p = (0.75 * n_l + 0.66 * Y).normalized()                          # attraversa la parete di sbieco
    A1 = Vector((0.0, D0 + 0.5 * m_ce.L * sc0 + 15.0, 0.0))
    E0 = pl + 150.0 * t_p + 110.0 * h_l
    E0.z = pl.z

    def hermite(p, tp, q, tq, n):
        c = (q - p).length
        out = []
        for i in range(1, n + 1):
            u = i / n
            h00, h10 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u
            h01, h11 = -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
            out.append(h00 * p + h10 * c * tp + h01 * q + h11 * c * tq)
        return out
    pts = [Y * (A1.y * i / 140.0) for i in range(141)]
    pts += hermite(A1, Y, pl, t_p, 40)
    k_poro = len(pts) - 1
    pts += hermite(pl, t_p, E0, h_l, 40)
    pts += [E0 + h_l * (8.0 * i) for i in range(1, 500)]
    S_cu = [0.0]
    for a, b in zip(pts, pts[1:]):
        S_cu.append(S_cu[-1] + (b - a).length)
    s_poro, s_dritto = S_cu[k_poro], S_cu[k_poro + 40]

    def sul_percorso(s):
        i = max(0, min(int(np.searchsorted(S_cu, s)) - 1, len(pts) - 2))
        f = (s - S_cu[i]) / max(S_cu[i + 1] - S_cu[i], 1e-9)
        return pts[i].lerp(pts[i + 1], min(max(f, 0.0), 1.0))
    cu = bpy.data.curves.new('cercaria · percorso di uscita', 'CURVE')
    cu.dimensions = '3D'
    cu.twist_mode = 'Z_UP'
    sp = cu.splines.new('POLY')
    sp.points.add(len(pts) - 1)
    for pt, v in zip(sp.points, pts):
        pt.co = (v.x, v.y, v.z, 1.0)
        pt.tilt = math.pi / 2                                           # così la sezione non ruota (provato)
    cu_ob = bpy.data.objects.new('cercaria · percorso di uscita', cu)
    rd.users_collection[0].objects.link(cu_ob)
    cu_ob.parent = rd
    cu_ob.matrix_basis = M_CU
    cu_ob.hide_render = True
    cu_ob.hide_viewport = True
    for ob in cerc1:
        if ob.type == 'MESH':
            md = ob.modifiers.new('percorso', 'CURVE')
            md.object = cu_ob
            md.deform_axis = 'POS_Y'

    # ---------------------------------------------------------------- nuoto: scatti e pause
    # A bassi numeri di Reynolds la cercaria non plana: avanza solo mentre la coda batte. Nuota a scatti di 1–2 s
    # (onda che corre dalla base alla punta, circa 4,5 battiti al secondo, la punta che spazza circa ±50°) con
    # pause brevi in cui la coda smette di battere e si distende; la velocità segue il battito.
    K = carica('06_cercaria', 'Cercaria', coll('06 cercaria'))
    rk = radice(K)
    CODA = float(rk.get('lunghezza_coda_um', 980.0))
    SCATTI = [(TL['cx1'] + 0.15, 32.7, 1.0), (33.1, 34.6, 1.0), (35.0, 36.3, 0.9), (36.7, 37.3, 0.55)]

    def scatto(t):
        return max(f * ramp(t, a - 0.12, a + 0.12) * (1.0 - ramp(t, b - 0.18, b + 0.18)) for a, b, f in SCATTI)
    nf_k, na_k, nc_k, nv_k, nh_k = rumore(61, 0.5), rumore(62, 0.7), rumore(63, 0.9), rumore(66, 0.6), \
        rumore(67, 1.6)
    fase_k = integrale(lambda t: 2 * math.pi * 4.5 * (1.0 + 0.15 * nf_k(t)) * (0.2 + 0.8 * scatto(t)), T_TOTAL)

    def angolo_k(t):
        return 0.08 + scatto(t) * (1.05 + 0.2 * na_k(t))

    def ricciolo_k(t):
        return 0.12 * nc_k(t) * (0.4 + 0.6 * scatto(t))

    def onda_libera(ob, m):
        gn.set_input(m, 'Velocità', 0.0)
        gn.set_input(m, "Lunghezza d'onda", 1.0 * CODA)
        gn.set_input(m, 'Inviluppo', 0.3)
        R.ingresso(ob, m, 'Fase', lambda t: 1.3 + fase_k(t))
    for ob in sel(K, 'coda', 'papille'):
        for m in ob.modifiers:
            if m.type == 'NODES' and m.node_group and m.node_group.name.startswith('Flessione'):
                onda_libera(ob, m)
                R.ingresso(ob, m, 'Angolo', angolo_k)
                R.ingresso(ob, m, 'Ricciolo', ricciolo_k)
    # la coda della cercaria 1 resta quasi dritta finché è nella redia e comincia a battere quando la punta è
    # fuori (TL['cx1']); nell'istante del cambio di modello ha la stessa forma e la stessa fase della cercaria libera
    t_cambio = TL['cx1'] + 0.6
    for ob in cerc1:
        for m in ob.modifiers:
            if m.type == 'NODES' and m.node_group and m.node_group.name.startswith('Flessione'):
                onda_libera(ob, m)
                v0 = gn.get_input(m, 'Angolo')
                R.ingresso(ob, m, 'Angolo', lambda t, v0=v0: lerp(lerp(v0, 0.06, ramp(t, TL['cx0'], TL['cx0'] + 0.6)),
                                                                angolo_k(t), ramp(t, TL['cx1'], TL['cx1'] + 0.3)))
                R.ingresso(ob, m, 'Ricciolo', lambda t: ricciolo_k(t) * ramp(t, TL['cx1'], TL['cx1'] + 0.3))

    # velocità lungo il percorso e poi in acqua (µm/s): spinta costante mentre si strizza fuori dal poro, poi gli
    # scatti; la spinta è scelta perché la punta della coda sia fuori dal poro in TL['cx1']
    V_NUOTO = 800.0

    def v_nuoto(t):
        return V_NUOTO * scatto(t) * (1.0 + 0.15 * nv_k(t))
    dt_ = 1.0 / 240.0
    tg = np.arange(TL['cx0'], T_TOTAL + dt_, dt_)
    spinta = np.array([ramp(t, TL['cx0'], TL['cx0'] + 0.5) * (1.0 - ramp(t, TL['cx1'], TL['cx1'] + 0.3))
                       for t in tg])
    nuoto_v = np.array([v_nuoto(t) * ramp(t, TL['cx1'], TL['cx1'] + 0.3) for t in tg])
    i1 = int(round((TL['cx1'] - TL['cx0']) / dt_))
    V_SPINTA = (s_poro + 50.0 - np.sum(nuoto_v[:i1]) * dt_) / (np.sum(spinta[:i1]) * dt_)
    d_g = np.concatenate([[0.0], np.cumsum((V_SPINTA * spinta + nuoto_v)[:-1]) * dt_])

    def avanza(t):                                    # distanza percorsa dalla punta della coda (µm)
        return float(np.interp(t, tg, d_g))
    assert avanza(t_cambio) > s_dritto + 10.0, 'al cambio di modello la cercaria non è ancora sul tratto dritto'
    print('cercaria: spinta %.0f µm/s, poro a %.0f µm, al cambio %.0f µm (tratto dritto da %.0f)' %
          (V_SPINTA, s_poro, avanza(t_cambio), s_dritto))
    Wc = W_RD @ M_CU

    # nel sistema del percorso la cercaria sta sull'asse Y: la radice ha la rotazione del percorso (Rq, già in M_CU)
    R.posa(c1, lambda t: M_CU @ mat(None, (0.0, D0 + avanza(t), 0.0), sc0))
    # il poro di nascita si apre attorno alla cercaria che passa (la sezione più larga che sta attraversando la
    # parete, nel piano perpendicolare al percorso) e si richiude dopo
    pa_r = D['redia · corpo']
    Mrc = relativa(pa_r, rd).inverted()                  # dalla redia alla mesh della parete
    tp_r = (Rq @ t_p).normalized()                        # direzione del percorso al poro, nella redia
    hr = colpi(pa_r, Mrc @ (poro_r - 300.0 * tp_r), Mrc.to_3x3() @ tp_r, 600.0)
    assert hr, 'il percorso della cercaria non incontra la parete della redia'
    s_par = min(hr, key=lambda h: abs(h - 300.0))         # l'attraversamento più vicino al poro
    c_par = poro_r + (s_par - 300.0) * tp_r
    prof_c = profilo_radiale(cerc1, c1)
    raggio_r = raggio_del_poro(prof_c, lambda tt: (s_poro + (s_par - 300.0) - D0 - avanza(tt)) / sc0, 12.0 / sc0,
                               0.0, t0=TL['cx0'] - 0.5, t1=t_cambio + 2.0)
    raggio_rs = (lambda tt: sc0 * raggio_r(tt) + 8.0 * ramp(raggio_r(tt), 0.0, 2.0))
    mo = gn.add_poro(pa_r, Mrc @ c_par, Mrc.to_3x3() @ tp_r, profondita=60.0)
    R.ingresso(pa_r, mo, 'Raggio', raggio_rs)
    print('redia: poro di nascita fino a %.0f µm' % max(raggio_rs(tt) for tt in np.arange(TL['cx0'], t_cambio + 1, 0.05)))
    R.svanito(cerc1, [(TL['rc1'] + 0.5, 1.0), (TL['rg1'] - 0.3, 0.0), (t_cambio - 0.1, 0.0), (t_cambio + 0.15, 1.0)])

    # in acqua: posizione dal percorso nel momento del cambio, poi integrata con la velocità e una rotta che
    # cambia piano; l'orientamento è quello della fine del percorso (stesso dorso), girato attorno all'alto
    up_w = (W_RD.to_3x3() @ Rq) @ Vector((0.0, 0.0, 1.0))
    h_w = ((W_RD.to_3x3() @ Rq) @ h_l).normalized()
    P_cambio = Wc @ sul_percorso(D0 + avanza(t_cambio))

    def rotta(t):
        return 0.35 * (nh_k(t) - nh_k(t_cambio)) * ramp(t, t_cambio, t_cambio + 1.5)
    tw = np.arange(t_cambio, T_TOTAL + dt_, dt_)
    passi = [rot(up_w, rotta(t)) @ h_w * (v_nuoto(t) * dt_) for t in tw]
    P_w = [P_cambio]
    for p_ in passi[:-1]:
        P_w.append(P_w[-1] + p_)
    P_w = np.array([tuple(v) for v in P_w])

    def pos_libera(t):
        if t <= t_cambio:
            return P_cambio.copy()
        return Vector([float(np.interp(t, tw, P_w[:, i])) for i in range(3)])

    def corpo_w(t):                                   # dove sta il corpo della cercaria, nel mondo
        if t < t_cambio:
            return Wc @ sul_percorso(D0 + avanza(t))
        return pos_libera(t)
    C['corpo_c'] = corpo_w
    t_ferma = SCATTI[-1][1] + 0.3

    # il corpo rincula contro ogni colpo di coda (imbardata attorno a un perno sulla coda) e rolla appena
    yb_k = float(rk.get('base_coda_y', -132.0))
    perno_k = Vector((0.0, yb_k - 0.25 * CODA, 0.0))
    p1_k, roll_k = rumore(65, 1.1), rumore(64, 0.9)

    def nuoto(t):
        w = ramp(t, t_cambio, t_cambio + 0.8) * (1.0 - ramp(t, TL['td0'] - 0.8, TL['td0']))
        yaw = 0.3 * angolo_k(t) * math.sin(fase_k(t) + 1.3)
        Rk = rot((1, 0, 0), 0.12 * p1_k(t)) @ rot((0, 1, 0), 0.35 * roll_k(t)) @ rot((0, 0, 1), yaw)
        Rk = Quaternion().slerp(Rk.to_quaternion(), w).to_matrix()
        return mat(None, perno_k) @ mat(Rk) @ mat(None, -perno_k)
    R.posa(rk, lambda t: mat(frame_from(rot(up_w, rotta(t)) @ h_w, up_w), pos_libera(t), sc0) @ nuoto(t))
    coda = sel(K, 'coda', 'papille')
    corpo_k = [o for o in tutti(K) if o not in coda and not o.hide_render]
    # perduta la coda il corpo si arrotonda: chiave di forma 'sfera' sul corpo e sul tegumento. Ogni punto va sulla
    # sfera nella direzione che ha nel disco normalizzato (diviso per i semiassi), così la superficie si distribuisce
    # in modo uniforme; raggio 92 µm nel mondo, appena dentro il guscio che cresce attorno (vedi metacercaria)
    c_k, semi_k = None, None
    for ob in sorted(corpo_k, key=lambda o: 'tegumento' in o.name):
        if ob.type != 'MESH':
            continue
        V = np.empty(len(ob.data.vertices) * 3)
        ob.data.vertices.foreach_get('co', V)
        V = V.reshape(-1, 3)
        if c_k is None:                                   # il corpo detta centro e semiassi anche al tegumento
            c_k, semi_k = V.mean(0), (V.max(0) - V.min(0)) / 2
        U = (V - c_k) / semi_k
        r_s = 92.0 / sc0 * (1.04 if 'tegumento' in ob.name else 1.0)
        S_ = c_k + r_s * U / np.linalg.norm(U, axis=1, keepdims=True).clip(1e-6)
        ob.data = ob.data.copy()
        ob.shape_key_add(name='Basis', from_mix=False)
        kb = ob.shape_key_add(name='sfera', from_mix=False)
        kb.data.foreach_set('co', S_.astype(np.float32).ravel())
        for tt, v in ((TL['ct0'], 0.0), (TL['ct1'], 1.0)):
            kb.value = v
            kb.keyframe_insert('value', frame=int(round(tt * FPS)) + 1)
    # la cisti si forma attorno al centro del corpo, dove la cercaria si è fermata
    C['C'] = pos_libera(t_ferma) + frame_from(rot(up_w, rotta(t_ferma)) @ h_w, up_w) @ Vector(c_k * sc0)
    base = Vector((0.0, float(rk.get('base_coda_y', -132.0)), 0.0))
    for ob in coda:
        B = ob.matrix_basis.copy()

        def posa_coda(t, B=B):
            w = ramp(t, TL['td0'], TL['td1'])
            return mat(None, base + Vector((0.0, -260.0 * w, 30.0 * w))) @ \
                mat(rot((0, 0, 1), 0.7 * w)) @ mat(None, -base) @ B
        R.posa(ob, posa_coda)
    R.svanito(coda, [(t_cambio - 0.1, 1.0), (t_cambio + 0.15, 0.0), (TL['td0'] + 1.0, 0.0), (TL['td1'] + 0.6, 1.0)])
    R.svanito(corpo_k, [(t_cambio - 0.1, 1.0), (t_cambio + 0.15, 0.0), (TL['cy0'] + 1.0, 0.0), (TL['cy1'], 1.0)])

    # ---------------------------------------------------------------- metacercaria
    Mt = carica('07_metacercaria', 'Metacercaria', coll('07 metacercaria'))
    rm = radice(Mt)
    # sfera con l'origine al centro, dove si arrotonda il corpo della cercaria; il tappo (da cui esce la giovane)
    # è a -Z del modello, che qui va a +X del mondo: la giovane esce in avanti
    RC = Matrix(((0.0, 0.0, -1.0), (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0)))
    P0 = C['C'].copy()
    # il guscio è secreto dal corpo già arrotondato: compare aderente al corpo e si ispessisce verso l'esterno
    R.posa(rm, lambda t: mat(RC, P0, lerp(0.82, 1.0, ramp(t, TL['cy0'], TL['cy1']))))
    R.addensa(tutti(Mt), lambda t: lerp(0.82, 1.0, ramp(t, TL['cy0'], TL['cy1'])))
    dentro = sotto(Mt['metacercaria · giovane'])
    esterna = sel(Mt, 'parete esterna')                  # guscio bruno, alone e velo di fibrille
    interna = sel(Mt, 'cisti interna')
    # come nel video: dopo la digestione il guscio scuro se ne va e resta la cisti interna trasparente, con la
    # giovane ripiegata dentro; poi la giovane esce dal tappo e la cisti vuota svanisce
    R.svanito(esterna, [(TL['cy0'], 1.0), (TL['cy1'], 0.0), (TL['dig0'], 0.0), (TL['dig0'] + 1.0, 1.0)])
    R.svanito(interna, [(TL['cy0'] + 0.4, 1.0), (TL['cy1'], 0.0), (TL['ex1'] + 0.2, 0.0), (TL['jc1'] + 0.8, 1.0)])
    R.svanito(dentro, [(TL['cy0'] + 1.0, 1.0), (TL['cy1'], 0.0), (TL['ex0'], 0.0), (TL['ex0'] + 1.0, 1.0)])
    plug = P0 + RC @ Vector(rm.get('tappo', (0.0, 0.0, -95.0)))

    # ---------------------------------------------------------------- giovane e adulto
    G = carica('08_giovane', 'Giovane (NEJ)', coll('08 giovane'))
    rg = radice(G)
    A = carica('09_adulto', 'Adulto', coll('09 adulto'))
    ra = radice(A)
    L_G = float(rg.get('lunghezza_um', 330.0))
    L_A = float(ra.get('lunghezza_um', 22000.0))
    J = plug + Vector((330.0, 0.0, 0.0))
    C['J'] = J

    def taglia(t):                                       # lunghezza del verme (µm) durante la crescita
        return math.exp(lerp(math.log(L_G), math.log(L_A), ramp(t, TL['gr0'], TL['gr3'])))

    def allunga(t):
        """Allungamento della giovane (1 = a riposo): esce contratta dal tappo e si distende; poi, come nel video,
        si allunga e si accorcia a onde finché è piccola. Il volume resta costante (larghezza 1/√allunga)."""
        base = lerp(0.55, 1.0, ramp(t, TL['ex0'], TL['ex1']))
        osc = 0.32 * math.sin(2 * math.pi * (t - TL['ex0']) / 2.4) * ramp(t, TL['ex0'] + 0.3, TL['ex0'] + 1.3)
        return base * math.exp(osc * (1.0 - ramp(t, TL['gr0'], TL['gr0'] + 3.0)))

    def posa_giovane(t):
        w = ramp(t, TL['ex0'], TL['ex1'])
        p = (plug + Vector((-70.0, 0.0, 0.0))).lerp(J, w)
        wob = 0.08 * math.sin(2 * math.pi * t / 2.2) * ramp(t, TL['ex0'] + 0.5, TL['ex1'])
        k = taglia(t) / L_G
        a = allunga(t)
        return mat(RM @ rot((0, 0, 1), wob), p, (k / math.sqrt(a), k * a, k / math.sqrt(a)))
    R.posa(rg, posa_giovane)
    R.addensa(tutti(G), lambda t: taglia(t) / L_G)
    muta_in_adulto(G, L_G, L_A)
    # la giovane cresce cambiando forma (vedi muta_in_adulto); quando la forma è quella dell'adulto il corpo
    # diventa opaco: l'adulto compare sopra di lei e lei svanisce. Spine, ventose e faringe della giovane non
    # seguono la forma e se ne vanno prima
    R.svanito(sel(G, 'spine'), [(TL['ex0'], 1.0), (TL['ex0'] + 0.8, 0.0), (TL['mu0'], 0.0), (TL['mu0'] + 1.5, 1.0)])
    R.svanito(sel(G, 'ventose', 'faringe'), [(TL['ex0'], 1.0), (TL['ex0'] + 0.8, 0.0), (TL['mu0'] + 0.5, 0.0),
                                              (TL['mu0'] + 2.5, 1.0)])
    R.svanito(sel(G, 'corpo', 'intestino', 'granuli'), [(TL['ex0'], 1.0), (TL['ex0'] + 0.8, 0.0),
                                                        (TL['xf0'] + 1.4, 0.0), (TL['xf1'], 1.0)])
    # il corpo si piega a onde lente mentre esce e striscia; smette crescendo (Velocità costante: la fase corre
    # col tempo, si anima solo l'ampiezza)
    for ob in tutti(G):
        for m in ob.modifiers:
            if m.type == 'NODES' and m.node_group and m.node_group.name.startswith('Flessione'):
                gn.set_input(m, 'Velocità', 2 * math.pi / 2.4)
                R.ingresso(ob, m, 'Angolo', lambda t: 0.55 * ramp(t, TL['ex0'] + 0.5, TL['ex1']) *
                           (1.0 - ramp(t, TL['gr0'], TL['gr0'] + 3.0)))

    n1_a, n2_a, nb_a = rumore(91, 2.0), rumore(92, 2.0), rumore(93, 1.8)
    # le contrazioni dell'adulto partono quando la giovane è svanita: prima le due forme devono coincidere
    vivo = (lambda t: ramp(t, TL['xf1'] - 0.4, TL['xf1'] + 1.6))
    fc_a = integrale(lambda t: 2 * math.pi / 5.0 * (1.0 + 0.3 * n1_a(t)), T_TOTAL)
    fi_a = integrale(lambda t: 2 * math.pi / 4.0 * (1.0 + 0.3 * n2_a(t)), T_TOTAL)
    for ob in [o for o in tutti(A) if o.parent == ra and o.type == 'MESH' and not o.hide_render
               and 'forma' not in o.name]:
        mo = gn.add_deform(ob, Peristalsi=0.03, Passo=0.7 * L_A, Increspatura=0.007 * L_A, Onde=5.0,
                           Centro=-0.05 * L_A, Semilarghezza=0.26 * L_A,
                           **{'Inizio allungamento': 0.31 * L_A, 'Raccordo': 0.05 * L_A})
        R.ingresso(ob, mo, 'Fase peristalsi', fc_a)
        R.ingresso(ob, mo, 'Fase increspatura', fi_a)
        R.ingresso(ob, mo, 'Allungamento', lambda t: vivo(t) * (0.04 + 0.2 * math.sin(fc_a(t))))
        R.ingresso(ob, mo, 'Peristalsi', lambda t: 0.03 * vivo(t))
        R.ingresso(ob, mo, 'Increspatura', lambda t: 0.0035 * L_A * vivo(t))
        ond = gn.add_wave(ob, 0.15 * L_A, 0.7 * L_A, angle=0.0, wavelength=2.6 * L_A, phase=math.pi, envelope=1.0)
        if len(ob.modifiers) > 2:
            ob.modifiers.move(len(ob.modifiers) - 1, 1)    # dopo le contrazioni, prima delle istanze (spine)
        R.ingresso(ob, ond, 'Angolo', lambda t: 0.12 * nb_a(t) * vivo(t))
    R.posa(ra, lambda t: mat(RM, J, min(1.0, taglia(t) / L_A)) @ mat(rot((0, 0, 1), 0.05 * nb_a(t) * vivo(t))))
    R.addensa(tutti(A), lambda t: min(1.0, taglia(t) / L_A))
    R.svanito(tutti(A), [(TL['xf0'], 1.0), (TL['xf0'] + 2.4, 0.0), (TL['lp0'], 0.0), (TL['trk1'], 1.0)])

    # ---------------------------------------------------------------- uova dal poro genitale
    PG = J + RM @ Vector(ra.get('poro_genitale', (0.0, 0.85 * L_A - L_A / 2, -400.0)))
    N_UOVA = 9
    scelto = 4
    # le uova escono dal poro (ventrale, alla base del cono) e si allontanano verso il basso, di lato e in avanti;
    # quella che la camera segue esce oltre il margine delle spalle (semilarghezza ~4,3 mm all'altezza del poro)
    EF = PG + RM @ Vector((-6200.0, 1400.0, -400.0))    # dove si ferma l'uovo che la camera segue fino alla fine
    C['EF'] = EF
    # dove guarda la camera alla fine della discesa: il margine del corpo dal lato della camera, che resta sopra il
    # verme (di tre quarti, mai di taglio): le uova escono da sotto il margine
    C['PD'] = PG + RM @ Vector((-4300.0, 900.0, -300.0))
    import random
    rnd = random.Random(7)
    for k in range(N_UOVA):
        Uk = carica('01_uovo', 'Uovo', coll('10 uova') if k == 0 else bpy.data.collections['10 uova'])
        rk_ = radice(Uk)
        t0 = TL['eg0'] + k * (TL['eg1'] - TL['eg0']) / N_UOVA
        q_r = Quaternion(Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))).normalized(),
                         rnd.uniform(0, math.pi))
        if k == scelto:
            dest = EF
        else:
            lato = 1.0 if k % 3 == 2 else -1.0              # quasi tutte dal lato della camera
            dest = PG + RM @ Vector((lato * (4800.0 + rnd.uniform(0, 2400)), rnd.uniform(0, 1500),
                                     -rnd.uniform(150, 700)))

        def posa_uovo(t, t0=t0, dest=dest, q_r=q_r, k=k):
            u = ramp(t, t0, (T_TOTAL - 1.0) if k == scelto else t0 + 4.5)
            p = PG.lerp(dest, 1 - (1 - u) ** 2)
            q = q_r.slerp(RM.to_quaternion(), ramp(t, TL['lp0'], T_TOTAL - 1.0)) if k == scelto else q_r
            return mat(q.to_matrix(), p, 1.0)
        R.posa(rk_, posa_uovo)
        if k == scelto:
            C['uovo'] = posa_uovo
            R.svanito(tutti(Uk), [(t0, 1.0), (t0 + 0.3, 0.0)])
        else:
            R.svanito(tutti(Uk), [(t0, 1.0), (t0 + 0.3, 0.0), (70.0, 0.0), (71.5, 1.0)])

    # ---------------------------------------------------------------- camera
    cams = bpy.data.collections.new('Camera e luci')
    sc.collection.children.link(cams)
    cam_data = bpy.data.cameras.new('Camera')
    cam_data.sensor_fit = 'VERTICAL'
    cam_data.angle_y = math.radians(24.0)
    cam = bpy.data.objects.new('Camera', cam_data)
    cams.objects.link(cam)
    sc.camera = cam
    luci = rig.darkfield_lights(cams, cam)
    # gli stadi opachi (corpo della cercaria, cisti, adulto) vogliono luce dal davanti e meno controluce; quelli
    # trasparenti il campo scuro puro. Energie dei soli: controluce totale (diviso fra 4) e frontale
    for ob in luci:
        L = ob.data
        dietro = ob.name.startswith('luce dietro')
        keys = LUCE_DIETRO if dietro else LUCE_DAVANTI
        for f in list(range(1, NF + 1, 6)) + [NF]:
            L.energy = fade((f - 1) / FPS, keys) * (2.0 / 4 if dietro else 1.0)
            L.keyframe_insert('energy', frame=f)
    rad = rig.luce_radente(cams, cam, -62.0, 38.0, 0.0)
    for f in list(range(1, NF + 1, 6)) + [NF]:
        rad.data.energy = fade((f - 1) / FPS, LUCE_RADENTE)
        rad.data.keyframe_insert('energy', frame=f)
    hfov_t = math.tan(math.radians(24.0) / 2) * 16 / 9

    # la camera insegue la cercaria che nuota con un ritardo di circa 0,4 s: negli scatti il verme avanza
    # nell'inquadratura, nelle pause torna al centro
    tf = np.arange(TL['cx0'], TL['ct1'] + 1.0, 1.0 / 96.0)
    seg = [C['corpo_c'](t) for t in tf]
    lag = [seg[0]]
    for p_ in seg[1:]:
        lag.append(lag[-1].lerp(p_, 1.0 - math.exp(-(1.0 / 96.0) / 0.4)))
    lag = np.array([tuple(v) for v in lag])

    def insegue(t):
        return Vector([float(np.interp(t, tf, lag[:, i])) for i in range(3)])
    FOCUS = [(0.0, Vector((0, 0, 0))), (6.5, Vector((0, 0, 0))), (9.0, C['M']), (TL['rx1'], C['M']),
             (TL['rc1'], C['R1']), (TL['cx0'], C['R1']), (29.6, C['PORO']), (TL['cx1'] + 0.4, insegue),
             (TL['td0'], insegue), (TL['ct1'], C['C']), (TL['ex0'], C['C']),
             (TL['jc1'], C['J']), (TL['dive0'], C['J']), (TL['dive1'], C['PD'])]

    def focus(t):
        if t >= TL['dive1']:
            # dopo la discesa sul poro genitale la camera segue l'uovo scelto
            return C['PD'].lerp(C['uovo'](t).to_translation(), ramp(t, TL['dive1'], TL['trk1']))
        for (t0, a), (t1, b) in zip(FOCUS, FOCUS[1:]):
            if t <= t1:
                a = a(t) if callable(a) else a
                b = b(t) if callable(b) else b
                return a.lerp(b, ramp(t, t0, t1))
        return FOCUS[-1][1]

    def posa_camera(t):
        th = CAM_AZ0 + 2 * math.pi * TURNS * t / T_TOTAL + CAM_A * math.sin(2 * math.pi * t / T_TOTAL + CAM_PSI)
        el = fade(t, EL_KEYS)
        d = logkeys(W_KEYS, t) / (2 * hfov_t)
        f = focus(t)
        pos = f + d * Vector((math.cos(el) * math.cos(th), math.cos(el) * math.sin(th), math.sin(el)))
        q = (f - pos).to_track_quat('-Z', 'Y')
        return mat(q.to_matrix(), pos, 1.0)
    R.posa(cam, posa_camera)

    # profondità di campo da microscopio: a fuoco il punto seguito, apertura proporzionale alla larghezza inquadrata
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_blades = 0
    for f in range(1, NF + 1, 2):
        t = (f - 1) / FPS
        pc = posa_camera(t).to_translation()
        cam_data.dof.focus_distance = (focus(t) - pc).length
        raggio = fade(t, APERTURA) * logkeys(W_KEYS, t)
        cam_data.dof.aperture_fstop = cam_data.lens * 1e-3 / (2.0 * raggio)
        cam_data.dof.keyframe_insert('focus_distance', frame=f)
        cam_data.dof.keyframe_insert('aperture_fstop', frame=f)

    # piani di ritaglio della camera: seguono la distanza
    for f in range(1, NF + 1, 6):
        t = (f - 1) / FPS
        d = logkeys(W_KEYS, t) / (2 * hfov_t)
        cam_data.clip_start = d * 0.02
        cam_data.clip_end = d * 40.0
        cam_data.keyframe_insert('clip_start', frame=f)
        cam_data.keyframe_insert('clip_end', frame=f)

    R.scrivi()
    tutto_lineare()
    sc.frame_set(1)
    if o['anteprima']:
        sc.render.resolution_x, sc.render.resolution_y = o['anteprima']
    bpy.ops.wm.save_as_mainfile(filepath=FILE, compress=True, relative_remap=True)
    print('salvato', FILE, '%.1f MB' % (os.path.getsize(FILE) / 1e6))
    return sc


if __name__ == '__main__':
    costruisci(opzioni())
