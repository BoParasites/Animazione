"""Confronto fra gli scolici di Taenia solium, T. asiatica e T. saginata (Blender/Cycles).

Materiali, luci e impostazioni di render sono quelli della T. solium
(taenia_solium/blender/scena.py, branch claude/brave-brown-8xu217), copiati senza modifiche:
tessuto, uncini, mondo nero, luci solidali con la camera, Cycles su CPU, 48 campioni,
campionamento adattivo 0,025, OIDN, AgX, PNG a 16 bit, rimbalzi diffuso 1 / lucido 2,
clamp dell'indiretto 4, sfocatura di movimento spenta. Niente strobilo, niente atlante
degli organi, niente piano sotto: solo i tre scolici con un tratto di collo, alla stessa
scala e con la stessa luce.

Uso (modulo bpy 5.3, numpy, scikit-image):
  python scena.py --anteprima affiancati,apicale,primo_solium --campioni 48
  python scena.py --fotogrammi 0:20                       # fotogrammi della regia
  python scena.py --fotogrammi 0:20 --prova primo_solium  # giro lento sul primo piano

Unità: 1 unità Blender = 1 mm (scale_length 0.001): profondità di campo e diffusione
sottosuperficiale sono in scala reale.
"""
import argparse
import hashlib
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bpy  # noqa: E402
import addon_utils  # noqa: E402

import scolice as SC  # noqa: E402

FPS = 24
FOV_V = math.radians(30)
CACHE = os.path.join(HERE, 'cache')

# i tre scolici in fila, alla stessa scala: dall'armato, al rostello inerme, a nessun rostello
ORDINE = ('solium', 'asiatica', 'saginata')
PASSO = 1.5                     # mm fra gli assi
POS_X = {s: (i - 1) * PASSO for i, s in enumerate(ORDINE)}


def smoother(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6 * x - 15) + 10)


def lerp(a, b, t):
    return a + (b - a) * t


def dir_from(az, el):
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


# ------------------------------------------------------------------ mesh

def make_mesh(name, V, faces, smooth=True):
    """faces: array (n, k) oppure lista di array con k diversi (quad e triangoli)."""
    if not isinstance(faces, (list, tuple)):
        faces = [faces]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set('co', np.asarray(V, np.float32).ravel())
    loops = np.concatenate([np.asarray(f, np.int32).ravel() for f in faces])
    sizes = np.concatenate([np.full(len(f), f.shape[1], np.int32) for f in faces])
    me.loops.add(len(loops))
    me.loops.foreach_set('vertex_index', loops)
    me.polygons.add(len(sizes))
    me.polygons.foreach_set('loop_start', np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
    me.update(calc_edges=True)
    if smooth:
        me.shade_smooth()
    return me



def add_point_attr(me, name, values):
    values = np.asarray(values, np.float32)
    if values.ndim == 2:
        a = me.attributes.new(name, 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set('vector', values.ravel())
    else:
        a = me.attributes.new(name, 'FLOAT', 'POINT')
        a.data.foreach_set('value', values)


def cached(name, src_files, fn):
    """Calcola fn() una volta e la conserva in cache/, legata al sorgente."""
    os.makedirs(CACHE, exist_ok=True)
    h = hashlib.sha1()
    for f in src_files:
        h.update(open(os.path.join(HERE, f), 'rb').read())
    path = os.path.join(CACHE, f'{name}_{h.hexdigest()[:10]}.npz')
    if os.path.exists(path):
        d = np.load(path)
        return {k: d[k] for k in d.files}
    out = fn()
    np.savez_compressed(path, **out)
    return out



# ------------------------------------------------------------------ materiali

def node(nt, kind, loc, **props):
    n = nt.nodes.new(kind)
    n.location = loc
    for k, v in props.items():
        setattr(n, k, v)
    return n


def mix_rgb(nt, loc, fac, a, b):
    m = node(nt, 'ShaderNodeMix', loc, data_type='RGBA')
    nt.links.new(fac, m.inputs[0])
    if isinstance(a, tuple):
        m.inputs[6].default_value = a
    else:
        nt.links.new(a, m.inputs[6])
    if isinstance(b, tuple):
        m.inputs[7].default_value = b
    else:
        nt.links.new(b, m.inputs[7])
    return m.outputs[2]


def math_node(nt, loc, op, a, b=None):
    m = node(nt, 'ShaderNodeMath', loc, operation=op)
    for i, x in enumerate([a, b]):
        if x is None:
            continue
        if isinstance(x, (int, float)):
            m.inputs[i].default_value = x
        else:
            nt.links.new(x, m.inputs[i])
    return m.outputs[0]


def lerp_node(nt, loc, fac, a, b):
    """a·(1−fac) + b·fac, con a e b costanti o prese."""
    m = node(nt, 'ShaderNodeMix', loc, data_type='FLOAT')
    nt.links.new(fac, m.inputs[0])
    for i, x in ((2, a), (3, b)):
        if isinstance(x, (int, float)):
            m.inputs[i].default_value = x
        else:
            nt.links.new(x, m.inputs[i])
    return m.outputs[0]


def map_range(nt, loc, x, a, b, interp='SMOOTHSTEP'):
    m = node(nt, 'ShaderNodeMapRange', loc, interpolation_type=interp)
    nt.links.new(x, m.inputs['Value'])
    m.inputs['From Min'].default_value = a
    m.inputs['From Max'].default_value = b
    return m.outputs['Result']


P = {   # parametri del tessuto (colori lineari)
    # parenchima più grigio e traslucido, utero bianco opaco: i rami si leggono per trasparenza
    'paren': (0.68, 0.66, 0.60, 1),
    'uterus': (0.93, 0.92, 0.89, 1),     # utero pieno di uova: bianco latte, opaco
    'organs': (0.80, 0.74, 0.58, 1),     # organi delle mature: appena più gialli
    'sss_radius': (1.0, 0.62, 0.38),
    'sss_scale_paren': 0.5,              # mm: il tessuto sottile lascia passare la luce
    'sss_scale_uterus': 0.12,
    'rough': 0.48,                       # base quasi opaca: il lucido lo dà solo il velo umido
    'coat': 0.65, 'coat_rough': 0.04,    # velo di muco: riflessi netti, da tessuto bagnato
    'sheen': 0.05, 'sheen_rough': 0.45,
    'bump': 0.012,                       # mm
    'micro': 0.03,                       # mm: profondità della micro-rugosità
    # testa (scolice e collo): meno traslucida, meno lucida, vellutata
    'sss_scale_testa': 0.11, 'sss_scale_ventosa': 0.06,
    # velo di muco più spesso sulla testa: riflessi netti che rompono l'aspetto di cera
    'rough_testa': 0.36, 'coat_testa': 1.0, 'coat_ior_testa': 1.5, 'sheen_testa': 0.06,
    'tinta_testa': (0.66, 0.63, 0.56, 1), # testa appena più scura e grigia del nastro: i riflessi si leggono
    'muscolo': (0.66, 0.61, 0.52, 1),     # parete delle ventose: muscolo, più denso e giallo
    'cavita': (0.55, 0.53, 0.50, 1),      # fondo della cavità (in ombra, moltiplica)
}


def tissue_material(atlas_img):
    mat = bpy.data.materials.new('tegumento')
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = node(nt, 'ShaderNodeOutputMaterial', (1400, 0))
    bsdf = node(nt, 'ShaderNodeBsdfPrincipled', (1100, 0), subsurface_method='RANDOM_WALK')
    nt.links.new(bsdf.outputs[0], out.inputs[0])

    attr_m = node(nt, 'ShaderNodeAttribute', (-900, 300), attribute_name='maturita')
    attr_g = node(nt, 'ShaderNodeAttribute', (-900, 100), attribute_name='giunz')
    uv = node(nt, 'ShaderNodeUVMap', (-900, -100), uv_map='atlante')
    tex = node(nt, 'ShaderNodeTexImage', (-700, -100), image=atlas_img, interpolation='Linear')
    nt.links.new(uv.outputs[0], tex.inputs[0])
    sep = node(nt, 'ShaderNodeSeparateColor', (-450, -100))
    nt.links.new(tex.outputs['Color'], sep.inputs[0])

    m = attr_m.outputs['Fac']
    grav = map_range(nt, (-450, 400), m, 0.74, 0.86)
    matr = math_node(nt, (-250, 300), 'MULTIPLY', map_range(nt, (-450, 250), m, 0.30, 0.48),
                     math_node(nt, (-450, 150), 'SUBTRACT', 1.0, grav))
    # utero delle gravide: bianco latte diffuso, i rami appena più chiari (visti per trasparenza)
    rami = map_range(nt, (-500, -50), sep.outputs[0], 0.08, 0.75)
    ut = math_node(nt, (-200, 0), 'MULTIPLY', grav,
                   math_node(nt, (-300, -50), 'ADD', math_node(nt, (-400, -50), 'MULTIPLY', rami, 0.55), 0.15))
    org = math_node(nt, (-200, -150), 'MULTIPLY', sep.outputs[1], matr)

    # variazioni lente di colore
    tc = node(nt, 'ShaderNodeAttribute', (-900, -400), attribute_name='riposo')
    nz = node(nt, 'ShaderNodeTexNoise', (-700, -400))
    nz.inputs['Scale'].default_value = 0.35
    nz.inputs['Detail'].default_value = 3.0
    nt.links.new(tc.outputs['Vector'], nz.inputs['Vector'])
    vari = map_range(nt, (-450, -400), nz.outputs['Fac'], 0.3, 0.7, 'LINEAR')

    col = mix_rgb(nt, (100, 200), ut, P['paren'], P['uterus'])
    col = mix_rgb(nt, (300, 200), math_node(nt, (100, 0), 'MULTIPLY', org, 0.45), col, P['organs'])
    # solco fra proglottidi un poco più scuro, macchie lente
    dark = math_node(nt, (300, 0), 'SUBTRACT', 1.0, math_node(nt, (100, -100), 'MULTIPLY', attr_g.outputs['Fac'], 0.08))
    tono = node(nt, 'ShaderNodeAttribute', (-900, -250), attribute_name='tono')
    tvar = math_node(nt, (100, -350), 'MULTIPLY', tono.outputs['Fac'], 0.12)
    nzm = node(nt, 'ShaderNodeTexNoise', (-700, -600))
    nzm.inputs['Scale'].default_value = 1.4
    nzm.inputs['Detail'].default_value = 4.0
    nt.links.new(tc.outputs['Vector'], nzm.inputs['Vector'])
    # marezzatura: il tessuto vero non ha mai un bianco uniforme
    dark = math_node(nt, (400, 50), 'MULTIPLY', dark,
                     math_node(nt, (300, 100), 'ADD', 0.88, math_node(nt, (200, 100), 'MULTIPLY', nzm.outputs['Fac'], 0.22)))
    shade = math_node(nt, (500, 0), 'MULTIPLY', dark,
                      math_node(nt, (300, -200), 'ADD', math_node(nt, (200, -300), 'ADD', 0.86, tvar),
                                math_node(nt, (100, -250), 'MULTIPLY', vari, 0.16)))
    cm = node(nt, 'ShaderNodeMix', (850, 200), data_type='RGBA', blend_type='MULTIPLY')
    cm.inputs[0].default_value = 1.0
    nt.links.new(col, cm.inputs[6])
    comb = node(nt, 'ShaderNodeCombineColor', (700, 0))
    for i in range(3):
        nt.links.new(shade, comb.inputs[i])
    nt.links.new(comb.outputs[0], cm.inputs[7])
    # testa: la parete delle ventose è muscolo compatto (appena più giallo e opaco),
    # il fondo della cavità resta in ombra
    testa = node(nt, 'ShaderNodeAttribute', (-900, -700), attribute_name='testa').outputs['Fac']
    ven = node(nt, 'ShaderNodeAttribute', (-900, -850), attribute_name='ventosa').outputs['Fac']
    cav = node(nt, 'ShaderNodeAttribute', (-900, -1000), attribute_name='cavita').outputs['Fac']
    c_tst = mix_rgb(nt, (900, 300), math_node(nt, (800, 400), 'MULTIPLY', testa, 0.5), cm.outputs[2], P['tinta_testa'])
    c_ven = mix_rgb(nt, (1000, 300), math_node(nt, (900, 400), 'MULTIPLY', ven, 0.7), c_tst, P['muscolo'])
    c_cav = node(nt, 'ShaderNodeMix', (1100, 300), data_type='RGBA', blend_type='MULTIPLY')
    nt.links.new(math_node(nt, (1000, 450), 'MULTIPLY', cav, 0.75), c_cav.inputs[0])
    nt.links.new(c_ven, c_cav.inputs[6])
    c_cav.inputs[7].default_value = P['cavita']
    nt.links.new(c_cav.outputs[2], bsdf.inputs['Base Color'])

    # diffusione sotto la superficie (random walk, costosa nel tessuto spesso) solo dove
    # l'immagine è a fuoco: dove il cerchio di confusione supera ~10 px resta il diffuso
    # semplice, indistinguibile sotto quella sfocatura. 'fuoco' e 'coc_k' sono aggiornati
    # a ogni fotogramma (aggiorna): raggio di sfocatura in px = coc_k · |1 − fuoco/z|
    fuoco = node(nt, 'ShaderNodeValue', (-300, -1300)); fuoco.name = 'fuoco'
    fuoco.outputs[0].default_value = 100.0
    coc_k = node(nt, 'ShaderNodeValue', (-300, -1400)); coc_k.name = 'coc_k'
    coc_k.outputs[0].default_value = 0.0
    camd = node(nt, 'ShaderNodeCameraData', (-300, -1500))
    rel = math_node(nt, (-100, -1400), 'ABSOLUTE',
                    math_node(nt, (-150, -1450), 'SUBTRACT', 1.0,
                              math_node(nt, (-200, -1450), 'DIVIDE', fuoco.outputs[0], camd.outputs['View Z Depth'])))
    coc = math_node(nt, (0, -1400), 'MULTIPLY', rel, coc_k.outputs[0])
    no_sss = map_range(nt, (100, -1400), coc, 4.0, 10.0)
    sfocato = no_sss
    # anche la luce rimbalzata da un tratto all'altro del verme (raggi non di camera)
    # usa il diffuso semplice: è luce morbida, la differenza non si vede
    lp = node(nt, 'ShaderNodeLightPath', (-100, -1600))
    no_sss = math_node(nt, (150, -1500), 'MAXIMUM', no_sss,
                       math_node(nt, (50, -1600), 'SUBTRACT', 1.0, lp.outputs['Is Camera Ray']))
    nt.links.new(math_node(nt, (200, -1400), 'SUBTRACT', 1.0, no_sss), bsdf.inputs['Subsurface Weight'])
    # visto direttamente, il diffuso semplice viene un po' più caldo della diffusione:
    # compensa (misurato sui fotogrammi); per la luce rimbalzata non serve
    comp = node(nt, 'ShaderNodeMix', (1200, 300), data_type='RGBA', blend_type='MULTIPLY')
    nt.links.new(sfocato, comp.inputs[0])
    nt.links.new(c_cav.outputs[2], comp.inputs[6])
    comp.inputs[7].default_value = (0.85, 0.93, 0.98, 1)
    nt.links.new(comp.outputs[2], bsdf.inputs['Base Color'])
    bsdf.inputs['Subsurface Radius'].default_value = P['sss_radius']
    sc_scale = math_node(nt, (700, -300), 'ADD', P['sss_scale_paren'],
                         math_node(nt, (500, -300), 'MULTIPLY', ut, P['sss_scale_uterus'] - P['sss_scale_paren']))
    # testa e collo: tessuto denso, la luce entra poco (non deve sembrare cera);
    # la parete delle ventose ancora meno
    sc_scale = lerp_node(nt, (850, -300), testa, sc_scale, P['sss_scale_testa'])
    sc_scale = lerp_node(nt, (950, -300), ven, sc_scale, P['sss_scale_ventosa'])
    nt.links.new(sc_scale, bsdf.inputs['Subsurface Scale'])
    nt.links.new(lerp_node(nt, (950, -400), testa, P['rough'], P['rough_testa']), bsdf.inputs['Roughness'])
    # velo di muco a chiazze: dove è più spesso è anche più liscio (riflessi netti),
    # altrove il tegumento è appena opaco; niente lucido uniforme da lattice
    nzc = node(nt, 'ShaderNodeTexNoise', (500, -1000))
    nzc.inputs['Scale'].default_value = 1.2
    nzc.inputs['Detail'].default_value = 3.0
    nt.links.new(tc.outputs['Vector'], nzc.inputs['Vector'])
    umido = map_range(nt, (650, -1000), nzc.outputs['Fac'], 0.38, 0.62)
    coat_b = math_node(nt, (800, -1000), 'ADD', 0.30, math_node(nt, (700, -1050), 'MULTIPLY', umido, 0.6))
    nt.links.new(lerp_node(nt, (950, -450), testa, coat_b, P['coat_testa']), bsdf.inputs['Coat Weight'])
    nt.links.new(math_node(nt, (800, -1100), 'SUBTRACT', 0.22, math_node(nt, (700, -1100), 'MULTIPLY', umido, 0.19)),
                 bsdf.inputs['Coat Roughness'])
    nt.links.new(lerp_node(nt, (950, -550), testa, 1.33, P['coat_ior_testa']), bsdf.inputs['Coat IOR'])
    nt.links.new(lerp_node(nt, (950, -500), testa, P['sheen'], P['sheen_testa']), bsdf.inputs['Sheen Weight'])
    bsdf.inputs['Sheen Roughness'].default_value = P['sheen_rough']
    bsdf.inputs['IOR'].default_value = 1.40

    # grana fine: rughe e irregolarità del tegumento
    nz2 = node(nt, 'ShaderNodeTexNoise', (500, -600))
    nz2.inputs['Scale'].default_value = 28.0
    nz2.inputs['Detail'].default_value = 2.0     # più fine di un pixel quasi sempre: basta poco
    nz2.inputs['Roughness'].default_value = 0.55
    nt.links.new(tc.outputs['Vector'], nz2.inputs['Vector'])
    bump = node(nt, 'ShaderNodeBump', (850, -500))
    bump.inputs['Strength'].default_value = 1.0
    bump.inputs['Distance'].default_value = P['bump']
    nz3 = node(nt, 'ShaderNodeTexNoise', (500, -800))
    nz3.inputs['Scale'].default_value = 140.0
    nz3.inputs['Detail'].default_value = 4.0
    nt.links.new(tc.outputs['Vector'], nz3.inputs['Vector'])
    # rughe trasversali sottili e irregolari (passo ~0.2 mm) sul nastro
    wv = node(nt, 'ShaderNodeTexWave', (500, -1200), wave_type='BANDS', bands_direction='Z')
    wv.inputs['Scale'].default_value = 1.1
    wv.inputs['Distortion'].default_value = 14.0
    wv.inputs['Detail'].default_value = 2.0
    nt.links.new(tc.outputs['Vector'], wv.inputs['Vector'])
    nastro = math_node(nt, (550, -1300), 'SUBTRACT', 1.0, testa)
    alt = math_node(nt, (700, -650), 'ADD', math_node(nt, (600, -650), 'MULTIPLY', nz2.outputs['Fac'], 0.5),
                    math_node(nt, (650, -800), 'MULTIPLY', nz3.outputs['Fac'], math_node(nt, (550, -900), 'MULTIPLY', testa, 0.35)))
    alt = math_node(nt, (750, -1200), 'ADD', alt,
                    math_node(nt, (650, -1200), 'MULTIPLY', wv.outputs['Fac'], math_node(nt, (600, -1300), 'MULTIPLY', nastro, 0.15)))
    # i rami dell'utero pieni di uova sollevano appena il tegumento
    alt = math_node(nt, (800, -1300), 'ADD', alt, math_node(nt, (700, -1350), 'MULTIPLY', ut, 0.5))
    nt.links.new(alt, bump.inputs['Height'])

    # micro-rugosità del tegumento (solo sul nastro; la testa ha le sue grinze):
    # rete di solchi sottili allungati di traverso (celle ~0.15 × 0.35 mm) e granulosità
    # (~0.08 mm), visibile nei primi piani; da lontano diventa una ruvidità diffusa
    sxyz = node(nt, 'ShaderNodeSeparateXYZ', (100, -1600))
    nt.links.new(tc.outputs['Vector'], sxyz.inputs[0])
    cxz = node(nt, 'ShaderNodeCombineXYZ', (200, -1600))        # (larghezza, lunghezza, 0)
    nt.links.new(sxyz.outputs['X'], cxz.inputs['X'])
    nt.links.new(sxyz.outputs['Z'], cxz.inputs['Y'])
    vsc = node(nt, 'ShaderNodeVectorMath', (300, -1600), operation='MULTIPLY')
    nt.links.new(cxz.outputs[0], vsc.inputs[0])
    vsc.inputs[1].default_value = (0.45, 1.4, 0.0)
    nzd = node(nt, 'ShaderNodeTexNoise', (300, -1750))
    nzd.inputs['Scale'].default_value = 3.0
    nzd.inputs['Detail'].default_value = 2.0
    nt.links.new(tc.outputs['Vector'], nzd.inputs['Vector'])
    vdist = node(nt, 'ShaderNodeVectorMath', (450, -1650), operation='MULTIPLY_ADD')
    nt.links.new(nzd.outputs['Color'], vdist.inputs[0])
    vdist.inputs[1].default_value = (0.12, 0.12, 0.0)
    nt.links.new(vsc.outputs[0], vdist.inputs[2])
    # 2D sul piano (larghezza, lunghezza) del sistema di riposo: costa un terzo del 3D
    # e le due facce non si vedono mai insieme
    vor = node(nt, 'ShaderNodeTexVoronoi', (600, -1600), feature='DISTANCE_TO_EDGE', voronoi_dimensions='2D')
    vor.inputs['Scale'].default_value = 6.0
    vor.inputs['Randomness'].default_value = 1.0
    nt.links.new(vdist.outputs[0], vor.inputs['Vector'])
    solchi = map_range(nt, (750, -1600), vor.outputs['Distance'], 0.0, 0.22)       # 0 nel solco
    grana = node(nt, 'ShaderNodeTexNoise', (600, -1800))
    grana.inputs['Scale'].default_value = 12.0
    grana.inputs['Detail'].default_value = 3.0
    grana.inputs['Roughness'].default_value = 0.6
    nt.links.new(tc.outputs['Vector'], grana.inputs['Vector'])
    micro = math_node(nt, (900, -1650), 'ADD', math_node(nt, (850, -1600), 'MULTIPLY', solchi, 0.65),
                      math_node(nt, (850, -1750), 'MULTIPLY', grana.outputs['Fac'], 0.45))
    bump_m = node(nt, 'ShaderNodeBump', (1000, -1600))
    bump_m.inputs['Distance'].default_value = P['micro']
    nt.links.new(math_node(nt, (950, -1700), 'MULTIPLY', micro, nastro), bump_m.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], bump_m.inputs['Normal'])
    nt.links.new(bump_m.outputs['Normal'], bsdf.inputs['Normal'])
    # il velo umido segue la grana e in più ha un suo rilievo minuto (~0.2 mm): i riflessi
    # si spezzano in tanti punti invece di stendersi in grandi bande lisce come sulla gomma
    nzw = node(nt, 'ShaderNodeTexNoise', (850, -800))
    nzw.inputs['Scale'].default_value = 5.0
    nzw.inputs['Detail'].default_value = 4.0
    nzw.inputs['Roughness'].default_value = 0.6
    nt.links.new(tc.outputs['Vector'], nzw.inputs['Vector'])
    # ...ma solo dove quel rilievo è più grande di un pixel. Nel campo largo un pixel copre
    # ~0,08 mm e i solchi del velo sono sotto-pixel: i riflessi stretti del velo sulle loro
    # pendenze si accendevano e spegnevano a ogni minimo spostamento della camera
    # (sfarfallio). Lì il velo usa solo il rilievo grande; il diffuso tiene la micro-rugosità.
    # 'px_k' (aggiorna) = mm per pixel a 1 mm di distanza
    px_k = node(nt, 'ShaderNodeValue', (500, -1900)); px_k.name = 'px_k'
    px_k.outputs[0].default_value = 2 * math.tan(FOV_V / 2) / 1080
    px_mm = math_node(nt, (600, -1900), 'MULTIPLY', camd.outputs['View Z Depth'], px_k.outputs[0])
    nitido = math_node(nt, (700, -1900), 'SUBTRACT', 1.0, map_range(nt, (650, -1950), px_mm, 0.012, 0.03))
    bump_mc = node(nt, 'ShaderNodeBump', (1000, -1800))
    bump_mc.inputs['Distance'].default_value = P['micro']
    nt.links.new(math_node(nt, (950, -1850), 'MULTIPLY', math_node(nt, (900, -1850), 'MULTIPLY', micro, nastro),
                           nitido), bump_mc.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], bump_mc.inputs['Normal'])
    bump2 = node(nt, 'ShaderNodeBump', (1000, -700))
    bump2.inputs['Distance'].default_value = 0.02
    nt.links.new(math_node(nt, (950, -850), 'MULTIPLY', math_node(nt, (900, -900), 'MULTIPLY', nzw.outputs['Fac'], nastro),
                           nitido), bump2.inputs['Height'])
    nt.links.new(bump_mc.outputs['Normal'], bump2.inputs['Normal'])
    nt.links.new(bump2.outputs['Normal'], bsdf.inputs['Coat Normal'])
    return mat


def hook_material():
    mat = bpy.data.materials.new('uncini')
    mat.use_nodes = True
    nt = mat.node_tree
    b = nt.nodes.get('Principled BSDF')
    # uncini freschi: giallo-bruno pallido, rifrangenti, un po' traslucidi (non oro)
    b.inputs['Base Color'].default_value = (0.55, 0.40, 0.20, 1)
    b.inputs['Roughness'].default_value = 0.22
    b.inputs['Subsurface Weight'].default_value = 0.65
    b.inputs['Subsurface Radius'].default_value = (1.0, 0.70, 0.40)
    b.inputs['Subsurface Scale'].default_value = 0.02
    b.inputs['Coat Weight'].default_value = 0.5
    b.inputs['Coat Roughness'].default_value = 0.08
    b.inputs['IOR'].default_value = 1.55
    return mat


def world():
    w = bpy.data.worlds.new('nero')
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = node(nt, 'ShaderNodeOutputWorld', (600, 0))
    lp = node(nt, 'ShaderNodeLightPath', (0, 200))
    bg_cam = node(nt, 'ShaderNodeBackground', (200, 100))
    bg_cam.inputs['Color'].default_value = (0, 0, 0, 1)
    # per riflessi e luce indiretta: ambiente tenue, più chiaro dall'alto
    tc = node(nt, 'ShaderNodeTexCoord', (-400, -100))
    sep = node(nt, 'ShaderNodeSeparateXYZ', (-200, -100))
    nt.links.new(tc.outputs['Generated'], sep.inputs[0])
    ramp = map_range(nt, (0, -100), sep.outputs['Z'], -0.2, 1.0, 'LINEAR')
    bg = node(nt, 'ShaderNodeBackground', (200, -100))
    bg.inputs['Color'].default_value = (0.55, 0.60, 0.68, 1)
    s = math_node(nt, (100, -250), 'MULTIPLY', ramp, 0.05)
    nt.links.new(s, bg.inputs['Strength'])
    mix = node(nt, 'ShaderNodeMixShader', (400, 0))
    nt.links.new(lp.outputs['Is Camera Ray'], mix.inputs[0])
    nt.links.new(bg.outputs[0], mix.inputs[1])
    nt.links.new(bg_cam.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])



# ------------------------------------------------------------------ luci

LIGHTS = {   # direzioni nello spazio camera (x destra, y su, z verso la camera)
    'chiave': dict(d=(-0.55, 0.62, 0.56), col=(1.0, 0.95, 0.88), p=30.0, size=0.35),
    'contro': dict(d=(0.62, 0.42, -0.66), col=(0.88, 0.93, 1.0), p=26.0, size=0.6),
    'contro2': dict(d=(-0.78, -0.22, -0.58), col=(1.0, 0.90, 0.80), p=10.0, size=0.6),
    'riemp': dict(d=(0.75, -0.25, 0.60), col=(0.85, 0.90, 1.0), p=4.0, size=1.2),
}


# ------------------------------------------------------------------ inquadrature

DEG = math.pi / 180
# (bersaglio, azimut, elevazione, distanza, apertura angolare alpha): alpha è il diametro
# del diaframma diviso la distanza di messa a fuoco, come nella solium (0,004 nel campo
# largo, 0,030 nei primi piani sullo scolice)
RIPRESE = {
    # i tre di fronte, appena dall'alto: si vedono due ventose per scolice e l'apice di profilo
    'affiancati': (np.array([0.0, 0.0, 0.36]), -90 * DEG, 14 * DEG, 5.4, 0.018),
    # dall'alto: i tre apici affiancati. Ogni scolice è girato verso la camera (al massimo
    # ~14°), altrimenti la prospettiva sposta il rostello dei due laterali fuori centro
    'apicale': (np.array([0.0, 0.0, 0.80]), -90 * DEG, 88 * DEG, 5.2, 0.016),
}
ORIENTATE = {'apicale'}


def ripresa_primo(specie, az=-100 * DEG):
    """Primo piano sull'apice di uno scolice (stessa inquadratura per le tre specie)."""
    return (np.array([POS_X[specie], 0.0, 0.68]), az, 34 * DEG, 2.9, 0.030)


def ripresa(nome):
    if nome.startswith('primo_'):
        return ripresa_primo(nome[6:])
    return RIPRESE[nome]


def interp(a, b, u):
    """Fra due inquadrature: distanza in scala logaritmica, il resto lineare."""
    e = smoother(u)
    return (a[0] + (b[0] - a[0]) * e, lerp(a[1], b[1], e), lerp(a[2], b[2], e),
            math.exp(lerp(math.log(a[3]), math.log(b[3]), e)), math.exp(lerp(math.log(a[4]), math.log(b[4]), e)))


def prova_giro(nome, t):
    """Movimento lento per il controllo dello sfarfallio, alla velocità prevista per i primi
    piani (2,4° di azimut al secondo) con una leggera spinta in avanti."""
    tg, az, el, d, al = ripresa(nome)
    return tg, az + 2.4 * DEG * t, el, d * (1 - 0.01 * t), al


# ------------------------------------------------------------------ regia (32 s)
#  0–11 s   i tre insieme: carrellata in avanti di fronte, poi la camera sale fino alla vista
#           dall'alto e gli scolici si girano appena verso di lei
# 11–12,5 s fermo sui tre apici (un solo fotogramma, ripetuto)
# 12,5–28,5 s primo piano dell'apice, stessa inquadratura per le tre specie, giro lento continuo;
#           dissolvenze di 1 s centrate a 13 (dai tre), 18, 23 e 28 s (di nuovo ai tre)
# 28,5–32 s fermo sui tre apici (lo stesso fotogramma), per le etichette
DURATA = 32.0
N_FOTOGRAMMI = int(DURATA * FPS)
T_SALITA = 11.0
PRIMI = (('solium', 12.5, 18.5), ('asiatica', 17.5, 23.5), ('saginata', 22.5, 28.5))
DISSOLVENZE = (13.0, 18.0, 23.0, 28.0)


def regia_tre(t):
    """Camera e orientamento degli scolici nel tratto con i tre insieme (t < T_SALITA)."""
    tg, az, el, d, al = RIPRESE['affiancati']
    a0 = (tg, az - 4 * DEG, el, d * 1.10, al)
    a1 = (tg, az, el + 2 * DEG, d, al)
    top = RIPRESE['apicale']
    p = smoother(min(1.0, max(0.0, t / T_SALITA)))       # velocità continua su tutto il tratto
    k = 0.3
    if p < k:
        return _lin(a0, a1, p / k), 0.0
    u = (p - k) / (1 - k)
    return _lin(a1, top, u), smoother(u)


def _lin(a, b, u):
    return (a[0] + (b[0] - a[0]) * u, lerp(a[1], b[1], u), lerp(a[2], b[2], u),
            math.exp(lerp(math.log(a[3]), math.log(b[3]), u)), math.exp(lerp(math.log(a[4]), math.log(b[4]), u)))


def regia_primo(t):
    """Primo piano sull'apice (la specie mostrata sta al centro): giro lento e leggera spinta."""
    tg, az, el, d, al = ripresa_primo('asiatica', az=-118 * DEG)
    u = (t - 12.5) / 16.0
    return tg, az + 38 * DEG * u, el, d * (1.04 - 0.08 * u), al


def strati(f):
    """Gli strati che compongono il fotogramma f: lista di (nome, peso). 'tre' = i tre
    insieme; 'fermo' = il fotogramma fisso dall'alto; le specie = primo piano.
    I cambi di inquadratura passano dal nero: nel secondo di sovrapposizione la prima
    immagine si spegne nel primo mezzo secondo e la seconda si accende nel secondo."""
    t = f / FPS
    out = []
    if t < T_SALITA:
        return [('tre', 1.0)]
    lin = {}
    for s, a, b in PRIMI:
        if a <= t < b:
            lin[s] = min(1.0, (t - a) / 1.0, (b - t) / 1.0)
    fermo = max(0.0, 1.0 - 2.0 * sum(lin.values()))
    if fermo > 0:
        out.append(('fermo', fermo))
    out += [(s, 2.0 * v - 1.0) for s, v in lin.items() if v > 0.5]
    return out


# ------------------------------------------------------------------ scena

class Confronto:
    def __init__(self, campioni=48, res=(1920, 1080)):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        addon_utils.enable('cycles', default_set=True)
        sc = bpy.context.scene
        self.sc = sc
        sc.unit_settings.system = 'METRIC'
        sc.unit_settings.scale_length = 0.001
        sc.unit_settings.length_unit = 'MILLIMETERS'
        sc.render.fps = FPS
        sc.frame_start = 0

        # il materiale del tessuto vuole l'atlante degli organi: qui non c'è (maturità < 0 su
        # tutta la testa, quindi utero e organi pesano zero); un'immagine nera ne prende il posto
        atlas = bpy.data.images.new('atlante', 4, 4, float_buffer=False)
        atlas.pixels.foreach_set(np.tile([0.0, 0.0, 0.0, 1.0], 16).astype(np.float32))
        atlas.colorspace_settings.name = 'Non-Color'
        self.tessuto = tissue_material(atlas)
        hooks_m = hook_material()

        self.teste = {}
        self.uncini = None
        ill = bpy.data.collections.new('illuminati')
        for k, s in enumerate(ORDINE):
            SC.imposta(s)
            geo = cached(f'scolice_{s}', ['scolice.py'], self._scolice_geo)
            V, F = geo['V'], geo['F']
            me = make_mesh(f'scolice_{s}', V, [F])
            me.uv_layers.new(name='atlante')
            n = len(V)
            add_point_attr(me, 'maturita', np.full(n, -0.02))
            add_point_attr(me, 'giunz', np.zeros(n))
            add_point_attr(me, 'tono', np.full(n, 0.5))
            add_point_attr(me, 'testa', np.ones(n))
            ven, cav = SC.pesi_ventose(V)
            add_point_attr(me, 'ventosa', ven)
            add_point_attr(me, 'cavita', cav)
            # coordinate di riposo: le stesse della solium, spostate per ogni individuo
            # (altrimenti le macchie lente del colore sarebbero identiche sui tre)
            add_point_attr(me, 'riposo', V + np.array([7.3, 3.1, 5.9]) * k)
            me.materials.append(self.tessuto)
            ob = bpy.data.objects.new(f'scolice_{s}', me)
            ob.location = (POS_X[s], 0.0, 0.0)
            sc.collection.objects.link(ob)
            ill.objects.link(ob)
            self.teste[s] = ob
            if s == 'solium':
                hV, hF = SC.corona()
                hme = make_mesh('uncini', hV, hF)
                hme.materials.append(hooks_m)
                ho = bpy.data.objects.new('uncini', hme)
                ho.parent = ob
                sc.collection.objects.link(ho)
                ill.objects.link(ho)
                sub = ho.modifiers.new('suddivisione', 'SUBSURF')
                sub.levels = 1; sub.render_levels = 1
                self.uncini = ho
        world()
        self._luci(ill)
        self._camera()
        self._render(campioni, res)

    @staticmethod
    def _scolice_geo():
        t = time.time()
        V, F = SC.poligonizza()
        V = SC.proietta(V)
        print(f'  scolice: {len(V)} vertici, {len(F)} triangoli in {time.time() - t:.1f} s', flush=True)
        return dict(V=V, F=F)

    def _luci(self, ill):
        self.lights = {}
        for name, L in LIGHTS.items():
            ld = bpy.data.lights.new(name, 'AREA')
            ld.shape = 'DISK'
            ld.color = L['col']
            ob = bpy.data.objects.new(name, ld)
            self.sc.collection.objects.link(ob)
            ob.light_linking.receiver_collection = ill
            self.lights[name] = (ob, L)

    def _camera(self):
        cd = bpy.data.cameras.new('camera')
        cd.sensor_fit = 'VERTICAL'
        cd.sensor_height = 24.0
        cd.lens = 12.0 / math.tan(FOV_V / 2)
        cd.dof.use_dof = True
        cam = bpy.data.objects.new('camera', cd)
        cam.rotation_mode = 'QUATERNION'
        self.sc.collection.objects.link(cam)
        self.sc.camera = cam
        self.cam = cam

    def _render(self, campioni, res):
        sc = self.sc
        sc.render.engine = 'CYCLES'
        cy = sc.cycles
        cy.device = 'CPU'
        cy.samples = campioni
        cy.use_adaptive_sampling = True
        cy.adaptive_threshold = 0.025
        cy.use_denoising = True
        cy.denoiser = 'OPENIMAGEDENOISE'
        cy.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
        cy.denoising_prefilter = 'ACCURATE'
        cy.max_bounces = 8
        cy.diffuse_bounces = 1
        cy.glossy_bounces = 2
        cy.transmission_bounces = 6
        cy.transparent_max_bounces = 8
        cy.volume_bounces = 0
        cy.caustics_reflective = False
        cy.caustics_refractive = False
        cy.sample_clamp_indirect = 4.0
        sc.render.resolution_x, sc.render.resolution_y = res
        sc.render.resolution_percentage = 100
        sc.render.use_persistent_data = True
        sc.render.use_motion_blur = False
        sc.render.image_settings.file_format = 'PNG'
        sc.render.image_settings.color_depth = '16'
        sc.view_settings.view_transform = 'AgX'
        sc.view_settings.exposure = 0.0

    # ..................................................... per ogni fotogramma
    def mostra(self, solo=None, dove=None):
        """solo: una specie sola (le altre nascoste); dove: la sposta nella posizione di
        un'altra (per le dissolvenze sulla stessa inquadratura)."""
        for s, ob in self.teste.items():
            vis = solo is None or s == solo
            ob.hide_render = not vis
            ob.location = (POS_X[dove if (dove and s == solo) else s], 0.0, 0.0)
        if self.uncini is not None:
            self.uncini.hide_render = self.teste['solium'].hide_render

    def orienta(self, peso=1.0):
        """Gira ogni scolice (attorno alla base del tratto di collo) perché il suo asse punti
        verso la camera; peso 0 = tutti dritti."""
        from mathutils import Vector, Quaternion
        cam = np.array(self.cam.location)
        for ob in self.teste.values():
            c = np.array(ob.location) + np.array([0.0, 0.0, 0.42])
            v = cam - c; v /= np.linalg.norm(v)
            q = Vector((0.0, 0.0, 1.0)).rotation_difference(Vector(v))
            ob.rotation_mode = 'QUATERNION'
            ob.rotation_quaternion = Quaternion().slerp(q, peso)

    def inquadra(self, target, az, el, d, alpha):
        from mathutils import Matrix, Vector
        pos = target + dir_from(az, el) * d
        fwd = target - pos; fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        R = Matrix(((right[0], up[0], -fwd[0]), (right[1], up[1], -fwd[1]), (right[2], up[2], -fwd[2])))
        cam = self.cam
        cam.location = pos
        cam.rotation_quaternion = R.to_quaternion()
        cd = cam.data
        cd.dof.focus_distance = float(d)
        # Cycles calcola il diaframma in metri (ignora scale_length): apertura in mm -> lens·1e-3/A
        cd.dof.aperture_fstop = cd.lens * 1e-3 / (alpha * d)
        cd.clip_start = max(0.002, d * 0.01)
        cd.clip_end = d * 4 + 1000
        # sfocatura per lo shader (diffusione sottosuperficiale solo dove è a fuoco)
        nn = self.tessuto.node_tree.nodes
        nn['fuoco'].outputs[0].default_value = d
        nn['coc_k'].outputs[0].default_value = alpha / 2 * self.sc.render.resolution_y / (2 * math.tan(FOV_V / 2))
        nn['px_k'].outputs[0].default_value = 2 * math.tan(FOV_V / 2) / self.sc.render.resolution_y
        # luci solidali con la camera, scalate con l'inquadratura
        view = 2 * d * math.tan(FOV_V / 2) * 16 / 9
        for ob, L in self.lights.values():
            dv = L['d'][0] * right + L['d'][1] * up + L['d'][2] * (-fwd)
            dv /= np.linalg.norm(dv)
            ob.location = target + dv * view * 2.0
            ob.rotation_mode = 'QUATERNION'
            ob.rotation_quaternion = Vector(-dv).to_track_quat('-Z', 'Y')
            ob.data.size = view * L['size']
            ob.data.energy = L['p'] * view * view

    def scatta(self, path):
        self.sc.render.filepath = path
        t1 = time.time()
        bpy.ops.render.render(write_still=True)
        return time.time() - t1


# ------------------------------------------------------------------ comandi

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--anteprima', help='inquadrature separate da virgole: affiancati, apicale, primo_<specie>')
    ap.add_argument('--fotogrammi', help='intervallo a:b')
    ap.add_argument('--prova', help='inquadratura per la sequenza di prova (giro lento)')
    ap.add_argument('--regia', action='store_true', help='rende gli strati della regia (riprende se interrotto)')
    ap.add_argument('--res', default='1920x1080')
    ap.add_argument('--campioni', type=int, default=48)
    ap.add_argument('--out', default=os.path.join(HERE, 'out'))
    a = ap.parse_args()
    res = tuple(int(v) for v in a.res.split('x'))
    t0 = time.time()
    S = Confronto(campioni=a.campioni, res=res)
    print(f'scena pronta in {time.time() - t0:.1f} s', flush=True)
    os.makedirs(a.out, exist_ok=True)
    if a.anteprima:
        for nome in a.anteprima.split(','):
            if nome.startswith('primo_'):
                S.mostra(solo=nome[6:])
            else:
                S.mostra()
            S.inquadra(*ripresa(nome))
            S.orienta(1.0 if nome in ORIENTATE else 0.0)
            el = S.scatta(os.path.join(a.out, f'anteprima_{nome}.png'))
            print(f'{nome}: {el:.1f} s', flush=True)
    if a.regia:
        # ogni strato in una sua cartella; i fotogrammi già fatti si saltano
        base = os.path.join(a.out, 'strati')
        f0, f1 = (int(x) for x in (a.fotogrammi or f'0:{N_FOTOGRAMMI}').split(':'))
        lavori = []
        for f in range(f0, f1):
            for nome, _ in strati(f):
                lavori.append((nome, f))
        fatti = 0; t1 = time.time()
        for nome, f in lavori:
            if nome == 'fermo':
                path = os.path.join(base, 'fermo.png')
            else:
                path = os.path.join(base, nome, f'{f:04d}.png')
            if os.path.exists(path):
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            t = f / FPS
            if nome == 'tre':
                S.mostra()
                cam, peso = regia_tre(t)
                S.inquadra(*cam); S.orienta(peso)
            elif nome == 'fermo':
                S.mostra()
                S.inquadra(*RIPRESE['apicale']); S.orienta(1.0)
            else:
                S.mostra(solo=nome, dove='asiatica')
                S.inquadra(*regia_primo(t)); S.orienta(0.0)
            el = S.scatta(path + '.tmp.png')
            os.replace(path + '.tmp.png', path)
            fatti += 1
            print(f'{nome} {f}: {el:.1f} s  (media {(time.time() - t1) / fatti:.1f} s)', flush=True)
        print('STRATI COMPLETI', flush=True)
    if a.fotogrammi and a.prova:
        fdir = os.path.join(a.out, f'prova_{a.prova}')
        os.makedirs(fdir, exist_ok=True)
        f0, f1 = (int(x) for x in a.fotogrammi.split(':'))
        if a.prova.startswith('primo_'):
            S.mostra(solo=a.prova[6:])
        for f in range(f0, f1):
            path = os.path.join(fdir, f'{f:04d}.png')
            if os.path.exists(path):
                continue
            S.inquadra(*prova_giro(a.prova, f / FPS))
            el = S.scatta(path + '.tmp.png')
            os.replace(path + '.tmp.png', path)
            print(f'fotogramma {f}: {el:.1f} s', flush=True)


if __name__ == '__main__':
    main()
