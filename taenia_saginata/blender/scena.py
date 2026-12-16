"""Scena Blender/Cycles di Taenia saginata e rendering fotogramma per fotogramma.

Stessa scena di T. solium (materiali, luci, colore, micro-rugosità, render) con lo scolice
inerme (niente uncini) e una nuova regia per la parte finale (vista apicale delle ventose).

Uso (con il modulo bpy: pip install bpy numpy scikit-image scipy):
  python scena.py --anteprima 0,9,16,22,29.5 --res 960x540 --campioni 48
  python scena.py --video ../taenia_saginata_cycles.mp4          # tutto, riprende se interrotto
  python scena.py --blend taenia.blend                            # salva la scena (fotogramma 0)

Unità: 1 unità Blender = 1 mm (scale_length 0.001), quindi profondità di campo e
diffusione sottosuperficiale sono in scala reale.
"""
import argparse
import hashlib
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bpy  # noqa: E402
import addon_utils  # noqa: E402

import modello as M  # noqa: E402
import pila as PL  # noqa: E402
import scolice as SC  # noqa: E402
import atlante as AT  # noqa: E402

FPS = 24
DURATION = 30.0
TZ0, TZ1, TEND = 6.5, 17.5, 30.0
TAP = 23.5                      # inizio della vista apicale (fine della rotazione attorno allo scolice)
FOV_V = math.radians(30)
D_CLOSE = 3.6 * M.SC_T          # stessa inquadratura relativa di solium: lo scolice è più grande
CACHE = os.path.join(HERE, 'cache')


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


def zipper(ia, pa, ib, pb):
    """Triangoli fra due anelli chiusi (indici, angoli), per cucire scolice e nastro."""
    oa = np.argsort(pa); ia, pa = ia[oa], pa[oa]
    ob = np.argsort(pb); ib, pb = ib[ob], pb[ob]
    na, nb = len(ia), len(ib)
    ta = np.append(pa, pa[0] + 2 * np.pi); tb = np.append(pb, pb[0] + 2 * np.pi)
    # allinea l'inizio: il secondo anello parte dal vertice più vicino in angolo
    j0 = int(np.argmin(np.abs(((pb - pa[0]) + np.pi) % (2 * np.pi) - np.pi)))
    ib = np.roll(ib, -j0); pb = np.roll(pb, -j0)
    pb = np.where(pb < pb[0], pb + 2 * np.pi, pb)
    if pb[0] > pa[0] + np.pi:
        pb = pb - 2 * np.pi
    tb = np.append(pb, pb[0] + 2 * np.pi)
    tris = []
    i = j = 0
    while i < na or j < nb:
        if j >= nb or (i < na and ta[i + 1] <= tb[j + 1]):
            tris.append((ia[i % na], ia[(i + 1) % na], ib[j % nb])); i += 1
        else:
            tris.append((ia[i % na], ib[(j + 1) % nb], ib[j % nb])); j += 1
    return np.array(tris)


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


def pila(T):
    """Groviglio simulato (pila.py), in cache: dipende solo dal simulatore e dalle proglottidi."""
    h = hashlib.sha1(open(os.path.join(HERE, 'pila.py'), 'rb').read())
    for k in ('w', 'th', 'l'):
        h.update(np.ascontiguousarray(T[k]).tobytes())
    path = os.path.join(CACHE, f'pila_{h.hexdigest()[:10]}.npz')
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        print('simulazione del groviglio (una volta sola, ~15 minuti su 4 core)...', flush=True)
        np.savez_compressed(path, **PL.simula_pila(T))
    d = np.load(path)
    return {k: d[k] for k in d.files}


def strati(sim):
    """Forma del groviglio dopo la separazione degli strati (separa_strati), in cache:
    dipende solo dal risultato della simulazione e da modello.py (~4 minuti risparmiati
    a ogni avvio)."""
    h = hashlib.sha1(open(os.path.join(HERE, 'modello.py'), 'rb').read())
    for k in ('s', 'ht', 'X'):
        h.update(np.ascontiguousarray(sim[k]).tobytes())
    path = os.path.join(CACHE, f'strati_{h.hexdigest()[:10]}.npz')
    if not os.path.exists(path):
        s_q = np.arange(0.3, sim['s'][-1], 0.4)
        X0 = M.separa_strati(sim['s'], sim['X'].astype(float), s_q, np.interp(s_q, sim['s'], sim['ht']))
        np.savez_compressed(path, X0=X0)
    return np.load(path)['X0']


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


# ------------------------------------------------------------------ scena

LIGHTS = {   # direzioni nello spazio camera (x destra, y su, z verso la camera)
    'chiave': dict(d=(-0.55, 0.62, 0.56), col=(1.0, 0.95, 0.88), p=30.0, size=0.35),
    'contro': dict(d=(0.62, 0.42, -0.66), col=(0.88, 0.93, 1.0), p=26.0, size=0.6),
    'contro2': dict(d=(-0.78, -0.22, -0.58), col=(1.0, 0.90, 0.80), p=10.0, size=0.6),
    'riemp': dict(d=(0.75, -0.25, 0.60), col=(0.85, 0.90, 1.0), p=4.0, size=1.2),
}


class Scena:
    def __init__(self, seed=7, campioni=64, res=(1920, 1080), mb=False):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        addon_utils.enable('cycles', default_set=True)
        sc = bpy.context.scene
        self.sc = sc
        sc.unit_settings.system = 'METRIC'
        sc.unit_settings.scale_length = 0.001
        sc.unit_settings.length_unit = 'MILLIMETERS'
        sc.render.fps = FPS
        sc.frame_start = 0
        sc.frame_end = int(DURATION * FPS) - 1

        rng = np.random.default_rng(seed)
        T = M.tabella(rng)
        T['flip'] = T['poreSide'] < 0
        A = M.anelli(T)
        X, Y, Vv = M.sezione(A)
        sim = pila(T)
        D = M.Disposizione(T, sim, strati(sim))
        self.T, self.A, self.X, self.Y, self.D = T, A, X, Y, D

        # ---- atlante
        hsh = hashlib.sha1(open(os.path.join(HERE, 'atlante.py'), 'rb').read()).hexdigest()[:10]
        atlas_path = os.path.join(CACHE, f'atlante_{hsh}.png')
        if not os.path.exists(atlas_path):
            os.makedirs(CACHE, exist_ok=True)
            px = AT.genera()
            img = bpy.data.images.new('atlante', px.shape[1], px.shape[0], float_buffer=False)
            img.pixels.foreach_set(px.ravel())
            img.filepath_raw = atlas_path
            img.file_format = 'PNG'
            img.save()
            bpy.data.images.remove(img)
        atlas = bpy.data.images.load(atlas_path)
        atlas.colorspace_settings.name = 'Non-Color'

        tissue = tissue_material(atlas)
        self.tessuto = tissue

        # ---- strobilo + scolice: un'unica mesh (un solo volume per la diffusione
        #      sottosuperficiale, nessuna intersezione alla giunzione)
        geo = cached('scolice', ['scolice.py', 'modello.py'], self._scolice_geo)
        self.sV = geo['V']
        nS = A['R'] * M.K
        V0, pose0 = M.strobilo_vertici(D, A, X, Y, 0.0)
        Fq = M.facce_anelli(A['R'])
        Ft = geo['F'] + nS
        # cucitura: primo anello del nastro (coordinate della testa) e bordo dello scolice
        ring_local = np.column_stack([X[0] * A['hw'][0], -Y[0] * A['ht'][0]])
        pa = np.arctan2(ring_local[:, 1] / M.NECK_HT, ring_local[:, 0] / M.NECK_HW) % (2 * np.pi)
        loop = geo['loop']
        lb = self.sV[loop]
        pb = np.arctan2(lb[:, 1] / M.NECK_HT, lb[:, 0] / M.NECK_HW) % (2 * np.pi)
        Fb = zipper(np.arange(M.K), pa, loop + nS, pb)
        Vall = np.concatenate([V0, self._scolice_mondo(pose0)])
        # orientamento: normali verso l'esterno rispetto all'asse della testa
        tri = Vall[Fb]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        rad = tri.mean(1) - pose0['pos']
        rad -= (rad @ pose0['z'])[:, None] * pose0['z']
        if (nrm * rad).sum(1).mean() < 0:
            Fb = Fb[:, ::-1]
        me = make_mesh('verme', Vall, [Fq, Ft, Fb])
        uvl = me.uv_layers.new(name='atlante')
        uv = np.zeros((len(Fq) * 4 + len(Ft) * 3 + len(Fb) * 3, 2), np.float32)
        uv[:len(Fq) * 4] = M.uv_atlante(T, A, Vv)
        uvl.data.foreach_set('uv', uv.ravel())
        add_point_attr(me, 'maturita', np.concatenate([np.repeat(A['xm'], M.K), np.full(len(self.sV), -0.02)]))
        add_point_attr(me, 'giunz', np.concatenate([np.repeat(A['giunz'], M.K), np.zeros(len(self.sV))]))
        add_point_attr(me, 'tono', np.concatenate([np.repeat(A['tono'], M.K), np.full(len(self.sV), 0.5)]))
        ven, cav = SC.pesi_ventose(self.sV)
        testa_r = 1 - M.smoothstep(3.0, 12.0, A['s'])      # in solium 2–8 mm: collo più lungo
        add_point_attr(me, 'testa', np.concatenate([np.repeat(testa_r, M.K), np.ones(len(self.sV))]))
        add_point_attr(me, 'ventosa', np.concatenate([np.zeros(nS), ven]))
        add_point_attr(me, 'cavita', np.concatenate([np.zeros(nS), cav]))
        # coordinate di riposo (sistema della testa): la grana della superficie resta
        # attaccata al tessuto anche quando il verme si muove
        rest_s = np.stack([X * A['hw'][:, None], -Y * A['ht'][:, None],
                           np.broadcast_to(-A['s'][:, None], X.shape)], -1).reshape(-1, 3)
        add_point_attr(me, 'riposo', np.concatenate([rest_s, self.sV]))
        me.materials.append(tissue)
        self.strob = bpy.data.objects.new('verme', me)
        sc.collection.objects.link(self.strob)

        # (T. saginata: scolice inerme, niente uncini)

        self._fondo()
        world()
        self._luci()
        self._camera()
        self._render(campioni, res, mb)

    # .................................................................
    @staticmethod
    def _scolice_geo():
        t = time.time()
        V, F = SC.poligonizza()
        V = SC.proietta(V) * M.SC_T          # dalle unità di solium ai millimetri di saginata
        loop = SC.bordo(F)
        print(f'  scolice: {len(V)} vertici, {len(F)} triangoli, bordo {len(loop)} in {time.time() - t:.1f} s', flush=True)
        return dict(V=V, F=F, loop=loop)

    def _scolice_mondo(self, pose):
        V = self.sV
        return (pose['pos'][None] + V[:, 0:1] * pose['x'][None] + V[:, 1:2] * pose['y'][None]
                + V[:, 2:3] * pose['z'][None])

    def _fondo(self):
        """Piano nero e bagnato sotto il mucchio: riflette appena il verme e le luci vicino
        al groviglio, più in là sfuma nel nero (lo sfondo resta nero)."""
        cx, cy = self.D.punti[:, 0].mean(), self.D.punti[:, 1].mean()
        # il mucchio è ~1,37 volte più largo che in solium: il riflesso sfuma più lontano
        kf = 1.37
        R = 2000.0
        z0 = -0.03          # appena sotto: le facce che poggiano non coincidono col piano
        V = np.array([[cx - R, cy - R, z0], [cx + R, cy - R, z0], [cx + R, cy + R, z0], [cx - R, cy + R, z0]], float)
        me = make_mesh('fondo', V, [np.array([[0, 1, 2, 3]])], smooth=False)
        mat = bpy.data.materials.new('fondo')
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = node(nt, 'ShaderNodeOutputMaterial', (800, 0))
        b = node(nt, 'ShaderNodeBsdfPrincipled', (500, 0))
        b.inputs['Base Color'].default_value = (0.004, 0.004, 0.004, 1)
        b.inputs['Roughness'].default_value = 0.22
        b.inputs['IOR'].default_value = 1.33
        tc = node(nt, 'ShaderNodeTexCoord', (-600, 0))
        sub = node(nt, 'ShaderNodeVectorMath', (-400, 0), operation='SUBTRACT')
        nt.links.new(tc.outputs['Object'], sub.inputs[0])
        sub.inputs[1].default_value = (cx, cy, 0.0)
        ln = node(nt, 'ShaderNodeVectorMath', (-200, 0), operation='LENGTH')
        nt.links.new(sub.outputs[0], ln.inputs[0])
        mask = map_range(nt, (0, 0), ln.outputs['Value'], 120.0 * kf, 50.0 * kf)
        mask.node.inputs['To Max'].default_value = 0.5
        nt.links.new(mask, b.inputs['Specular IOR Level'])
        nt.links.new(b.outputs[0], out.inputs[0])
        me.materials.append(mat)
        ob = bpy.data.objects.new('fondo', me)
        self.sc.collection.objects.link(ob)

    def _luci(self):
        self.lights = {}
        # le luci illuminano solo il verme: sul fondo nero non compaiono
        # macchie di luce, resta solo il riflesso del verme
        ill = bpy.data.collections.new('illuminati')
        ill.objects.link(self.strob)
        for name, L in LIGHTS.items():
            ld = bpy.data.lights.new(name, 'AREA')
            ld.shape = 'DISK'
            ld.color = L['col']
            ob = bpy.data.objects.new(name, ld)
            self.sc.collection.objects.link(ob)
            ob.light_linking.receiver_collection = ill
            self.lights[name] = (ob, L)

    def head_pose(self, t):
        _, pose = M.strobilo_vertici(self.D, self.A, self.X, self.Y, t)
        return pose

    # ..................................................... regia della camera
    def _camera(self):
        sc = self.sc
        cd = bpy.data.cameras.new('camera')
        cd.sensor_fit = 'VERTICAL'
        cd.sensor_height = 24.0
        cd.lens = 12.0 / math.tan(FOV_V / 2)
        cd.dof.use_dof = True
        cam = bpy.data.objects.new('camera', cd)
        cam.rotation_mode = 'QUATERNION'
        sc.collection.objects.link(cam)
        sc.camera = cam
        self.cam = cam

        # inquadratura d'insieme: tutto il verme
        D = self.D
        pose_c = self.head_pose(TZ1)
        self.psi_h = math.atan2(pose_c['z'][1], pose_c['z'][0])
        deg = math.pi / 180
        self.az_w0 = self.psi_h - 92 * deg - 14 * deg
        self.el_w = 34 * deg
        pts = D.punti[::3]
        self.pile_target, self.d_wide = self._inquadra(pts, self.az_w0 + 4.5 * deg, self.el_w)
        # asse medio della testa nella parte finale: la vista apicale si appoggia a questo,
        # non all'asse istantaneo (altrimenti la camera inseguirebbe ogni oscillazione)
        zs = np.array([self.head_pose(t)['z'] for t in np.linspace(TAP, TEND, 14)])
        self.z_api = zs.mean(0) / np.linalg.norm(zs.mean(0))

        n = sc.frame_end + 1
        self.cam_track = []
        self.alpha_track = []
        qprev = None
        for f in range(n):
            t = f / FPS
            pos, target, d = self.regia(t)
            fwd = target - pos; fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
            up = np.cross(right, fwd)
            from mathutils import Matrix
            R = Matrix(((right[0], up[0], -fwd[0]), (right[1], up[1], -fwd[1]), (right[2], up[2], -fwd[2])))
            q = R.to_quaternion()
            if qprev is not None and q.dot(qprev) < 0:
                q.negate()
            qprev = q
            cam.location = pos
            cam.rotation_quaternion = q
            cam.keyframe_insert('location', frame=f)
            cam.keyframe_insert('rotation_quaternion', frame=f)
            cd.dof.focus_distance = float(d)
            # apertura: diaframma che si chiude meno alle piccole scale (look da macro)
            k = (math.log(self.d_wide) - math.log(d)) / (math.log(self.d_wide) - math.log(D_CLOSE))
            alpha = math.exp(lerp(math.log(0.004), math.log(0.030), min(1, max(0, k))))
            # Cycles calcola il diaframma in metri (ignora scale_length): apertura in mm -> lens·1e-3/A
            cd.dof.aperture_fstop = cd.lens * 1e-3 / (alpha * d * float(os.environ.get('DOF_K', '1')))
            cd.dof.keyframe_insert('focus_distance', frame=f)
            cd.dof.keyframe_insert('aperture_fstop', frame=f)
            cd.clip_start = max(0.002, d * 0.01)
            cd.clip_end = d * 4 + 1000
            cd.keyframe_insert('clip_start', frame=f)
            cd.keyframe_insert('clip_end', frame=f)
            self.cam_track.append((pos, target, d))
            self.alpha_track.append(alpha)
        for ad in (cam.animation_data, cd.animation_data):
            if ad and ad.action:
                for fc in _fcurves(ad):
                    for kp in fc.keyframe_points:
                        kp.interpolation = 'LINEAR'

    @staticmethod
    def _inquadra(pts, az, el, mx=0.86, my=0.80):
        """Bersaglio e distanza perché tutti i punti stiano nel fotogramma."""
        dv = dir_from(az, el); fwd = -dv
        right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        c0 = pts.mean(0)
        target = c0.copy()
        tv = math.tan(FOV_V / 2); th = tv * 16 / 9
        for _ in range(4):
            lo, hi = 1.0, 1e5
            for _ in range(60):
                d = math.sqrt(lo * hi)
                v = pts - (target + dv * d)
                z = v @ fwd
                ok = (z > 0).all() and (np.abs(v @ right) / z).max() < th * mx and (np.abs(v @ up) / z).max() < tv * my
                hi, lo = (d, lo) if ok else (hi, d)
            v = pts - (target + dv * hi)
            z = v @ fwd
            xr = (v @ right) / z; yu = (v @ up) / z
            # ricentra sul fotogramma
            target = target + right * (xr.max() + xr.min()) / 2 * hi + up * (yu.max() + yu.min()) / 2 * hi
        return target, hi

    def regia(self, t):
        """Posizione della camera, bersaglio e distanza al tempo t.

        0–6,5 s campo largo; 6,5–17,5 s zoom fino allo scolice (come in solium).
        Parte finale (nuova, al posto della corona di uncini):
          17,5–23,5 s  rotazione attorno allo scolice, ventose di profilo e di tre quarti;
          23,5–30 s    la camera sale sopra l'asse della testa (~16° fuori asse) e si avvicina:
                       vista apicale con le quattro ventose a croce attorno all'apice inerme.
                       Durante l'avvicinamento la camera gira piano attorno all'asse (~35°),
                       così le ventose passano una dopo l'altra in primo piano.
        """
        pose = self.head_pose(t)
        sc_t = M.SC_T
        headC = pose['pos'] + pose['z'] * 0.45 * sc_t
        apexC = pose['pos'] + pose['z'] * 0.70 * sc_t       # poco sotto l'apice: centro delle bocche
        deg = math.pi / 180
        azc0 = self.psi_h - 92 * deg
        azc1 = self.psi_h + 28 * deg
        az_w0 = self.az_w0
        el_w = self.el_w
        if t < TZ0:
            az = az_w0 + 9 * deg * (t / TZ0); el = el_w; d = self.d_wide
            target = self.pile_target.copy()
        elif t < TZ1:
            u = (t - TZ0) / (TZ1 - TZ0)
            e = smoother(u)
            d = math.exp(lerp(math.log(self.d_wide), math.log(D_CLOSE), e))
            ea = smoother((u - 0.05) / 0.9)
            az = lerp(az_w0 + 9 * deg, azc0, ea)
            el = lerp(el_w, 8 * deg, ea)
            g = min(1.0, max(0.0, (d - D_CLOSE) / (self.d_wide - D_CLOSE))) ** 2.0
            target = headC + g * (self.pile_target - headC)
        else:
            u = (t - TZ1) / (TEND - TZ1)
            # rotazione: continua per tutta la parte finale, rallentando verso la fine
            orbit = smoother(u / 0.95)
            az = lerp(azc0, azc1, orbit)
            el = 8 * deg + 10 * deg * smoother(u / 0.5)
            d = D_CLOSE
            target = headC
            dv = dir_from(az, el)
            # vista apicale: direzione a ~16° dall'asse medio della testa (si vedono tutte e quattro
            # le ventose; a 30° le due lontane restano nascoste dal bordo), dal lato da cui
            # arriva la camera, che ruota piano attorno all'asse
            ua = (t - TAP) / (TEND - TAP)
            if ua > -0.15:
                za = self.z_api
                side = dir_from(az, 0.0); side = side - (side @ za) * za; side /= np.linalg.norm(side)
                tilt = 16 * deg
                api = math.cos(tilt) * za + math.sin(tilt) * side
                w = smoother((ua + 0.15) / 0.75)
                # interpolazione sferica fra la direzione d'orbita e quella apicale
                om = math.acos(max(-1.0, min(1.0, float(dv @ api))))
                if om > 1e-4:
                    dv = (math.sin((1 - w) * om) * dv + math.sin(w * om) * api) / math.sin(om)
                dv /= np.linalg.norm(dv)
                push = smoother(ua / 0.9)
                d = lerp(D_CLOSE, 0.62 * D_CLOSE, push)
                target = headC + (apexC - headC) * smoother((ua + 0.1) / 0.8)
            pos = target + dv * d
            return pos, target, d
        pos = target + dir_from(az, el) * d
        return pos, target, d

    # ..................................................... impostazioni di rendering
    def _render(self, campioni, res, mb):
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
        cy.diffuse_bounces = 1          # 3 → 1: nessuna differenza visibile, ~20% più veloce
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
        sc.render.use_motion_blur = mb
        sc.render.motion_blur_shutter = 0.3     # 0.5 sfocava troppo lo scolice nella rotazione finale
        sc.render.image_settings.file_format = 'PNG'
        sc.render.image_settings.color_depth = '16'
        sc.view_settings.view_transform = 'AgX'
        sc.view_settings.exposure = 0.0

    # ..................................................... aggiornamento per fotogramma
    def aggiorna(self, f):
        t = f / FPS
        self.sc.frame_set(f)
        V, pose = M.strobilo_vertici(self.D, self.A, self.X, self.Y, t)
        V = np.concatenate([V, self._scolice_mondo(pose)])
        me = self.strob.data
        me.vertices.foreach_set('co', V.astype(np.float32).ravel())
        me.update()
        # luci solidali con la camera, scalate con l'inquadratura
        pos, target, d = self.cam_track[f]
        cam = self.cam
        R = cam.rotation_quaternion.to_matrix()
        right = np.array(R.col[0]); upv = np.array(R.col[1]); back = np.array(R.col[2])
        view = 2 * d * math.tan(FOV_V / 2) * 16 / 9
        # sfocatura per lo shader: raggio del diaframma alpha·d/2, piano a fuoco a distanza d
        nn = self.tessuto.node_tree.nodes
        nn['fuoco'].outputs[0].default_value = d
        nn['coc_k'].outputs[0].default_value = (self.alpha_track[f] / 2 * self.sc.render.resolution_y
                                                / (2 * math.tan(FOV_V / 2)) * float(os.environ.get('DOF_K', '1')))
        nn['px_k'].outputs[0].default_value = 2 * math.tan(FOV_V / 2) / self.sc.render.resolution_y
        for ob, L in self.lights.values():
            dv = L['d'][0] * right + L['d'][1] * upv + L['d'][2] * back
            dv /= np.linalg.norm(dv)
            ob.location = target + dv * view * 2.0
            ob.rotation_mode = 'QUATERNION'
            from mathutils import Vector
            ob.rotation_quaternion = Vector(-dv).to_track_quat('-Z', 'Y')
            ob.data.size = view * L['size']
            ob.data.energy = L['p'] * view * view
        return t


def _fcurves(ad):
    act = ad.action
    if hasattr(act, 'fcurves'):
        try:
            return list(act.fcurves)
        except Exception:
            pass
    out = []
    for layer in getattr(act, 'layers', []):
        for strip in layer.strips:
            for bag in strip.channelbags:
                out += list(bag.fcurves)
    return out


# ------------------------------------------------------------------ comandi

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--anteprima', help='tempi in secondi, separati da virgole')
    ap.add_argument('--fotogrammi', help='intervallo a:b (fotogrammi)')
    ap.add_argument('--video', help='file mp4 da comporre alla fine')
    ap.add_argument('--res', default='1920x1080')
    ap.add_argument('--campioni', type=int, default=48)   # 64 → 48: a 1080p con OIDN nessuna differenza visibile
    ap.add_argument('--out', default=os.path.join(HERE, 'out'))
    ap.add_argument('--blend')
    # sfocatura di movimento spenta di default: la mesh del verme è riscritta a ogni
    # fotogramma e Cycles non ne vede il moto, mentre la camera che segue la testa sì;
    # col mosso acceso la testa (ferma rispetto alla camera) veniva sfocata a torto
    ap.add_argument('--mb', action='store_true')
    ap.add_argument('--nomb', action='store_true', help='(ora è il default; resta per compatibilità)')
    a = ap.parse_args()
    res = tuple(int(v) for v in a.res.split('x'))
    t0 = time.time()
    S = Scena(campioni=a.campioni, res=res, mb=a.mb)
    print(f'scena pronta in {time.time() - t0:.1f} s', flush=True)
    sc = S.sc
    if a.blend:
        S.aggiorna(0)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.blend))
    if a.anteprima:
        os.makedirs(a.out, exist_ok=True)
        for tt in [float(x) for x in a.anteprima.split(',')]:
            f = int(round(tt * FPS))
            S.aggiorna(f)
            sc.render.filepath = os.path.join(a.out, f'anteprima_{tt:05.1f}.png')
            t1 = time.time()
            bpy.ops.render.render(write_still=True)
            print(f't={tt}: {time.time() - t1:.1f} s', flush=True)
    if a.fotogrammi or a.video:
        fdir = os.path.join(a.out, 'fotogrammi')
        os.makedirs(fdir, exist_ok=True)
        f0, f1 = (int(x) for x in (a.fotogrammi or f'0:{sc.frame_end + 1}').split(':'))
        done = 0
        t1 = time.time()
        for f in range(f0, f1):
            path = os.path.join(fdir, f'{f:04d}.png')
            if os.path.exists(path):
                continue
            S.aggiorna(f)
            sc.render.filepath = path + '.tmp.png'
            bpy.ops.render.render(write_still=True)
            os.replace(path + '.tmp.png', path)
            done += 1
            el = time.time() - t1
            print(f'fotogramma {f}  ({el / done:.1f} s/fotogramma)', flush=True)
        if a.video:
            # bozza dai fotogrammi grezzi; il video finale si fa dai fotogrammi passati nel
            # filtro temporale (denoise_temporale.py), con lo stesso comando (vedi README)
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS),
                            '-i', os.path.join(fdir, '%04d.png'),
                            '-vf', 'format=yuv420p',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '19', '-tune', 'film',
                            '-movflags', '+faststart', os.path.abspath(a.video)], check=True)


if __name__ == '__main__':
    main()
