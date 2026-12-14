"""Versione per il browser dell'adulto del film: una maglia leggera dello stesso corpo (stessa superficie
parametrica, stesse ventose) su cui si cuociono, dal modello pieno del film (corpo da 960 000 vertici, spine e
papille), il colore e le normali in spazio oggetto. Le spine diventano rilievo dipinto nella mappa delle normali.

Uso:  python cuoci.py -- RIS OUT_DIR [nu nv]
Scrive in OUT_DIR: colore.png, normali.png, maglia.bin (posizioni int16 e uv uint16) e maglia.json (scala, griglia).
"""
import json
import math
import os
import sys
import time

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(QUI))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from fb import core  # noqa: E402
from fb.stadi import adulto_vicino as AV  # noqa: E402

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
RIS = int(argv[0]) if argv else 1024
OUT = argv[1] if len(argv) > 1 else os.path.join(QUI, 'prova')
NU = int(argv[2]) if len(argv) > 2 else 480
NV = int(argv[3]) if len(argv) > 3 else 320
FASE = argv[4] if len(argv) > 4 else 'tutto'      # tutto, normali, colore, ao
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*a):
    print('[%6.1f s]' % (time.time() - T0), *a, flush=True)


# ------------------------------------------------------------------------------------------ texture: dove va t
# metà della texture alla parte anteriore (t > 0,7: cono, ventose, spalle), dove si va a guardare da vicino
T_NODI = np.array([0.0, 0.7, 1.0])
V_NODI = np.array([0.0, 0.45, 1.0])


def v_di_t(t):
    return np.interp(t, T_NODI, V_NODI)


def maglia_leggera(leaf, nu, nv):
    """Griglia (t, phi) come quella del film ma più rada, con la cucitura sulla linea mediana dorsale (phi = pi/2):
    colonna 0 e colonna nv coincidono, così la texture si srotola in un rettangolo. Uv: u = lunghezza d'arco lungo
    la riga / perimetro della riga, v = funzione di t."""
    t = core.cos_spacing(nu)
    t = 0.5 * t + 0.5 * np.linspace(0, 1, nu)            # punte un po' più fitte, ma non troppo
    phi = 0.5 * np.pi + np.linspace(0, 2 * np.pi, nv + 1)
    T, PH = np.meshgrid(t, phi, indexing='ij')
    for nome, k, a in (('ventrale', 1.25, 0.3), ('orale', 1.6, 0.4), ('poro', 3.0, 0.5)):
        c = AV.VENTOSE[nome]
        tc, R0 = c['t'], k * c['R']
        wref = float(leaf.w(tc))
        Y = (T - tc) * AV.L
        S = (np.mod(PH - AV.PHI_V + np.pi, 2 * np.pi) - np.pi) * wref
        r = np.hypot(Y, S)
        f = a + (1 - a) * (1 - np.exp(-(r / R0) ** 2))
        T = tc + Y * f / AV.L
        PH = AV.PHI_V + S * f / wref
    T[0], T[-1] = 0.0, 1.0
    P = leaf.surface(T, PH)
    d = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    s = np.concatenate([np.zeros((nu, 1)), np.cumsum(d, axis=1)], axis=1)
    tot = s[:, -1:]
    u = np.where(tot > 1e-6, s / np.maximum(tot, 1e-6), np.linspace(0, 1, nv + 1)[None, :])
    v = v_di_t(T)
    return P, np.stack([u, v], -1)


def oggetto_leggero(P, UV, coll):
    nu, nc = P.shape[:2]
    V = P.reshape(-1, 3)
    i = np.arange(nu - 1)[:, None]
    j = np.arange(nc - 1)[None, :]
    a = i * nc + j
    quads = np.stack([a, a + 1, a + 1 + nc, a + nc], -1).reshape(-1, 4)
    ob = AV.mesh_veloce('leggero', V, quads, np.zeros((0, 3), int), coll, riposo=False)
    me = ob.data
    uvl = me.uv_layers.new(name='UVMap')
    vi = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get('vertex_index', vi)
    uvl.data.foreach_set('uv', UV.reshape(-1, 2)[vi].astype(np.float32).ravel())
    return ob, quads


def senza_lod(m):
    """Il materiale del film spegne il rilievo fine in base alla distanza dalla camera: qui serve tutto acceso."""
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.bl_idname == 'ShaderNodeCameraData':
            for l in list(n.outputs['View Distance'].links):
                s = l.to_socket
                nt.links.remove(l)
                s.default_value = 1.0
            nt.nodes.remove(n)
    for n in nt.nodes:
        if n.bl_idname == 'ShaderNodeMath' and n.operation == 'MULTIPLY' and not n.inputs[0].is_linked \
                and n.inputs[0].default_value == 1.0 and abs(n.inputs[1].default_value - 1e-3) < 1e-9:
            n.inputs[1].default_value = 1e-9


def a_emissione(m):
    """Per cuocere il colore: il colore di base del Principled va in un'emissione collegata all'uscita."""
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')
    out = next(n for n in nt.nodes if n.bl_idname == 'ShaderNodeOutputMaterial')
    em = nt.nodes.new('ShaderNodeEmission')
    src = b.inputs['Base Color'].links[0].from_socket if b.inputs['Base Color'].is_linked else None
    if src is not None:
        nt.links.new(src, em.inputs['Color'])
    else:
        em.inputs['Color'].default_value = b.inputs['Base Color'].default_value
    nt.links.new(em.outputs[0], out.inputs['Surface'])


def immagine(nome, dati):
    img = bpy.data.images.new(nome, RIS, RIS, alpha=False, float_buffer=False)
    img.colorspace_settings.name = 'Non-Color' if dati else 'sRGB'
    return img


def cuoci(low, alti, img, tipo, **kw):
    mt = low.data.materials[0]
    tex = mt.node_tree.nodes['bersaglio']
    tex.image = img
    mt.node_tree.nodes.active = tex
    bpy.ops.object.select_all(action='DESELECT')
    for o in alti:
        o.select_set(True)
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    t = time.time()
    bpy.ops.object.bake(type=tipo, use_selected_to_active=True, cage_extrusion=25.0, max_ray_distance=140.0,
                        margin=12, margin_type='EXTEND', **kw)
    log('cotto', tipo, '%.0f s' % (time.time() - t))


def spine_vere(pcs):
    """Selected to active non vede le istanze: le spine e le papille diventano maglia vera (Realize Instances),
    con una linguetta più leggera di quella del film (la forma è la stessa, bastano meno anelli per cuocerla)."""
    leggere = {'forma · spina': AV.linguetta(nc=20, anelli=4), 'forma · papilla': AV.papilla(nu=4, nv=10)}
    for nome, (V, F) in leggere.items():
        ob = bpy.data.objects.get(nome)
        if ob is None:
            continue
        me = core.new_mesh(nome + ' leggera', V, F, smooth=True)
        for m in ob.data.materials:
            me.materials.append(m)
        ob.data = me
    gruppi = set()
    for pc in pcs:
        for mo in pc.modifiers:
            if mo.type == 'NODES':
                gruppi.add(mo.node_group)
    for ng in gruppi:
        go = next(n for n in ng.nodes if n.bl_idname == 'NodeGroupOutput')
        l = go.inputs[0].links[0]
        src = l.from_socket
        ng.links.remove(l)
        ri = ng.nodes.new('GeometryNodeRealizeInstances')
        ng.links.new(src, ri.inputs[0])
        ng.links.new(ri.outputs[0], go.inputs[0])
    for m in bpy.data.materials:
        if m.node_tree:
            for n in m.node_tree.nodes:
                if n.bl_idname == 'ShaderNodeAttribute' and n.attribute_type == 'INSTANCER':
                    n.attribute_type = 'GEOMETRY'


def main():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 4
    sc.render.bake.use_clear = True
    coll = bpy.data.collections.new('Web')
    sc.collection.children.link(coll)
    root, leaf, corpo, pcs = AV.build(coll, pix_ang=1e-9, spine=True)
    log('modello del film costruito')
    if FASE != 'colore':
        spine_vere(pcs)      # nel colore le spine non servono: sono del colore della pelle, il rilievo è nelle normali
    bpy.context.view_layer.update()
    log('spine rese maglia vera')
    for m in bpy.data.materials:
        if m.node_tree:
            senza_lod(m)

    P, UV = maglia_leggera(leaf, NU, NV)
    low, quads = oggetto_leggero(P, UV, coll)
    mt = bpy.data.materials.new('bersaglio')
    mt.use_nodes = True
    tn = mt.node_tree.nodes.new('ShaderNodeTexImage')
    tn.name = 'bersaglio'
    low.data.materials.append(mt)
    log('maglia leggera: %d vertici, %d facce' % (len(low.data.vertices), len(low.data.polygons)))
    bpy.context.view_layer.update()

    alti = [corpo] + (list(pcs) if FASE != 'colore' else [])
    if FASE in ('tutto', 'normali'):
        nrm = immagine('normali', True)
        cuoci(low, alti, nrm, 'NORMAL', normal_space='OBJECT')
        nrm.filepath_raw = os.path.join(OUT, 'normali.png')
        nrm.file_format = 'PNG'
        nrm.save()
    if FASE == 'ao':
        # occlusione a corto raggio (30 µm): ombra di contatto sotto le spine e nel fondo delle pieghe, nient'altro
        if sc.world is None:
            sc.world = bpy.data.worlds.new('mondo')
        sc.world.light_settings.distance = 30.0
        sc.cycles.samples = 24
        ao = immagine('ao', True)
        cuoci(low, alti, ao, 'AO')
        ao.filepath_raw = os.path.join(OUT, 'ao.png')
        ao.file_format = 'PNG'
        ao.save()
    if FASE in ('normali', 'ao'):
        alti = []
    for m in (bpy.data.materials if alti else []):
        if m.name != 'bersaglio' and m.node_tree and any(n.bl_idname == 'ShaderNodeBsdfPrincipled'
                                                          for n in m.node_tree.nodes):
            a_emissione(m)
    if alti:
        col = immagine('colore', False)
        cuoci(low, alti, col, 'EMIT')
        col.filepath_raw = os.path.join(OUT, 'colore.png')
        col.file_format = 'PNG'
        col.save()

    # maglia per il browser: posizioni quantizzate a 16 bit nel riquadro, uv a 16 bit; la topologia è la griglia
    V = P.reshape(-1, 3).astype(np.float64)
    lo, hi = V.min(0), V.max(0)
    q = np.round((V - lo) / (hi - lo) * 65535).astype(np.uint16)
    uq = np.round(np.clip(UV.reshape(-1, 2), 0, 1) * 65535).astype(np.uint16)
    with open(os.path.join(OUT, 'maglia.bin'), 'wb') as f:
        f.write(q.tobytes())
        f.write(uq.tobytes())
    flip = bool(quads is not None)
    # verso delle facce: mesh_veloce le gira se il volume è negativo; qui si ricontrolla sul primo quadrilatero
    me = low.data
    pv = [me.polygons[0].vertices[k] for k in range(4)]
    nc = NV + 1
    a0 = int(quads[0][0])
    giro = (pv[1] == a0 + 1)
    meta = dict(nu=NU, nc=nc, lo=lo.tolist(), hi=hi.tolist(), ordine='a,a+1,a+1+nc,a+nc' if giro else
                'a,a+nc,a+1+nc,a+1', lunghezza_um=AV.L,
                punti={k: [float(x) for x in leaf.surface(np.array([AV.VENTOSE[k]['t']]),
                                                          np.array([AV.PHI_V]))[0]] for k in AV.VENTOSE})
    with open(os.path.join(OUT, 'maglia.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    log('finito', OUT)


main()
