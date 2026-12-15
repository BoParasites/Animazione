"""
Scena Blender (Cycles) per gli scolici: carica le mesh di forme.py e applica una di due rese.

'foto' (materiale_foto, luci_foto): modello illuminato in studio, tessuto crema traslucido,
interno delle ventose grigio-azzurro, uncini ambra, sfondo nero.

'sem' (materiale_sem): imita il microscopio elettronico a scansione con elettroni secondari:
- le superfici inclinate rispetto al fascio e i bordi sono più chiari (effetto di bordo);
- cavità e solchi sono più scuri (meno elettroni riescono a uscire): occlusione ambientale
  calcolata a ogni pixel dal path tracer;
- una luce ampia di lato fa da "rivelatore": dà un'ombreggiatura direzionale morbida;
- la grana fine del tegumento (rugosità, piccole papille) è rilievo procedurale nello shader.

Uso (con Blender come modulo Python, pip install bpy):
  python scena.py --still solium --stile foto --ao_cotta --out prova.png
"""
import os, sys, json, math, argparse
import numpy as np
import bpy
from mathutils import Vector

QUI = os.path.dirname(os.path.abspath(__file__))
MESH = os.environ.get('SCOLICI_MESH') or os.path.join(QUI, 'mesh')


def y_up(v):
    """da (x, y su, z) a coordinate Blender (x, -z, y su)"""
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)


def crea_mesh(nome, v, f, coll):
    me = bpy.data.meshes.new(nome)
    v = y_up(v).astype(np.float32)
    me.vertices.add(len(v))
    me.vertices.foreach_set('co', v.ravel())
    me.loops.add(f.size)
    me.loops.foreach_set('vertex_index', f.ravel().astype(np.int32))
    me.polygons.add(len(f))
    me.polygons.foreach_set('loop_start', np.arange(0, f.size, 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate()
    # orientamento: le normali devono puntare fuori
    c = v.mean(axis=0)
    fn = np.zeros(len(me.polygons) * 3, dtype=np.float32); me.polygons.foreach_get('normal', fn)
    fc = np.zeros(len(me.polygons) * 3, dtype=np.float32); me.polygons.foreach_get('center', fc)
    if np.sum((fc.reshape(-1, 3) - c) * fn.reshape(-1, 3)) < 0:
        me.flip_normals()
    me.shade_smooth()
    ob = bpy.data.objects.new(nome, me)
    coll.objects.link(ob)
    return ob


def rilievo(N, L, tc, grana=1.0, papille=1.0):
    """Rilievo procedurale del tegumento (solo normali): pieghe, grana, grinze, papille."""
    # rilievo fine: rugosità del tegumento + piccole papille sparse
    nfine = N.new('ShaderNodeTexNoise'); nfine.inputs['Scale'].default_value = 42.0
    nfine.inputs['Detail'].default_value = 3.0; nfine.inputs['Roughness'].default_value = 0.62
    L.new(tc.outputs['Object'], nfine.inputs['Vector'])
    b1 = N.new('ShaderNodeBump'); b1.inputs['Strength'].default_value = 0.55 * grana
    b1.inputs['Distance'].default_value = 0.006
    L.new(nfine.outputs['Fac'], b1.inputs['Height'])

    # pieghettatura media del tegumento
    nmed = N.new('ShaderNodeTexNoise'); nmed.inputs['Scale'].default_value = 9.0
    nmed.inputs['Detail'].default_value = 4.0; nmed.inputs['Roughness'].default_value = 0.55
    nmed.inputs['Distortion'].default_value = 0.6
    L.new(tc.outputs['Object'], nmed.inputs['Vector'])
    b0 = N.new('ShaderNodeBump'); b0.inputs['Strength'].default_value = 0.35 * grana
    b0.inputs['Distance'].default_value = 0.012
    L.new(nmed.outputs['Fac'], b0.inputs['Height'])
    L.new(b0.outputs['Normal'], b1.inputs['Normal'])

    # grana fittissima (microtrichi): appare come una vellutatura
    ngr = N.new('ShaderNodeTexNoise'); ngr.inputs['Scale'].default_value = 140.0
    ngr.inputs['Detail'].default_value = 1.0; ngr.inputs['Roughness'].default_value = 0.5
    L.new(tc.outputs['Object'], ngr.inputs['Vector'])
    bg = N.new('ShaderNodeBump'); bg.inputs['Strength'].default_value = 0.35 * grana
    bg.inputs['Distance'].default_value = 0.0025
    L.new(ngr.outputs['Fac'], bg.inputs['Height'])
    # grinze: creste di un multifrattale, rovesciate in solchi sottili
    ngz = N.new('ShaderNodeTexNoise'); ngz.noise_type = 'RIDGED_MULTIFRACTAL'
    ngz.inputs['Scale'].default_value = 7.0; ngz.inputs['Detail'].default_value = 3.0
    ngz.inputs['Roughness'].default_value = 0.6; ngz.inputs['Lacunarity'].default_value = 2.1
    ngz.inputs['Offset'].default_value = 1.0; ngz.inputs['Gain'].default_value = 2.0
    L.new(tc.outputs['Object'], ngz.inputs['Vector'])
    gz = N.new('ShaderNodeMath'); gz.operation = 'MULTIPLY'; gz.inputs[1].default_value = -1.0
    L.new(ngz.outputs['Fac'], gz.inputs[0])
    bz = N.new('ShaderNodeBump'); bz.inputs['Strength'].default_value = 0.30 * grana
    bz.inputs['Distance'].default_value = 0.004
    L.new(gz.outputs['Value'], bz.inputs['Height'])
    L.new(b1.outputs['Normal'], bz.inputs['Normal'])
    L.new(bz.outputs['Normal'], bg.inputs['Normal'])

    vor = N.new('ShaderNodeTexVoronoi'); vor.inputs['Scale'].default_value = 15.0
    vor.inputs['Randomness'].default_value = 0.9
    L.new(tc.outputs['Object'], vor.inputs['Vector'])
    # papilla = cupola dove la distanza dal punto della cella è piccola, solo in alcune celle
    mr = N.new('ShaderNodeMapRange'); mr.inputs['From Min'].default_value = 0.0
    mr.inputs['From Max'].default_value = 0.34; mr.inputs['To Min'].default_value = 1.0
    mr.inputs['To Max'].default_value = 0.0; mr.interpolation_type = 'SMOOTHSTEP'
    L.new(vor.outputs['Distance'], mr.inputs['Value'])
    sel = N.new('ShaderNodeMath'); sel.operation = 'GREATER_THAN'; sel.inputs[1].default_value = 0.62
    L.new(vor.outputs['Color'], sel.inputs[0])
    pap = N.new('ShaderNodeMath'); pap.operation = 'MULTIPLY'
    L.new(mr.outputs['Result'], pap.inputs[0]); L.new(sel.outputs['Value'], pap.inputs[1])
    b2 = N.new('ShaderNodeBump'); b2.inputs['Strength'].default_value = 0.55 * papille
    b2.inputs['Distance'].default_value = 0.014
    L.new(pap.outputs['Value'], b2.inputs['Height'])
    L.new(bg.outputs['Normal'], b2.inputs['Normal'])
    return b2.outputs['Normal']


def dissolvenza(N, L, tc, shader, out, trasparente=False):
    """Mescola lo shader con il nero: valore 'visibile' (comparsa/scomparsa della specie) e
    dissolvenza del collo verso il basso (lo sfondo è nero e il collo continua fuori quadro)."""
    # con un fondale dietro, la dissolvenza deve far vedere il fondale, non il nero
    nero = N.new('ShaderNodeBsdfTransparent') if trasparente else N.new('ShaderNodeEmission')
    if not trasparente:
        nero.inputs['Strength'].default_value = 0.0
    mix = N.new('ShaderNodeMixShader'); mix.name = 'dissolvenza'
    val = N.new('ShaderNodeValue'); val.name = 'visibile'; val.outputs[0].default_value = 1.0
    sep = N.new('ShaderNodeSeparateXYZ'); L.new(tc.outputs['Object'], sep.inputs['Vector'])
    giu = N.new('ShaderNodeMapRange'); giu.inputs['From Min'].default_value = -2.25
    giu.inputs['From Max'].default_value = -1.10; giu.interpolation_type = 'SMOOTHSTEP'
    L.new(sep.outputs['Z'], giu.inputs['Value'])
    fm = N.new('ShaderNodeMath'); fm.operation = 'MULTIPLY'
    L.new(val.outputs[0], fm.inputs[0]); L.new(giu.outputs['Result'], fm.inputs[1])
    L.new(fm.outputs['Value'], mix.inputs['Fac'])
    L.new(nero.outputs[0], mix.inputs[1]); L.new(shader, mix.inputs[2])
    L.new(mix.outputs['Shader'], out.inputs['Surface'])


def materiale_sem(nome, grana=1.0, papille=1.0, base=0.70, ao_cotta=False):
    m = bpy.data.materials.new(nome)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    for n in list(N):
        N.remove(n)
    out = N.new('ShaderNodeOutputMaterial')
    tc = N.new('ShaderNodeTexCoord')

    nrm = rilievo(N, L, tc, grana, papille)

    # inclinazione rispetto al fascio (camera): più obliquo = più chiaro
    lw = N.new('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = 0.5
    L.new(nrm, lw.inputs['Normal'])
    tilt = N.new('ShaderNodeMath'); tilt.operation = 'POWER'; tilt.inputs[1].default_value = 2.2
    L.new(lw.outputs['Facing'], tilt.inputs[0])
    sig = N.new('ShaderNodeMapRange'); sig.inputs['To Min'].default_value = 0.08
    sig.inputs['To Max'].default_value = 1.70
    L.new(tilt.outputs['Value'], sig.inputs['Value'])

    # cavità: occlusione a due scale (pieghe fini e coppe/solchi)
    #   ao_cotta: precalcolata nei vertici (il campione è fermo, quindi vale per ogni fotogramma)
    aom = N.new('ShaderNodeMath'); aom.operation = 'MULTIPLY'
    if ao_cotta:
        for i, nm_ in enumerate(('ao_vicino', 'ao_lontano')):
            at = N.new('ShaderNodeAttribute'); at.attribute_name = nm_
            L.new(at.outputs['Fac'], aom.inputs[i])
    else:
        ao1 = N.new('ShaderNodeAmbientOcclusion'); ao1.samples = 12; ao1.inputs['Distance'].default_value = 0.035
        ao2 = N.new('ShaderNodeAmbientOcclusion'); ao2.samples = 12; ao2.inputs['Distance'].default_value = 0.22
        L.new(nrm, ao1.inputs['Normal']); L.new(nrm, ao2.inputs['Normal'])
        L.new(ao1.outputs['AO'], aom.inputs[0]); L.new(ao2.outputs['AO'], aom.inputs[1])
    aop = N.new('ShaderNodeMath'); aop.operation = 'POWER'; aop.inputs[1].default_value = 2.4
    L.new(aom.outputs['Value'], aop.inputs[0])

    em_s = N.new('ShaderNodeMath'); em_s.operation = 'MULTIPLY'
    L.new(sig.outputs['Result'], em_s.inputs[0]); L.new(aop.outputs['Value'], em_s.inputs[1])
    em_s2 = N.new('ShaderNodeMath'); em_s2.operation = 'MULTIPLY'; em_s2.inputs[1].default_value = base
    L.new(em_s.outputs['Value'], em_s2.inputs[0])
    em = N.new('ShaderNodeEmission'); em.inputs['Color'].default_value = (1, 1, 1, 1)
    L.new(em_s2.outputs['Value'], em.inputs['Strength'])

    # "rivelatore" laterale: diffusione lambertiana con luce d'area
    dif = N.new('ShaderNodeBsdfDiffuse'); dif.inputs['Color'].default_value = (0.5, 0.5, 0.5, 1)
    L.new(nrm, dif.inputs['Normal'])
    add = N.new('ShaderNodeAddShader')
    L.new(em.outputs['Emission'], add.inputs[0]); L.new(dif.outputs['BSDF'], add.inputs[1])
    dissolvenza(N, L, tc, add.outputs['Shader'], out)
    return m


def materiale_foto(nome, tipo='tessuto', ao_cotta=False):
    """Resa fotografica, come un modello 3D illuminato in studio: tessuto color crema un po'
    traslucido (diffusione sotto la superficie), ventose appena più fredde e scure, uncini
    color ambra e più lucidi. Le cavità sono scurite anche con l'occlusione cotta nei vertici."""
    m = bpy.data.materials.new(nome)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    for n in list(N):
        N.remove(n)
    out = N.new('ShaderNodeOutputMaterial')
    tc = N.new('ShaderNodeTexCoord')
    bs = N.new('ShaderNodeBsdfPrincipled')
    bs.subsurface_method = 'BURLEY'      # più veloce del random walk, basta per un tessuto opaco
    if tipo == 'uncini':
        nrm = rilievo(N, L, tc, grana=0.10, papille=0.0)
        bs.inputs['Base Color'].default_value = (0.70, 0.60, 0.40, 1)
        bs.inputs['Roughness'].default_value = 0.30
        bs.inputs['Subsurface Weight'].default_value = 0.25
        bs.inputs['Subsurface Radius'].default_value = (1.0, 0.6, 0.3)
        bs.inputs['Subsurface Scale'].default_value = 0.01
        bs.inputs['Coat Weight'].default_value = 0.4
        bs.inputs['Coat Roughness'].default_value = 0.2
        colore = None
    else:
        nrm = rilievo(N, L, tc, grana=0.45, papille=0.20)
        crema = N.new('ShaderNodeRGB'); crema.outputs[0].default_value = (0.76, 0.66, 0.50, 1)
        fredda = N.new('ShaderNodeRGB'); fredda.outputs[0].default_value = (0.58, 0.63, 0.70, 1)
        mv = N.new('ShaderNodeAttribute'); mv.attribute_name = 'ventosa'
        mk = N.new('ShaderNodeMath'); mk.operation = 'MULTIPLY'; mk.inputs[1].default_value = 0.65
        if tipo == 'strobilo':
            # nastro di sfondo: giunzioni tra le proglottidi un po' più scure
            fredda.outputs[0].default_value = (0.30, 0.26, 0.21, 1)
            mv.attribute_name = 'giunto'; mk.inputs[1].default_value = 0.85
        L.new(mv.outputs['Fac'], mk.inputs[0])
        mix = N.new('ShaderNodeMix'); mix.data_type = 'RGBA'
        L.new(mk.outputs['Value'], mix.inputs['Factor'])
        L.new(crema.outputs[0], mix.inputs['A']); L.new(fredda.outputs[0], mix.inputs['B'])
        colore = mix.outputs['Result']
        bs.inputs['Roughness'].default_value = 0.42
        bs.inputs['Subsurface Weight'].default_value = 0.65
        bs.inputs['Subsurface Radius'].default_value = (1.0, 0.60, 0.40)
        bs.inputs['Subsurface Scale'].default_value = 0.08
        bs.inputs['Specular IOR Level'].default_value = 0.40
        bs.inputs['Coat Weight'].default_value = 0.25
        bs.inputs['Coat Roughness'].default_value = 0.30
        bs.inputs['Sheen Weight'].default_value = 0.15
    if ao_cotta:
        # scurisco pieghe e coppe: la luce vera entra poco nelle cavità ma a pochi rimbalzi
        # il path tracer non basta
        ao = N.new('ShaderNodeAttribute'); ao.attribute_name = 'ao_lontano'
        aop = N.new('ShaderNodeMath'); aop.operation = 'POWER'; aop.inputs[1].default_value = 1.0
        L.new(ao.outputs['Fac'], aop.inputs[0])
        sc_ = N.new('ShaderNodeMix'); sc_.data_type = 'RGBA'; sc_.blend_type = 'MULTIPLY'
        sc_.inputs['Factor'].default_value = 1.0
        if colore is None:
            base = N.new('ShaderNodeRGB'); base.outputs[0].default_value = tuple(bs.inputs['Base Color'].default_value)
            colore = base.outputs[0]
        L.new(colore, sc_.inputs['A']); L.new(aop.outputs['Value'], sc_.inputs['B'])
        colore = sc_.outputs['Result']
    if colore is not None:
        L.new(colore, bs.inputs['Base Color'])
    L.new(nrm, bs.inputs['Normal'])
    dissolvenza(N, L, tc, bs.outputs['BSDF'], out, trasparente=True)
    return m


def fondale(sc, immagine, centro=(0.0, -0.5, -6.0), misura=(14.0, 8.0), forza=0.28, saturazione=0.60):
    """Fondale fisso dietro gli scolici (coordinate di three.js: x, y su, z verso la camera):
    un piano con l'immagine già sfocata dello strobilo, visto solo dalla camera (non fa luce né
    ombra). Il valore 'visibile' lo fa comparire e sparire con gli scolici."""
    cx, cy, cz = centro; hw, hh = misura[0] / 2, misura[1] / 2
    # three.js (x, y, z) -> Blender (x, -z, y)
    V = np.array([[cx - hw, -cz, cy - hh], [cx + hw, -cz, cy - hh], [cx + hw, -cz, cy + hh], [cx - hw, -cz, cy + hh]], np.float32)
    me = bpy.data.meshes.new('fondale')
    me.from_pydata(V.tolist(), [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(name='UVMap')
    for i, l in enumerate(me.loops):
        uv.data[i].uv = [(0, 0), (1, 0), (1, 1), (0, 1)][l.vertex_index]
    ob = bpy.data.objects.new('fondale', me); sc.collection.objects.link(ob)
    for attr in ('visible_diffuse', 'visible_glossy', 'visible_transmission', 'visible_volume_scatter', 'visible_shadow'):
        setattr(ob, attr, False)
    m = bpy.data.materials.new('fondale'); m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    for n in list(N):
        N.remove(n)
    out = N.new('ShaderNodeOutputMaterial')
    tx = N.new('ShaderNodeTexImage'); tx.image = bpy.data.images.load(immagine); tx.extension = 'EXTEND'
    hs = N.new('ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value = saturazione
    L.new(tx.outputs['Color'], hs.inputs['Color'])
    em = N.new('ShaderNodeEmission'); L.new(hs.outputs['Color'], em.inputs['Color'])
    val = N.new('ShaderNodeValue'); val.name = 'visibile'; val.outputs[0].default_value = 1.0
    fz = N.new('ShaderNodeMath'); fz.operation = 'MULTIPLY'; fz.inputs[1].default_value = forza
    L.new(val.outputs[0], fz.inputs[0]); L.new(fz.outputs['Value'], em.inputs['Strength'])
    L.new(em.outputs['Emission'], out.inputs['Surface'])
    ob.data.materials.append(m)
    return ob, m


def cuoci_ao(ob, sc, cache, sorgente, campioni=48):
    """Occlusione ambientale a due distanze, calcolata dal path tracer e salvata nei vertici."""
    me = ob.data
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(sorgente):
        dati = np.load(cache)
        for nm_ in ('ao_vicino', 'ao_lontano'):
            at = me.color_attributes.new(nm_, 'FLOAT_COLOR', 'POINT')
            at.data.foreach_set('color', dati[nm_])
        return
    bpy.context.view_layer.update()
    old = (sc.cycles.samples, sc.world.light_settings.distance)
    sc.cycles.samples = campioni
    sc.render.bake.target = 'VERTEX_COLORS'
    for o in bpy.context.view_layer.objects: o.select_set(False)
    ob.select_set(True); bpy.context.view_layer.objects.active = ob
    salva = {}
    for nm_, dist in (('ao_vicino', 0.035), ('ao_lontano', 0.22)):
        at = me.color_attributes.new(nm_, 'FLOAT_COLOR', 'POINT')
        me.color_attributes.active_color = at
        sc.world.light_settings.distance = dist
        bpy.ops.object.bake(type='AO')
        buf = np.zeros(len(at.data) * 4, dtype=np.float32); at.data.foreach_get('color', buf)
        salva[nm_] = buf
    np.savez_compressed(cache, **salva)
    sc.cycles.samples, sc.world.light_settings.distance = old


def prepara(campioni=48, stile='sem'):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = campioni
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 2
    sc.cycles.diffuse_bounces = 1
    sc.cycles.glossy_bounces = 0
    sc.cycles.transmission_bounces = 0
    sc.cycles.transparent_max_bounces = 0
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    sc.view_settings.view_transform = 'Standard'
    sc.view_settings.look = 'None'
    w = bpy.data.worlds.new('nero'); w.use_nodes = True
    w.node_tree.nodes['Background'].inputs['Color'].default_value = (0, 0, 0, 1)
    sc.world = w
    # luce-rivelatore: grande, in alto a sinistra
    Ld = bpy.data.lights.new('rivelatore', 'AREA'); Ld.energy = 170; Ld.size = 6
    lo = bpy.data.objects.new('rivelatore', Ld); sc.collection.objects.link(lo)
    lo.location = (-4.5, -5.5, 5.0)
    lo.rotation_euler = (Vector((0, 0, 0)) - lo.location).to_track_quat('-Z', 'Y').to_euler()
    if stile == 'foto':
        luci_foto(sc)
    return sc


# luci della resa fotografica, in coordinate della camera (destra, su, indietro), distanza, potenza, misura
LUCI_FOTO = {
    'chiave':   ((-0.55, 0.70, 0.45), 7.0, 480.0, 4.0),   # morbida, in alto a sinistra
    'contro':   ((0.60, 0.45, -0.65), 7.0, 600.0, 2.5),   # da dietro: stacca il bordo dal nero
    'riempire': ((0.80, -0.25, 0.55), 8.0, 110.0, 6.0),   # debole, in basso a destra
}


def luci_foto(sc):
    """Tre luci d'area al posto del "rivelatore"; sfondo nero per la camera ma una luce
    ambiente debolissima per non avere ombre del tutto nere."""
    bpy.data.objects['rivelatore'].hide_render = True
    for nome, (_, dist, energia, misura) in LUCI_FOTO.items():
        Ld = bpy.data.lights.new(nome, 'AREA'); Ld.energy = energia; Ld.size = misura
        Ld.color = (1.0, 0.97, 0.92) if nome == 'chiave' else (0.92, 0.96, 1.0)
        lo = bpy.data.objects.new(nome, Ld); sc.collection.objects.link(lo)
    nt = sc.world.node_tree; N, L = nt.nodes, nt.links
    bg = N['Background']; bg.inputs['Color'].default_value = (0.02, 0.02, 0.024, 1)
    lp = N.new('ShaderNodeLightPath'); nero = N.new('ShaderNodeBackground')
    nero.inputs['Color'].default_value = (0, 0, 0, 1)
    mix = N.new('ShaderNodeMixShader')
    L.new(lp.outputs['Is Camera Ray'], mix.inputs['Fac'])
    L.new(bg.outputs['Background'], mix.inputs[1]); L.new(nero.outputs['Background'], mix.inputs[2])
    L.new(mix.outputs['Shader'], N['World Output'].inputs['Surface'])
    sc.cycles.max_bounces = 3
    sc.cycles.diffuse_bounces = 1
    sc.cycles.glossy_bounces = 1
    sc.cycles.transmission_bounces = 0
    sc.cycles.transparent_max_bounces = 8     # dissolvenze trasparenti
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Medium High Contrast'


def piazza_luci_foto(cam_pos, R, bersaglio):
    """Mette le luci della resa fotografica attorno alla camera (R: rotazione della camera)."""
    for nome, (d, dist, _, _) in LUCI_FOTO.items():
        lo = bpy.data.objects[nome]
        lo.location = Vector(bersaglio) + R @ (Vector(d).normalized() * dist)
        lo.rotation_euler = (Vector(bersaglio) - lo.location).to_track_quat('-Z', 'Y').to_euler()


def carica_specie(nome, sc, posizione=(0, 0, 0), rot_z=0.0, ao_cotta=False, stile='sem'):
    d = np.load(os.path.join(MESH, f'{nome}.npz'))
    piv = bpy.data.objects.new(f'{nome}_perno', None); sc.collection.objects.link(piv)
    piv.location = posizione; piv.rotation_euler = (0, 0, rot_z)
    if stile == 'foto':
        mat = materiale_foto(f'foto_{nome}', ao_cotta=ao_cotta)
    else:
        mat = materiale_sem(f'sem_{nome}', ao_cotta=ao_cotta)
    ob = crea_mesh(nome, d['v'], d['f'], sc.collection); ob.data.materials.append(mat); ob.parent = piv
    if stile == 'foto':
        import forme
        at = ob.data.attributes.new('ventosa', 'FLOAT', 'POINT')
        at.data.foreach_set('value', forme.maschera_ventose(nome, d['v']))
    parti = [ob]
    if 'hv' in d:
        if stile == 'foto':
            mh = materiale_foto(f'foto_uncini_{nome}', tipo='uncini', ao_cotta=ao_cotta)
        else:
            mh = materiale_sem(f'sem_uncini_{nome}', grana=0.15, papille=0.0, ao_cotta=ao_cotta)
        hk = crea_mesh(f'{nome}_uncini', d['hv'], d['hf'], sc.collection); hk.data.materials.append(mh); hk.parent = piv
        parti.append(hk)
    if ao_cotta:
        # cuocio testa e uncini insieme (gli uncini fanno ombra al rostello e viceversa)
        for o in parti:
            cuoci_ao(o, sc, os.path.join(MESH, f'{o.name}_ao.npz'), os.path.join(MESH, f'{nome}.npz'))
    return piv


def camera(sc, pos, guarda, focale=90):
    cam = bpy.data.cameras.new('cam'); cam.lens = focale; cam.clip_start = 0.05; cam.clip_end = 100
    co = bpy.data.objects.new('cam', cam); sc.collection.objects.link(co)
    co.location = pos
    co.rotation_euler = (Vector(guarda) - Vector(pos)).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = co
    return co


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--still', default='solium')
    ap.add_argument('--out', default=os.path.join(QUI, 'prova.png'))
    ap.add_argument('--campioni', type=int, default=48)
    ap.add_argument('--vista', default='tre_quarti')
    ap.add_argument('--ao_cotta', action='store_true')
    ap.add_argument('--stile', default='sem', choices=['sem', 'foto'])
    ap.add_argument('--fstop', type=float, default=0.0, help='profondità di campo (0 = tutto a fuoco)')
    a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:])
    sc = prepara(a.campioni, a.stile)
    if a.still == 'tutte':
        for i, n in enumerate(['solium', 'asiatica', 'saginata']):
            carica_specie(n, sc, posizione=((i - 1) * 1.45, 0, 0), rot_z=0.35, ao_cotta=a.ao_cotta, stile=a.stile)
        pos, guarda, foc = (0, -8.6, 4.4), (0, 0, -0.30), 70
    else:
        carica_specie(a.still, sc, rot_z=0.35, ao_cotta=a.ao_cotta, stile=a.stile)
        pos, guarda, foc = {
            'vicino': ((0.0, -3.4, 1.7), (0, 0, 0.0), 80),
            'ventosa': ((1.5, -2.3, 1.2), (0.30, -0.15, 0.05), 85),
            'alto': ((0.3, -1.2, 5.2), (0, 0, 0.1), 80),
            'lato': ((-2.6, -4.6, 0.9), (0, 0, -0.35), 75),
        }.get(a.vista, ((0.0, -6.2, 2.9), (0, 0, -0.12), 80))
    cam = camera(sc, pos, guarda, focale=foc)
    if a.stile == 'foto':
        piazza_luci_foto(Vector(pos), cam.matrix_world.to_3x3(), guarda)
    if a.fstop > 0:
        cam.data.dof.use_dof = True
        cam.data.dof.focus_distance = (Vector(pos) - Vector(guarda)).length
        cam.data.dof.aperture_fstop = a.fstop
    sc.render.filepath = a.out
    import time; t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print('scritto', a.out, f'{time.time() - t0:.1f} s')
