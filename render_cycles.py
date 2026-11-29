#!/usr/bin/env python3
"""
Render della coppia di Schistosoma mansoni con Blender Cycles (path tracing).

Geometria e movimento vengono da schistosoma_coppia.html, esportati fotogramma per
fotogramma con export_coppia.mjs. Rispetto alla scena WebGL qui ci sono:
  * le tre softbox come vere luci ad area, con ombre morbide;
  * tessuto traslucido (subsurface scattering) e luce indiretta fra i corpi;
  * tubercoli in rilievo vero: suddivisione adattiva + displacement dalla mappa dei tubercoli;
  * profondità di campo da fotografia macro.

Uso (modulo bpy: pip install bpy==5.3.0):
  python render_cycles.py --frames frames --out render --start 0 --end 599 --samples 16 --dicing 3 --exposure 1.1 --fstop 0.6
Su un Mac con Apple Silicon, con l'app Blender e la GPU (Metal):
  /Applications/Blender.app/Contents/MacOS/Blender -b -P render_cycles.py -- --device METAL --frames frames --out render ...
"""
import argparse
import base64
import json
import math
import os
import sys
import time

import numpy as np
import bpy
from mathutils import Matrix, Quaternion, Vector

ap = argparse.ArgumentParser()
ap.add_argument('--frames', default='frames')
ap.add_argument('--out', default='render')
ap.add_argument('--start', type=int, default=0)
ap.add_argument('--end', type=int, default=0)
ap.add_argument('--step', type=int, default=1)
ap.add_argument('--samples', type=int, default=64)
ap.add_argument('--w', type=int, default=1920)
ap.add_argument('--h', type=int, default=1080)
ap.add_argument('--fstop', type=float, default=0.9)      # profondità di campo (valore empirico)
ap.add_argument('--exposure', type=float, default=0.0)
ap.add_argument('--key', type=float, default=1.0)        # moltiplicatori delle tre softbox
ap.add_argument('--fill', type=float, default=0.5)
ap.add_argument('--rim', type=float, default=1.0)
ap.add_argument('--sss', type=float, default=1.0)        # moltiplicatore della traslucenza
ap.add_argument('--disp', type=float, default=1.0)       # moltiplicatore del rilievo dei tubercoli
ap.add_argument('--dicing', type=float, default=1.0)     # dimensione dei micropoligoni (pixel)
ap.add_argument('--sss-method', default='RANDOM_WALK')
ap.add_argument('--coat', type=float, default=0.0)       # strato lucido (oltre ~0.1 dà un aspetto plastico)
ap.add_argument('--micro', type=float, default=1.3)      # intensità di rughe e microrilievo del tegumento (bump)
ap.add_argument('--mottle', type=float, default=1.5)     # intensità delle variazioni di colore e lucidità
ap.add_argument('--cavity', type=float, default=0.7)     # scurimento nelle pieghe (occlusione locale)
ap.add_argument('--skip-existing', action='store_true')
ap.add_argument('--device', default='CPU', help='CPU oppure METAL, CUDA, OPTIX, HIP, ONEAPI')
# con 'blender -b -P render_cycles.py -- ...' gli argomenti dello script sono quelli dopo '--'
args = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:])

FR_DIR = args.frames
os.makedirs(args.out, exist_ok=True)
st = json.load(open(os.path.join(FR_DIR, 'static.json')))
MR, K1, FRn, FK = st['MR'], st['K1'], st['FR'], st['FK']


def b64(s, dtype=np.float32):
    return np.frombuffer(base64.b64decode(s), dtype=dtype)


# ------------------------------------------------------------------ scena vuota
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
world = bpy.data.worlds.new('nero')
world.color = (0, 0, 0)
try:
    world.use_nodes = True
except Exception:
    pass
if world.node_tree:
    for n in world.node_tree.nodes:
        if n.bl_idname == 'ShaderNodeBackground':
            n.inputs['Color'].default_value = (0, 0, 0, 1)
            n.inputs['Strength'].default_value = 0.0
sc.world = world


# ------------------------------------------------------------------ mesh ad anelli
def ring_mesh(name, R, Kp, front_male, uv, col):
    """Tubo di R anelli con Kp punti (l'ultimo duplica il primo). Il primo e l'ultimo anello
    (raggio ~0) diventano un solo vertice; le giunzioni sono saldate."""
    K = Kp - 1
    pole_e = 1 + (R - 2) * K
    nv = pole_e + 1

    def v(i, j):
        if i == 0:
            return 0
        if i == R - 1:
            return pole_e
        return 1 + (i - 1) * K + (j % K)

    faces, src = [], []
    for i in range(R - 1):
        for j in range(K):
            a, b, c, d = (i, j), (i, j + 1), (i + 1, j), (i + 1, j + 1)
            quad = [a, b, d, c] if front_male else [a, c, d, b]
            ids, keep = [], []
            for q in quad:
                vid = v(*q)
                if vid in ids:
                    continue
                ids.append(vid)
                keep.append(q)
            faces.append(ids)
            src.append(keep)
    me = bpy.data.meshes.new(name)
    me.from_pydata([(0.0, 0.0, 0.0)] * nv, [], faces)
    me.update()
    # attributi per angolo (UV e colore), letti dalla griglia originale (i, j) con j non ridotto
    flat = np.array([i * Kp + j for keep in src for (i, j) in keep], dtype=np.int64)
    uvl = me.uv_layers.new(name='UVMap')
    uvl.data.foreach_set('uv', uv.reshape(-1, 2)[flat].ravel().astype(np.float32))
    ca = me.color_attributes.new(name='col', type='FLOAT_COLOR', domain='CORNER')
    c = col.reshape(-1, 3)[flat]
    ca.data.foreach_set('color', np.concatenate([c, np.ones((len(c), 1), np.float32)], axis=1).ravel())
    me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), dtype=bool))
    me.update()
    return me, K


def ring_positions(pos, R, Kp):
    p = pos.reshape(R, Kp, 3)[:, :-1, :]
    out = np.empty((2 + (R - 2) * (Kp - 1), 3), np.float32)
    out[0] = p[0].mean(axis=0)
    out[1:-1] = p[1:-1].reshape(-1, 3)
    out[-1] = p[-1].mean(axis=0)
    return out


male_me, _ = ring_mesh('maschio', MR, K1, True, b64(st['maleUV']), b64(st['maleCol']))
fem_me, _ = ring_mesh('femmina', FRn, FK, False, b64(st['femUV']), b64(st['femCol']))

# ventosa ventrale: solido di rivoluzione (segmenti × punti del profilo), giunzione e poli saldati
vd = st['ventral']
vpos = b64(vd['pos']).reshape(-1, 3)
vuv = b64(vd['uv']).reshape(-1, 2)
vidx = b64(vd['index'], np.uint32).reshape(-1, 3)
npts = int(vidx[0][2] - vidx[0][0]) if False else None
# ricava il numero di punti del profilo dal primo triangolo (a, b=a+n, d=a+1)
nprof = int(vidx[0][1] - vidx[0][0])
nseg = len(vpos) // nprof - 1


def vv(j, i):
    if i == 0:
        return 0
    if i == nprof - 1:
        return 1
    return 2 + (j % nseg) * (nprof - 2) + (i - 1)


vverts = [(0.0, 0.0, 0.0)] * (2 + nseg * (nprof - 2))
vverts[0] = tuple(vpos[0])
vverts[1] = tuple(vpos[nprof - 1])
for j in range(nseg):
    for i in range(1, nprof - 1):
        vverts[vv(j, i)] = tuple(vpos[j * nprof + i])
vfaces, vsrc = [], []
for j in range(nseg):
    for i in range(nprof - 1):
        quad = [(j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1)]
        ids, keep = [], []
        for q in quad:
            vid = vv(*q)
            if vid in ids:
                continue
            ids.append(vid)
            keep.append(q)
        vfaces.append(ids)
        vsrc.append(keep)
ven_me = bpy.data.meshes.new('ventosa')
ven_me.from_pydata(vverts, [], vfaces)
ven_me.update()
flat = np.array([j * nprof + i for keep in vsrc for (j, i) in keep], dtype=np.int64)
ven_me.uv_layers.new(name='UVMap').data.foreach_set('uv', vuv[flat].ravel().astype(np.float32))
ven_me.polygons.foreach_set('use_smooth', np.ones(len(ven_me.polygons), dtype=bool))
ven_me.update()


# ------------------------------------------------------------------ materiali
def image(name, colorspace, repeat):
    im = bpy.data.images.load(os.path.join(FR_DIR, name))
    im.colorspace_settings.name = colorspace
    return im


img_bump = image('texMaleBump.png', 'Non-Color', False)
img_col = image('texMaleCol.png', 'sRGB', False)
img_fem = image('texFem.png', 'Non-Color', True)


def new_material(name):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')
    out = next(n for n in nt.nodes if n.bl_idname == 'ShaderNodeOutputMaterial')
    return m, nt, bsdf, out


def tex_node(nt, img, extension, uvname='UVMap'):
    uvn = nt.nodes.new('ShaderNodeUVMap')
    uvn.uv_map = uvname
    t = nt.nodes.new('ShaderNodeTexImage')
    t.image = img
    t.extension = extension
    t.interpolation = 'Cubic'
    nt.links.new(uvn.outputs['UV'], t.inputs['Vector'])
    return t


def tissue(bsdf, radius, scale, rough, coat, sheen):
    bsdf.subsurface_method = args.sss_method
    bsdf.inputs['Subsurface Weight'].default_value = 1.0
    bsdf.inputs['Subsurface Radius'].default_value = radius
    bsdf.inputs['Subsurface Scale'].default_value = scale * args.sss
    bsdf.inputs['Roughness'].default_value = rough
    bsdf.inputs['Coat Weight'].default_value = coat * args.coat
    bsdf.inputs['Coat Roughness'].default_value = 0.3
    bsdf.inputs['Sheen Weight'].default_value = sheen
    bsdf.inputs['Sheen Roughness'].default_value = 0.4


def uv_noise(nt, sx, sy, noise_scale, detail=4.0):
    """Rumore legato alle coordinate UV: resta attaccato al corpo mentre si muove."""
    uvn = nt.nodes.new('ShaderNodeUVMap')
    uvn.uv_map = 'UVMap'
    mp = nt.nodes.new('ShaderNodeMapping')
    mp.inputs['Scale'].default_value = (sx, sy, 1.0)
    nt.links.new(uvn.outputs['UV'], mp.inputs['Vector'])
    nz = nt.nodes.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = noise_scale
    nz.inputs['Detail'].default_value = detail
    nz.inputs['Roughness'].default_value = 0.55
    nt.links.new(mp.outputs['Vector'], nz.inputs['Vector'])
    return nz.outputs['Fac']


def uv_mm(nt, sx, sy):
    """Coordinate UV riportate in millimetri sul corpo (sx, sy = mm coperti da u e v)."""
    uvn = nt.nodes.new('ShaderNodeUVMap')
    uvn.uv_map = 'UVMap'
    mp = nt.nodes.new('ShaderNodeMapping')
    mp.inputs['Scale'].default_value = (sx, sy, 1.0)
    nt.links.new(uvn.outputs['UV'], mp.inputs['Vector'])
    return mp.outputs['Vector']


def math_node(nt, op, a, b=None, c=None):
    m = nt.nodes.new('ShaderNodeMath')
    m.operation = op
    for k, v in enumerate((a, b, c)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            m.inputs[k].default_value = v
        else:
            nt.links.new(v, m.inputs[k])
    return m.outputs['Value']


def noise(nt, vec, scale, detail=3.0, rough=0.55):
    nz = nt.nodes.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = scale
    nz.inputs['Detail'].default_value = detail
    nz.inputs['Roughness'].default_value = rough
    nt.links.new(vec, nz.inputs['Vector'])
    return nz.outputs['Fac']


def skin_detail(nt, bsdf, base_color, sx, sy, wrinkle, rough_lo, rough_hi, seed, cav_k=1.0):
    """Tegumento vivo invece di gomma liscia: rughe trasversali irregolari e microrilievo (bump),
    macchie di colore, lucidità variabile e pieghe più scure."""
    vec = uv_mm(nt, sx, sy)
    off = nt.nodes.new('ShaderNodeVectorMath')            # seme diverso per ogni materiale
    off.operation = 'ADD'
    off.inputs[1].default_value = (seed, seed * 1.7, 0.0)
    nt.links.new(vec, off.inputs[0])
    vec = off.outputs['Vector']
    # rughe: bande lungo il corpo, deformate dal rumore così non sembrano anelli regolari
    wv = nt.nodes.new('ShaderNodeTexWave')
    wv.wave_type = 'BANDS'
    wv.bands_direction = 'X'
    wv.inputs['Scale'].default_value = wrinkle
    wv.inputs['Distortion'].default_value = 9.0
    wv.inputs['Detail'].default_value = 3.0
    wv.inputs['Detail Scale'].default_value = 1.5
    nt.links.new(vec, wv.inputs['Vector'])
    folds = math_node(nt, 'MULTIPLY', wv.outputs['Fac'], noise(nt, vec, 3.0, 2.0))     # rughe a tratti
    micro = noise(nt, vec, 90.0, 4.0, 0.6)                                             # grana fine
    height = math_node(nt, 'MULTIPLY_ADD', folds, 1.0, math_node(nt, 'MULTIPLY', micro, 0.35))
    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = 0.9
    bump.inputs['Distance'].default_value = 0.01 * args.micro
    nt.links.new(height, bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    # macchie di colore a due scale (zone più scure e più rosate, come nel tessuto vero)
    blot = math_node(nt, 'MULTIPLY_ADD', noise(nt, vec, 1.2, 3.0), 0.6, math_node(nt, 'MULTIPLY', noise(nt, vec, 6.0, 2.0), 0.4))
    tone = nt.nodes.new('ShaderNodeMapRange')
    tone.inputs['From Min'].default_value = 0.3
    tone.inputs['From Max'].default_value = 0.7
    tone.inputs['To Min'].default_value = 1.0 - 0.22 * args.mottle
    tone.inputs['To Max'].default_value = 1.0 + 0.12 * args.mottle
    nt.links.new(blot, tone.inputs['Value'])
    mul = nt.nodes.new('ShaderNodeMix')
    mul.data_type = 'RGBA'
    mul.blend_type = 'MULTIPLY'
    mul.inputs['Factor'].default_value = 1.0
    nt.links.new(base_color, mul.inputs['A'])
    nt.links.new(tone.outputs['Result'], mul.inputs['B'])
    col = mul.outputs['Result']
    # pieghe e solchi più scuri: occlusione calcolata solo sull'oggetto stesso, a corto raggio
    if args.cavity > 0:
        ao = nt.nodes.new('ShaderNodeAmbientOcclusion')
        ao.only_local = True
        ao.samples = 8
        ao.inputs['Distance'].default_value = 0.06
        cav = nt.nodes.new('ShaderNodeMapRange')
        cav.inputs['To Min'].default_value = 1.0 - 0.45 * args.cavity * cav_k
        cav.inputs['To Max'].default_value = 1.0
        nt.links.new(ao.outputs['AO'], cav.inputs['Value'])
        m2 = nt.nodes.new('ShaderNodeMix')
        m2.data_type = 'RGBA'
        m2.blend_type = 'MULTIPLY'
        m2.inputs['Factor'].default_value = 1.0
        nt.links.new(col, m2.inputs['A'])
        nt.links.new(cav.outputs['Result'], m2.inputs['B'])
        col = m2.outputs['Result']
    nt.links.new(col, bsdf.inputs['Base Color'])
    # lucidità non uniforme: il tessuto umido ha zone più opache e più lucide
    rg = nt.nodes.new('ShaderNodeMapRange')
    rg.inputs['From Min'].default_value = 0.3
    rg.inputs['From Max'].default_value = 0.7
    rg.inputs['To Min'].default_value = rough_lo
    rg.inputs['To Max'].default_value = rough_hi
    nt.links.new(noise(nt, vec, 4.0, 3.0), rg.inputs['Value'])
    nt.links.new(rg.outputs['Result'], bsdf.inputs['Roughness'])


def add_heights(nt, a, b, wb):
    m = nt.nodes.new('ShaderNodeMath')
    m.operation = 'MULTIPLY_ADD'
    nt.links.new(b, m.inputs[0])
    m.inputs[1].default_value = wb
    nt.links.new(a, m.inputs[2])
    return m.outputs['Value']


def displacement(m, nt, out, height_socket, scale):
    d = nt.nodes.new('ShaderNodeDisplacement')
    d.inputs['Midlevel'].default_value = 0.0
    d.inputs['Scale'].default_value = scale
    nt.links.new(height_socket, d.inputs['Height'])
    nt.links.new(d.outputs['Displacement'], out.inputs['Displacement'])
    m.displacement_method = 'BOTH'
    m.max_vertex_displacement = max(0.02, scale * 1.5)


# maschio: colore = mappa (tegumento + apici chiari dei tubercoli) × colore per vertice
mat_m, nt, bsdf, out = new_material('tegumento maschio')
tc = tex_node(nt, img_col, 'EXTEND')
vc = nt.nodes.new('ShaderNodeVertexColor')
vc.layer_name = 'col'
mix = nt.nodes.new('ShaderNodeMix')
mix.data_type = 'RGBA'
mix.blend_type = 'MULTIPLY'
mix.inputs['Factor'].default_value = 1.0
flat = nt.nodes.new('ShaderNodeMix')       # attenua il colore chiaro degli apici: conta il rilievo
flat.data_type = 'RGBA'
flat.inputs['Factor'].default_value = 0.4
flat.inputs['B'].default_value = (0.686, 0.468, 0.371, 1.0)   # tegumento senza tubercoli (216,182,164 sRGB)
nt.links.new(tc.outputs['Color'], flat.inputs['A'])
nt.links.new(flat.outputs['Result'], mix.inputs['A'])
nt.links.new(vc.outputs['Color'], mix.inputs['B'])
tissue(bsdf, (1.0, 0.55, 0.38), 0.006, 0.55, 0.18, 0.12)
skin_detail(nt, bsdf, mix.outputs['Result'], 10.0, 3.0, 22.0, 0.45, 0.8, 0.0)
tb = tex_node(nt, img_bump, 'EXTEND')
# u copre 10 mm, v circa 3 mm di profilo: scala anisotropa per avere grani tondi di ~0,1–0,2 mm
h = add_heights(nt, tb.outputs['Color'], uv_noise(nt, 10.0, 3.0, 7.0), 0.35)
displacement(mat_m, nt, out, h, 0.016 * args.disp)

# femmina: colore per vertice (chiaro, macchiettato), più traslucida, superficie fine
mat_f, nt, bsdf, out = new_material('tegumento femmina')
vc = nt.nodes.new('ShaderNodeVertexColor')
vc.layer_name = 'col'
tissue(bsdf, (1.0, 0.7, 0.55), 0.01, 0.5, 0.2, 0.1)
skin_detail(nt, bsdf, vc.outputs['Color'], 2.0, 0.7, 30.0, 0.4, 0.75, 37.0, cav_k=0.5)
tf = tex_node(nt, img_fem, 'REPEAT')
# u in unità di 2 mm lungo il corpo, v sulla circonferenza (~0,7 mm)
h = add_heights(nt, tf.outputs['Color'], uv_noise(nt, 2.0, 0.7, 9.0), 1.6)
displacement(mat_f, nt, out, h, 0.004 * args.disp)

# ventosa ventrale: muscolo più compatto, pieghe fini
mat_v, nt, bsdf, out = new_material('ventosa')
rgb = nt.nodes.new('ShaderNodeRGB')
rgb.outputs['Color'].default_value = (*st['suckerColor'], 1.0)
tissue(bsdf, (1.0, 0.55, 0.38), 0.006, 0.5, 0.2, 0.12)
skin_detail(nt, bsdf, rgb.outputs['Color'], 1.0, 1.0, 40.0, 0.45, 0.75, 71.0)
tv = tex_node(nt, img_fem, 'REPEAT')
displacement(mat_v, nt, out, tv.outputs['Color'], 0.003 * args.disp)


# ------------------------------------------------------------------ oggetti
def add_object(name, me, mat, pixel):
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    me.materials.append(mat)
    mod = ob.modifiers.new('suddivisione', 'SUBSURF')
    mod.levels = 0
    mod.render_levels = 2
    mod.use_adaptive_subdivision = True
    mod.adaptive_space = 'PIXEL'
    mod.adaptive_pixel_size = pixel
    return ob


ob_m = add_object('maschio', male_me, mat_m, args.dicing)
ob_f = add_object('femmina', fem_me, mat_f, args.dicing)
ob_v = add_object('ventosa', ven_me, mat_v, args.dicing)

# camera
cam_d = bpy.data.cameras.new('camera')
cam_d.sensor_fit = 'VERTICAL'
cam_d.sensor_height = 24.0
cam_d.clip_start = 0.05
cam_d.clip_end = 200.0
cam_d.dof.use_dof = args.fstop > 0
cam_d.dof.aperture_fstop = max(args.fstop, 0.01)
cam = bpy.data.objects.new('camera', cam_d)
sc.collection.objects.link(cam)
sc.camera = cam

# tre softbox: luci ad area rettangolari, potenza ∝ luminanza × area (come nella scena WebGL)
GAIN = {0: args.key, 1: args.fill, 2: args.rim}
softboxes = []
for k, L in enumerate(st['lights']):
    ld = bpy.data.lights.new(['key', 'fill', 'rim'][k], 'AREA')
    ld.shape = 'RECTANGLE'
    ld.size, ld.size_y = L['w'], L['h']
    ld.color = L['color']
    ld.energy = 1.86 * L['intensity'] * L['w'] * L['h'] * GAIN.get(k, 1.0)
    ld.use_shadow = True
    lo = bpy.data.objects.new(ld.name, ld)
    sc.collection.objects.link(lo)
    softboxes.append((lo, Vector(L['pos'])))


def look_at_matrix(loc, target, up=Vector((0, 1, 0))):
    z = (loc - target).normalized()            # la luce emette lungo -Z locale, come in three.js
    x = up.cross(z).normalized()
    y = z.cross(x)
    m = Matrix((x, y, z)).transposed().to_4x4()
    m.translation = loc
    return m


# ------------------------------------------------------------------ impostazioni di render
sc.render.engine = 'CYCLES'
cy = sc.cycles
cy.device = 'CPU'
if args.device != 'CPU':
    cprefs = bpy.context.preferences.addons['cycles'].preferences
    cprefs.compute_device_type = args.device
    for fn in ('refresh_devices', 'get_devices'):
        if hasattr(cprefs, fn):
            getattr(cprefs, fn)()
            break
    gpus = [d for d in cprefs.devices if d.type == args.device]
    for d in cprefs.devices:
        d.use = d.type == args.device
    if gpus:
        cy.device = 'GPU'
        try:
            cy.denoising_use_gpu = True
        except Exception:
            pass
    print('dispositivi:', [(d.name, d.type, d.use) for d in cprefs.devices])
cy.samples = args.samples
cy.use_adaptive_sampling = True
cy.adaptive_threshold = 0.02
cy.use_denoising = True
try:
    cy.denoiser = 'OPENIMAGEDENOISE'
    cy.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
except Exception as e:
    print('denoiser:', e)
cy.max_bounces = 8
cy.diffuse_bounces = 3
cy.glossy_bounces = 3
cy.transmission_bounces = 2
cy.volume_bounces = 0
cy.transparent_max_bounces = 4
cy.caustics_reflective = False
cy.caustics_refractive = False
cy.dicing_rate = 1.0
cy.offscreen_dicing_scale = 4.0
try:
    cy.use_animated_seed = True
except Exception:
    pass
sc.render.resolution_x = args.w
sc.render.resolution_y = args.h
sc.render.resolution_percentage = 100
sc.render.use_persistent_data = True
sc.render.image_settings.file_format = 'PNG'
sc.render.image_settings.color_depth = '8'
try:
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Base Contrast'
except Exception as e:
    print('color management:', e)
sc.view_settings.exposure = args.exposure
print('render:', cy.samples, 'campioni, denoiser', getattr(cy, 'denoiser', '?'),
      '| vista', sc.view_settings.view_transform, '/', sc.view_settings.look)

# ------------------------------------------------------------------ fotogrammi
HEAD = 26
n_male = MR * K1 * 3
n_fem = FRn * FK * 3
for f in range(args.start, args.end + 1, args.step):
    outp = os.path.join(args.out, f'f{f:04d}.png')
    if args.skip_existing and os.path.exists(outp):
        continue
    t0 = time.time()
    raw = np.fromfile(os.path.join(FR_DIR, f'f{f:04d}.bin'), dtype=np.float32)
    head, male, fem = raw[:HEAD], raw[HEAD:HEAD + n_male], raw[HEAD + n_male:HEAD + n_male + n_fem]
    male_me.vertices.foreach_set('co', ring_positions(male, MR, K1).ravel())
    male_me.update()
    fem_me.vertices.foreach_set('co', ring_positions(fem, FRn, FK).ravel())
    fem_me.update()
    mv = head[0:16]
    ob_v.matrix_world = Matrix([[mv[c * 4 + r] for c in range(4)] for r in range(4)])
    cp, cq, fov = Vector(head[16:19]), head[19:23], float(head[23])
    rig_y = float(head[25])
    cam.matrix_world = Matrix.Translation(cp) @ Quaternion((cq[3], cq[0], cq[1], cq[2])).to_matrix().to_4x4()
    cam_d.lens = 12.0 / math.tan(math.radians(fov) / 2)
    cam_d.dof.focus_distance = cp.length            # fuoco sul centro della coppia
    rot = Matrix.Rotation(rig_y, 4, Vector((0, 1, 0)))
    for lo, p in softboxes:
        lo.matrix_world = look_at_matrix((rot @ p.to_4d()).to_3d(), Vector((0, 0, 0)))
    sc.render.filepath = outp
    bpy.ops.render.render(write_still=True)
    print(f'fotogramma {f}: {time.time() - t0:.1f} s', flush=True)
