"""Costruisce la scena Blender di Clonorchis sinensis (unità: 1 = 1 mm).

Uso:  python build_scene.py [--out clonorchis.blend]
(con bpy come modulo Python, oppure: blender -b -P build_scene.py -- --out ...)

La scena contiene:
- corpo lenticolare a margini sottili, con UV per la mappa degli organi (tex/*.png);
- materiale opaco con subsurface scattering (nessun riflesso speculare apprezzabile);
- armatura di NB ossa con un keyframe per fotogramma (movimento dell'avantcorpo di moto.py, dai filmati di F. hepatica);
- due shape key in quadratura per i festoni dei margini che scorrono;
- tre luci ad area, sfondo nero, camera fissa.
"""
import bpy, math, os, sys
from mathutils import Matrix, Vector
from bpy_extras import anim_utils

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from forma import L0, W, T, prof_w, prof_t, smooth
import moto

FPS, DUR = 30, 20.0
NFR = int(FPS * DUR)

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
args = {}
for i, a in enumerate(argv):
    if a.startswith('--'):
        args[a[2:]] = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith('--') else True
OUT = os.path.abspath(args.get('out', os.path.join(HERE, 'clonorchis.blend')))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
scene.unit_settings.scale_length = 0.001
scene.unit_settings.length_unit = 'MILLIMETERS'
scene.render.fps = FPS
scene.frame_start, scene.frame_end = 1, NFR

# ------------------------------------------------------------------ corpo
NU, NR = 230, 64
rings = []
for k in range(1, NU + 1):
    rings.append(0.5 - 0.5 * math.cos(math.pi * k / (NU + 1)))   # più fitto alle estremità
verts, vu, vc = [], [], []
for u in rings:
    hw, ht = W * prof_w(u), T * prof_t(u)
    x = (0.5 - u) * L0
    for j in range(NR):
        th = 2 * math.pi * j / NR
        c, s = math.cos(th), math.sin(th)
        verts.append((x, hw * c, ht * s * (0.18 + 0.82 * abs(s))))   # sezione lenticolare
        vu.append(u)
        vc.append(c)
head_pole = len(verts); verts.append((0.5 * L0, 0, 0)); vu.append(0.0); vc.append(0.0)
tail_pole = len(verts); verts.append((-0.5 * L0, 0, 0)); vu.append(1.0); vc.append(0.0)
faces = []
for k in range(NU - 1):
    a0, b0 = k * NR, (k + 1) * NR
    for j in range(NR):
        j1 = (j + 1) % NR
        faces.append((a0 + j, a0 + j1, b0 + j1, b0 + j))
for j in range(NR):
    faces.append((head_pole, (j + 1) % NR, j))
    a = (NU - 1) * NR
    faces.append((tail_pole, a + j, a + (j + 1) % NR))
me = bpy.data.meshes.new('corpo')
me.from_pydata(verts, [], faces)
import bmesh
bm = bmesh.new(); bm.from_mesh(me)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
bm.to_mesh(me); bm.free()
me.update()
# UV: U lungo il corpo, V = posizione trasversale sulla semilarghezza (dorso e ventre condividono la mappa)
uvl = me.uv_layers.new(name='organi')
for poly in me.polygons:
    for li in poly.loop_indices:
        vi = me.loops[li].vertex_index
        uvl.data[li].uv = (vu[vi], 0.5 * (vc[vi] + 1))
for p in me.polygons:
    p.use_smooth = True
body = bpy.data.objects.new('Clonorchis', me)
scene.collection.objects.link(body)

# gruppi di vertici: ogni vertice segue le due ossa più vicine lungo il corpo
NB = moto.NB
groups = [body.vertex_groups.new(name=f'osso_{i:02d}') for i in range(NB)]
for vi, u in enumerate(vu):
    f = u * NB - 0.5
    i0 = math.floor(f)
    w1 = f - i0
    for i, w in ((i0, 1 - w1), (i0 + 1, w1)):
        i = min(max(i, 0), NB - 1)
        if w > 1e-4:
            groups[i].add([vi], w, 'ADD')

# festoni dei margini: due forme in quadratura (seno e coseno) -> onda che scorre
body.shape_key_add(name='Base')
ka = body.shape_key_add(name='festoni_a')
kb = body.shape_key_add(name='festoni_b')
for k in (ka, kb):
    k.slider_min, k.slider_max = -1.0, 1.0
KW = 2 * math.pi / 1.5
for vi, (u, c) in enumerate(zip(vu, vc)):
    amp = abs(c) ** 4 * smooth(0.05, 0.2, u) * smooth(0.62, 0.38, u)
    if amp < 1e-5:
        continue
    x = verts[vi][0]
    # lunghezza d'onda irregolare, diversa sui due lati
    ph = KW * x + 1.1 * math.sin(0.7 * x + (0.0 if c > 0 else 2.0)) + (0.0 if c > 0 else 1.9)
    base = Vector(verts[vi])
    ka.data[vi].co = base + Vector((0, 0, amp * math.sin(ph)))
    kb.data[vi].co = base + Vector((0, 0, amp * math.cos(ph)))

# ------------------------------------------------------------------ armatura
ad = bpy.data.armatures.new('scheletro')
arm = bpy.data.objects.new('scheletro', ad)
scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode='EDIT')
for i in range(NB):
    b = ad.edit_bones.new(f'osso_{i:02d}')
    b.head = ((0.5 - (i + 1) / NB) * L0, 0, 0)      # estremità posteriore dell'osso
    b.tail = ((0.5 - i / NB) * L0, 0, 0)            # verso la testa
    b.roll = 0.0
bpy.ops.object.mode_set(mode='OBJECT')
ad.display_type = 'BBONE'
arm.show_in_front = True
body.parent = arm
mod = body.modifiers.new('Armatura', 'ARMATURE')
mod.object = arm
sub = body.modifiers.new('Suddivisione', 'SUBSURF')
sub.levels, sub.render_levels = 1, 2

rest_inv = {}
for b in ad.bones:
    rest_inv[b.name] = b.matrix_local.inverted()
for pb in arm.pose.bones:
    pb.rotation_mode = 'QUATERNION'

# ------------------------------------------------------------------ keyframe: un fotogramma per volta
chan = {}            # (osso, proprietà, indice) -> lista di valori
kvals = {'a': [], 'b': []}
frame_pts = []
times = []
for f in range(1, NFR + 1):
    t = (f - 1) / FPS
    times.append(f)
    bones, s = moto.body(t)
    for i, bd in enumerate(bones):
        name = f'osso_{i:02d}'
        R = Matrix((bd['X'], bd['Y'], bd['Z'])).transposed()      # colonne = assi dell'osso
        M = Matrix.Translation(bd['head']) @ R.to_4x4() @ Matrix.Diagonal((bd['sx'], bd['sy'], bd['sz'], 1.0))
        basis = rest_inv[name] @ M
        loc, rot, sca = basis.decompose()
        for k in range(3):
            chan.setdefault((name, 'location', k), []).append(loc[k])
            chan.setdefault((name, 'scale', k), []).append(sca[k])
        for k in range(4):
            chan.setdefault((name, 'rotation_quaternion', k), []).append(rot[k])
    if f % 3 == 1:                                   # ingombro per l'inquadratura
        for i, bd in enumerate(bones):
            hw = W * prof_w((i + 0.5) / NB) * bd['sx']
            hd = Vector(bd['head'])
            for sgn in (-1, 1):
                frame_pts.append(hd + Vector(bd['X']) * hw * sgn)
        b0 = bones[0]
        frame_pts.append(Vector(b0['head']) + Vector(b0['Y']) * (L0 / NB) * b0['sy'])
    kvals['a'].append(s['ruf'] * math.cos(s['rufph']))
    kvals['b'].append(s['ruf'] * math.sin(s['rufph']))
    if f % 100 == 0:
        print('pose', f, '/', NFR, flush=True)

# continuità dei quaternioni (evita salti di segno)
for i in range(NB):
    name = f'osso_{i:02d}'
    q = [chan[(name, 'rotation_quaternion', k)] for k in range(4)]
    for n in range(1, NFR):
        if sum(q[k][n] * q[k][n - 1] for k in range(4)) < 0:
            for k in range(4):
                q[k][n] = -q[k][n]


def put_fcurves(idblock, slot_name, id_type, items):
    idblock.animation_data_create()
    act = bpy.data.actions.new(slot_name)
    slot = act.slots.new(id_type=id_type, name=slot_name)
    idblock.animation_data.action = act
    idblock.animation_data.action_slot = slot
    cb = anim_utils.action_ensure_channelbag_for_slot(act, slot)
    for path, index, group, vals in items:
        fc = cb.fcurves.new(path, index=index, group_name=group)
        fc.keyframe_points.add(len(vals))
        co = []
        for fr, v in zip(times, vals):
            co += [fr, v]
        fc.keyframe_points.foreach_set('co', co)
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'
        fc.update()


items = []
for (name, prop, k), vals in chan.items():
    items.append((f'pose.bones["{name}"].{prop}', k, name, vals))
put_fcurves(arm, 'movimento', 'OBJECT', items)
put_fcurves(me.shape_keys, 'festoni', 'KEY', [
    ('key_blocks["festoni_a"].value', 0, 'festoni', kvals['a']),
    ('key_blocks["festoni_b"].value', 0, 'festoni', kvals['b'])])

# ------------------------------------------------------------------ materiale
mat = bpy.data.materials.new('tessuto_vivo')
nt = mat.node_tree
nodes, links = nt.nodes, nt.links
bsdf = nodes.get('Principled BSDF')
tex_dir = os.path.join(HERE, 'tex')


def img_node(fn, noncolor, x, y):
    n = nodes.new('ShaderNodeTexImage')
    n.image = bpy.data.images.load(os.path.join(tex_dir, fn), check_existing=True)
    if noncolor:
        n.image.colorspace_settings.name = 'Non-Color'
    n.interpolation = 'Cubic'
    n.location = (x, y)
    return n


uvn = nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'organi'; uvn.location = (-1100, 0)
col = img_node('colore.png', False, -800, 300)
den = img_node('densita.png', True, -800, 0)
ril = img_node('rilievo.png', True, -800, -300)
for n in (col, den, ril):
    links.new(uvn.outputs['UV'], n.inputs['Vector'])
links.new(col.outputs['Color'], bsdf.inputs['Base Color'])
bsdf.subsurface_method = 'RANDOM_WALK'
bsdf.inputs['Subsurface Weight'].default_value = 1.0
bsdf.inputs['Subsurface Radius'].default_value = (1.0, 0.72, 0.5)
if 'Subsurface IOR' in bsdf.inputs:
    bsdf.inputs['Subsurface IOR'].default_value = 1.38
bsdf.inputs['Roughness'].default_value = 0.75
bsdf.inputs['Specular IOR Level'].default_value = 0.08     # niente lucido: tessuto opaco
bsdf.inputs['IOR'].default_value = 1.38
# negli organi il tessuto è più denso: il cammino medio di diffusione si accorcia
mr = nodes.new('ShaderNodeMapRange'); mr.location = (-450, 0)
mr.inputs['To Min'].default_value = 0.4
mr.inputs['To Max'].default_value = 0.14
links.new(den.outputs['Color'], mr.inputs['Value'])
links.new(mr.outputs['Result'], bsdf.inputs['Subsurface Scale'])
# rilievo degli organi + grana fine del tegumento
bump1 = nodes.new('ShaderNodeBump'); bump1.location = (-450, -300)
bump1.inputs['Strength'].default_value = 0.35
bump1.inputs['Distance'].default_value = 0.03
links.new(ril.outputs['Color'], bump1.inputs['Height'])
noi = nodes.new('ShaderNodeTexNoise'); noi.location = (-800, -600)
noi.inputs['Scale'].default_value = 14.0
noi.inputs['Detail'].default_value = 6.0
bump2 = nodes.new('ShaderNodeBump'); bump2.location = (-250, -450)
bump2.inputs['Strength'].default_value = 0.2
bump2.inputs['Distance'].default_value = 0.01
links.new(noi.outputs['Fac'], bump2.inputs['Height'])
links.new(bump1.outputs['Normal'], bump2.inputs['Normal'])
# rughe trasversali sottili e irregolari del tegumento (lungo U)
wv = nodes.new('ShaderNodeTexWave'); wv.location = (-800, -850)
wv.wave_type = 'BANDS'; wv.bands_direction = 'X'
wv.inputs['Scale'].default_value = 55.0
wv.inputs['Distortion'].default_value = 9.0
wv.inputs['Detail'].default_value = 3.0
links.new(uvn.outputs['UV'], wv.inputs['Vector'])
bump3 = nodes.new('ShaderNodeBump'); bump3.location = (-100, -600)
bump3.inputs['Strength'].default_value = 0.4
bump3.inputs['Distance'].default_value = 0.03
links.new(wv.outputs['Fac'], bump3.inputs['Height'])
links.new(bump2.outputs['Normal'], bump3.inputs['Normal'])
links.new(bump3.outputs['Normal'], bsdf.inputs['Normal'])
body.data.materials.append(mat)

# ------------------------------------------------------------------ luci e mondo
world = bpy.data.worlds.new('nero')
world.color = (0, 0, 0)
wn = world.node_tree.nodes.get('Background')
if wn:
    wn.inputs['Color'].default_value = (0, 0, 0, 1)
    wn.inputs['Strength'].default_value = 0.0
scene.world = world
# ------------------------------------------------------------------ camera fissa
cd = bpy.data.cameras.new('camera')
cd.lens = 50
cd.sensor_width = 36
cd.clip_start, cd.clip_end = 1.0, 2000.0
cam = bpy.data.objects.new('camera', cd)
# direzione fissa; centro e distanza scelti perché il verme resti nel quadro per tutta la clip
el, az, FILL = math.radians(46), math.radians(18), 0.86
back = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
fw = -back
rt = fw.cross(Vector((0, 0, 1))).normalized()
up = rt.cross(fw)
C0 = sum(frame_pts, Vector()) / len(frame_pts)
xs = [(p - C0).dot(rt) for p in frame_pts]
ys = [(p - C0).dot(up) for p in frame_pts]
CEN = C0 + rt * 0.5 * (min(xs) + max(xs)) + up * 0.5 * (min(ys) + max(ys))
tanH = cd.sensor_width / 2 / cd.lens
tanV = tanH * 9 / 16
dist = 0.0
for p in frame_pts:
    q = p - CEN
    dist = max(dist, abs(q.dot(rt)) / (tanH * FILL) - q.dot(fw), abs(q.dot(up)) / (tanV * FILL) - q.dot(fw))
cam.location = CEN + back * dist
cam.rotation_euler = fw.to_track_quat('-Z', 'Y').to_euler()
print('camera: distanza', round(dist, 1), 'centro', tuple(round(v, 2) for v in CEN))
cd.dof.use_dof = True
cd.dof.focus_distance = dist
cd.dof.aperture_fstop = 2.8
scene.collection.objects.link(cam)
scene.camera = cam



def area(name, loc, power, size, color):
    ld = bpy.data.lights.new(name, 'AREA')
    ld.energy, ld.size, ld.color = power, size, color
    ob = bpy.data.objects.new(name, ld)
    ob.location = CEN + Vector(loc)
    ob.rotation_euler = (-Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    scene.collection.objects.link(ob)
    return ob


area('luce_principale', (-18, -30, 42), 5000, 30, (1.0, 0.96, 0.9))
area('luce_controluce', (22, 34, 14), 4000, 22, (0.9, 0.94, 1.0))
area('luce_riempimento', (30, -26, 10), 1200, 30, (0.96, 0.97, 1.0))
# luce trasmessa da sotto (come allo stereomicroscopio), invisibile alla camera:
# attraversa il corpo e fa leggere gli organi in controluce
sotto = area('luce_trasmessa', (0, 0, -16), 9000, 34, (1.0, 0.97, 0.92))
sotto.visible_camera = False

# ------------------------------------------------------------------ render
r = scene.render
r.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 64
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.02
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 8
r.resolution_x, r.resolution_y, r.resolution_percentage = 1920, 1080, 100
r.use_motion_blur = True
r.motion_blur_shutter = 0.5
r.use_persistent_data = True
r.film_transparent = False
scene.view_settings.view_transform = 'AgX'
scene.view_settings.exposure = 0.8
scene.frame_set(1)

bpy.ops.wm.save_as_mainfile(filepath=OUT)
try:
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_mainfile()
except Exception as e:
    print('percorsi relativi non impostati:', e)
print('scena salvata in', OUT)
