"""Parti comuni delle scene Blender di Clonorchis (versione 3D e versione foto). Unità: 1 = 1 mm.

- corpo(): mesh ad anelli lungo il corpo, con profilo, linea mediana e UV forniti dal chiamante;
- scheletro_e_moto(): armatura di moto.NB ossa con un keyframe per fotogramma (moto.py) e
  shape key del margine: festoni fuori dal piano e ondulazioni del contorno indipendenti sui due lati;
- camera_prospettica() / camera_dall_alto(): inquadratura fissa che contiene il verme per tutta la clip.
"""
import bpy, math, os, sys
import bmesh
from mathutils import Matrix, Vector
from bpy_extras import anim_utils

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from forma import L0, smooth
import moto

FPS, DUR = 30, moto.DUR
NFR = int(round(FPS * DUR))


def argomenti():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    args = {}
    for i, a in enumerate(argv):
        if a.startswith('--'):
            args[a[2:]] = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith('--') else True
    return args


def nuova_scena():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = 'METRIC'
    sc.unit_settings.scale_length = 0.001
    sc.unit_settings.length_unit = 'MILLIMETERS'
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, NFR
    return sc


def corpo(sc, semilarg, semispess, mediana, uv, NU=230, NR=64, nome='Clonorchis'):
    """semilarg(u), semispess(u), mediana(u) in mm; uv(u, c) -> (U, V) con c = coseno dell'angolo
    attorno alla sezione (+1 = margine a +Y, -1 = margine a -Y)."""
    rings = [0.5 - 0.5 * math.cos(math.pi * k / (NU + 1)) for k in range(1, NU + 1)]
    verts, vu, vc = [], [], []
    for u in rings:
        hw, ht, yc = semilarg(u), semispess(u), mediana(u)
        x = (0.5 - u) * L0
        for j in range(NR):
            th = 2 * math.pi * j / NR
            c, s = math.cos(th), math.sin(th)
            verts.append((x, yc + hw * c, ht * s * (0.18 + 0.82 * abs(s))))   # sezione lenticolare
            vu.append(u)
            vc.append(c)
    hp = len(verts); verts.append((0.5 * L0, mediana(0.0), 0)); vu.append(0.0); vc.append(0.0)
    tp = len(verts); verts.append((-0.5 * L0, mediana(1.0), 0)); vu.append(1.0); vc.append(0.0)
    faces = []
    for k in range(NU - 1):
        a0, b0 = k * NR, (k + 1) * NR
        for j in range(NR):
            j1 = (j + 1) % NR
            faces.append((a0 + j, a0 + j1, b0 + j1, b0 + j))
    for j in range(NR):
        faces.append((hp, (j + 1) % NR, j))
        a = (NU - 1) * NR
        faces.append((tp, a + j, a + (j + 1) % NR))
    me = bpy.data.meshes.new('corpo')
    me.from_pydata(verts, [], faces)
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free()
    me.update()
    uvl = me.uv_layers.new(name='organi')
    for poly in me.polygons:
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index
            uvl.data[li].uv = uv(vu[vi], vc[vi])
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(nome, me)
    sc.collection.objects.link(ob)
    return ob, verts, vu, vc


# ondulazioni del contorno: per lato, lunghezze d'onda (mm) e ampiezza relativa alla semilarghezza
ONDE_LATO = [2.6, 4.1, 6.3]
AMP_LATO = 0.05


def _rumore(t, seme, periodi):
    """somma lenta di seni con fasi pseudo-casuali: valore circa in [-1, 1]"""
    v = 0.0
    for k, p in enumerate(periodi):
        v += math.sin(2 * math.pi * t / p + 1.7 * seme + 2.3 * k * (seme + 1))
    return v / len(periodi)


def scheletro_e_moto(sc, body, verts, vu, vc, semilarg):
    me = body.data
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

    # --- shape key
    body.shape_key_add(name='Base')
    keys = {}

    def nuova(nome):
        k = body.shape_key_add(name=nome, from_mix=False)
        k.slider_min, k.slider_max = -1.5, 1.5
        keys[nome] = k
        return k

    ka, kb = nuova('festoni_a'), nuova('festoni_b')
    KW = 2 * math.pi / 1.5
    for vi, (u, c) in enumerate(zip(vu, vc)):
        amp = abs(c) ** 4 * smooth(0.05, 0.2, u) * smooth(0.62, 0.38, u)
        if amp < 1e-5:
            continue
        x = verts[vi][0]
        ph = KW * x + 1.1 * math.sin(0.7 * x + (0.0 if c > 0 else 2.0)) + (0.0 if c > 0 else 1.9)
        base = Vector(verts[vi])
        ka.data[vi].co = base + Vector((0, 0, amp * math.sin(ph)))
        kb.data[vi].co = base + Vector((0, 0, amp * math.cos(ph)))
    # contorno che si gonfia e si ritira, indipendente sui due lati
    lato = []
    for side in (1, -1):
        for lam in ONDE_LATO:
            pair = []
            for q in ('s', 'c'):
                k = nuova(f'contorno_{"sx" if side > 0 else "dx"}_{lam:.1f}_{q}')
                for vi, (u, c) in enumerate(zip(vu, vc)):
                    if c * side <= 0:
                        continue
                    w = abs(c) ** 1.5 * smooth(0.0, 0.06, u) * smooth(1.0, 0.94, u)
                    x = verts[vi][0]
                    ph = 2 * math.pi * x / lam
                    d = AMP_LATO * semilarg(u) * w * (math.sin(ph) if q == 's' else math.cos(ph))
                    k.data[vi].co = Vector(verts[vi]) + Vector((0, side * d, 0))
                pair.append(k.name)
            lato.append((side, lam, pair))

    # --- armatura
    ad = bpy.data.armatures.new('scheletro')
    arm = bpy.data.objects.new('scheletro', ad)
    sc.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    for i in range(NB):
        b = ad.edit_bones.new(f'osso_{i:02d}')
        b.head = ((0.5 - (i + 1) / NB) * L0, 0, 0)
        b.tail = ((0.5 - i / NB) * L0, 0, 0)
        b.roll = 0.0
    bpy.ops.object.mode_set(mode='OBJECT')
    ad.display_type = 'BBONE'
    arm.show_in_front = True
    body.parent = arm
    mod = body.modifiers.new('Armatura', 'ARMATURE')
    mod.object = arm
    sub = body.modifiers.new('Suddivisione', 'SUBSURF')
    sub.levels, sub.render_levels = 1, 2
    rest_inv = {b.name: b.matrix_local.inverted() for b in ad.bones}
    for pb in arm.pose.bones:
        pb.rotation_mode = 'QUATERNION'

    # --- keyframe
    chan, kv, frame_pts, times = {}, {n: [] for n in keys}, [], []
    for f in range(1, NFR + 1):
        t = (f - 1) / FPS
        times.append(f)
        bones, s = moto.body(t)
        for i, bd in enumerate(bones):
            name = f'osso_{i:02d}'
            R = Matrix((bd['X'], bd['Y'], bd['Z'])).transposed()
            M = Matrix.Translation(bd['head']) @ R.to_4x4() @ Matrix.Diagonal((bd['sx'], bd['sy'], bd['sz'], 1.0))
            loc, rot, sca = (rest_inv[name] @ M).decompose()
            for k in range(3):
                chan.setdefault((name, 'location', k), []).append(loc[k])
                chan.setdefault((name, 'scale', k), []).append(sca[k])
            for k in range(4):
                chan.setdefault((name, 'rotation_quaternion', k), []).append(rot[k])
        if f % 3 == 1:
            for i, bd in enumerate(bones):
                hw = semilarg((i + 0.5) / NB) * bd['sx'] * (1 + AMP_LATO * 2)
                hd = Vector(bd['head'])
                for sgn in (-1, 1):
                    frame_pts.append(hd + Vector(bd['X']) * hw * sgn)
            b0 = bones[0]
            frame_pts.append(Vector(b0['head']) + Vector(b0['Y']) * (L0 / NB) * b0['sy'])
        kv['festoni_a'].append(s['ruf'] * math.cos(s['rufph']))
        kv['festoni_b'].append(s['ruf'] * math.sin(s['rufph']))
        # ondulazioni del contorno: onde che scorrono con velocità e ampiezza irregolari, più vive
        # quando il corpo si contrae o si allunga
        att = 0.45 + 0.55 * s.get('attivita', 0.5)
        tp = t * moto.VEL                              # stesso tempo del programma del movimento
        for n, (side, lam, pair) in enumerate(lato):
            A = att * (0.55 + 0.45 * _rumore(tp, n, (5.3, 8.9, 13.7)))
            ph = 2 * math.pi * tp / (6.0 + 1.3 * n) * (1 if n % 2 else -1) + 1.4 * _rumore(tp, n + 7, (7.1, 11.3))
            kv[pair[0]].append(A * math.cos(ph))
            kv[pair[1]].append(A * math.sin(ph))
        if f % 100 == 0:
            print('pose', f, '/', NFR, flush=True)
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

    put_fcurves(arm, 'movimento', 'OBJECT',
                [(f'pose.bones["{n}"].{p}', k, n, v) for (n, p, k), v in chan.items()])
    put_fcurves(me.shape_keys, 'margini', 'KEY',
                [(f'key_blocks["{n}"].value', 0, 'margini', v) for n, v in kv.items()])
    return arm, frame_pts


def mondo_nero(sc):
    world = bpy.data.worlds.new('nero')
    world.color = (0, 0, 0)
    wn = world.node_tree.nodes.get('Background')
    if wn:
        wn.inputs['Color'].default_value = (0, 0, 0, 1)
        wn.inputs['Strength'].default_value = 0.0
    sc.world = world


def camera_prospettica(sc, frame_pts, el_deg=70, az_deg=12, fill=0.86, aspect=16 / 9):
    cd = bpy.data.cameras.new('camera')
    cd.lens, cd.sensor_width = 50, 36
    cd.clip_start, cd.clip_end = 1.0, 2000.0
    cam = bpy.data.objects.new('camera', cd)
    el, az = math.radians(el_deg), math.radians(az_deg)
    back = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    fw = -back
    rt = fw.cross(Vector((0, 0, 1))).normalized()
    up = rt.cross(fw)
    C0 = sum(frame_pts, Vector()) / len(frame_pts)
    xs = [(p - C0).dot(rt) for p in frame_pts]
    ys = [(p - C0).dot(up) for p in frame_pts]
    CEN = C0 + rt * 0.5 * (min(xs) + max(xs)) + up * 0.5 * (min(ys) + max(ys))
    tanH = cd.sensor_width / 2 / cd.lens
    tanV = tanH / aspect
    dist = 0.0
    for p in frame_pts:
        q = p - CEN
        dist = max(dist, abs(q.dot(rt)) / (tanH * fill) - q.dot(fw), abs(q.dot(up)) / (tanV * fill) - q.dot(fw))
    cam.location = CEN + back * dist
    cam.rotation_euler = fw.to_track_quat('-Z', 'Y').to_euler()
    cd.dof.use_dof = True
    cd.dof.focus_distance = dist
    cd.dof.aperture_fstop = 2.8
    sc.collection.objects.link(cam)
    sc.camera = cam
    print('camera: distanza', round(dist, 1), 'centro', tuple(round(v, 2) for v in CEN))
    return cam, CEN


def camera_dall_alto(sc, frame_pts, fill=0.88, aspect=16 / 9):
    """camera ortografica esattamente dall'alto (come una ripresa allo stereomicroscopio)"""
    cd = bpy.data.cameras.new('camera')
    cd.type = 'ORTHO'
    cd.clip_start, cd.clip_end = 1.0, 500.0
    xs = [p.x for p in frame_pts]; ys = [p.y for p in frame_pts]
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    wx, wy = (max(xs) - min(xs)) / fill, (max(ys) - min(ys)) / fill
    cd.ortho_scale = max(wx, wy * aspect)
    cam = bpy.data.objects.new('camera', cd)
    cam.location = (cx, cy, 100.0)
    cam.rotation_euler = (0, 0, 0)
    sc.collection.objects.link(cam)
    sc.camera = cam
    CEN = Vector((cx, cy, 0))
    print('camera dall\'alto: larghezza inquadrata %.1f mm, centro (%.2f, %.2f)' % (cd.ortho_scale, cx, cy))
    return cam, CEN


def area(sc, CEN, name, loc, power, size, color):
    ld = bpy.data.lights.new(name, 'AREA')
    ld.energy, ld.size, ld.color = power, size, color
    ob = bpy.data.objects.new(name, ld)
    ob.location = CEN + Vector(loc)
    ob.rotation_euler = (-Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    sc.collection.objects.link(ob)
    return ob


def impostazioni_render(sc, samples=64, res=(1920, 1080), view='AgX', exposure=0.8):
    r = sc.render
    r.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.02
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 8
    r.resolution_x, r.resolution_y, r.resolution_percentage = res[0], res[1], 100
    r.use_motion_blur = True
    r.motion_blur_shutter = 0.5
    r.use_persistent_data = True
    r.film_transparent = False
    sc.view_settings.view_transform = view
    sc.view_settings.exposure = exposure
    sc.frame_set(1)


def salva(out):
    bpy.ops.wm.save_as_mainfile(filepath=out)
    try:
        bpy.ops.file.make_paths_relative()
        bpy.ops.wm.save_mainfile()
    except Exception as e:
        print('percorsi relativi non impostati:', e)
    print('scena salvata in', out)
