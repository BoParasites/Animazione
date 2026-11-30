"""
Nurse cell di Trichinella spiralis - scena Blender (Cycles).

Ricostruisce in Blender la stessa scena dell'anteprima three.js (nurse_cell/index.html),
con le stesse dimensioni (1 unità = 10 µm) e la stessa animazione ciclica di 60 s:
  - capsula di collagene a limone (vetro/trasmissione + assorbimento)
  - citoplasma della nurse cell (volume con densità a rumore) e nuclei ipertrofici
  - larva L1 avvolta a spirale (curva con raggio variabile, punti animati con keyframe)
  - rete di capillari con globuli rossi che scorrono (vincolo Follow Path)
  - fibre muscolari striate, camera con lenta oscillazione e profondità di campo

Uso (Blender 4.2+):
  - Scripting > apri questo file > Run Script      (costruisce la scena nel file aperto)
  - oppure: blender -b -P nurse_cell_blender.py -- --render out/frame_   (render da terminale)
Opzioni dopo "--":  --frames N  --samples N  --save scena.blend  --render prefisso

Nota: lo script non è stato eseguito nell'ambiente in cui è stato scritto (Blender non era
disponibile): la logica è la stessa dell'anteprima, ma al primo avvio possono servire ritocchi.
"""
import math
import random
import sys

import bpy
from mathutils import Vector

FPS = 30
LOOP = 60                       # secondi
FRAMES = FPS * LOOP
KEY_STEP = 6                    # keyframe della larva ogni N frame

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
def opt(name, default):
    return type(default)(args[args.index(name) + 1]) if name in args else default
FRAMES = opt("--frames", FRAMES)
SAMPLES = opt("--samples", 128)

rng = random.Random(7)

# ------------------------------------------------------------------ scena pulita
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = FPS
scene.frame_start, scene.frame_end = 1, FRAMES
scene.render.engine = "CYCLES"
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = True
scene.cycles.volume_step_rate = 2.0
scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
scene.view_settings.look = "None"

# ------------------------------------------------------------------ utilità materiali
def principled_set(node, **kw):
    """Imposta input del Principled BSDF tollerando i nomi diversi tra versioni."""
    alias = {
        "transmission": ["Transmission Weight", "Transmission"],
        "subsurface": ["Subsurface Weight", "Subsurface"],
        "emission": ["Emission Color", "Emission"],
        "coat": ["Coat Weight", "Clearcoat"],
    }
    for k, v in kw.items():
        for name in alias.get(k, [k]):
            if name in node.inputs:
                node.inputs[name].default_value = v
                break

def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    return m, nt, out

def noise(nt, scale, detail=6.0, rough=0.55):
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = rough
    return n

def ramp(nt, stops):
    r = nt.nodes.new("ShaderNodeValToRGB")
    els = r.color_ramp.elements
    for i, (pos, col) in enumerate(stops):
        e = els[i] if i < len(els) else els.new(pos)
        e.position, e.color = pos, (*col, 1.0)
    return r

# collagene: vetroso, leggermente ambrato, fibrille lungo l'asse
def mat_wall():
    m, nt, out = new_mat("Capsula_collagene")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    principled_set(b, **{"Base Color": (1.0, 0.72, 0.45, 1), "Roughness": 0.35, "IOR": 1.42,
                         "transmission": 1.0})
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (0.15, 1.5, 1.5)
    nz = noise(nt, 3.0)
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.15
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    nt.links.new(nz.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
    vol.inputs["Color"].default_value = (1.0, 0.75, 0.55, 1); vol.inputs["Density"].default_value = 0.02
    nt.links.new(b.outputs[0], out.inputs["Surface"])
    nt.links.new(vol.outputs[0], out.inputs["Volume"])
    return m

# citoplasma: volume granulare (scattering + assorbimento), membrana quasi invisibile
def mat_cyto():
    m, nt, out = new_mat("Citoplasma_nurse_cell")
    glass = nt.nodes.new("ShaderNodeBsdfPrincipled")
    principled_set(glass, **{"Base Color": (1, 1, 1, 1), "Roughness": 0.2, "IOR": 1.04, "transmission": 1.0})
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = noise(nt, 0.9, 8.0, 0.6)
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    col = ramp(nt, [(0.35, (0.75, 0.40, 0.22)), (0.65, (0.40, 0.58, 0.45))])
    dens = ramp(nt, [(0.4, (0.05, 0.05, 0.05)), (0.75, (0.35, 0.35, 0.35))])
    nt.links.new(nz.outputs["Fac"], col.inputs["Fac"])
    nt.links.new(nz.outputs["Fac"], dens.inputs["Fac"])
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    nt.links.new(col.outputs["Color"], pv.inputs["Color"])
    nt.links.new(dens.outputs["Color"], pv.inputs["Density"])
    pv.inputs["Anisotropy"].default_value = 0.3
    pv.inputs["Absorption Color"].default_value = (0.6, 0.35, 0.25, 1)
    nt.links.new(glass.outputs[0], out.inputs["Surface"])
    nt.links.new(pv.outputs[0], out.inputs["Volume"])
    return m

def mat_nucleus():
    m, nt, out = new_mat("Nuclei")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    principled_set(b, **{"Base Color": (0.70, 0.45, 0.50, 1), "Roughness": 0.5, "subsurface": 0.6,
                         "transmission": 0.4, "Alpha": 0.8})
    nt.links.new(b.outputs[0], out.inputs["Surface"])
    return m

# larva: cuticola traslucida con annulazioni (wave texture lungo la curva)
def mat_larva():
    m, nt, out = new_mat("Larva_L1")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    principled_set(b, **{"Roughness": 0.3, "subsurface": 0.5, "IOR": 1.45, "coat": 0.4})
    if "Subsurface Radius" in b.inputs:
        b.inputs["Subsurface Radius"].default_value = (1.2, 0.6, 0.3)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["UV"], sep.inputs[0])            # U = lunghezza della curva (use_uv_as_generated)
    # annulazioni
    mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = 1400.0
    sn = nt.nodes.new("ShaderNodeMath"); sn.operation = "SINE"
    nt.links.new(sep.outputs["X"], mul.inputs[0]); nt.links.new(mul.outputs[0], sn.inputs[0])
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.08
    nt.links.new(sn.outputs[0], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    # colore: stichosoma più scuro nella metà anteriore, intestino più verdastro dietro
    col = ramp(nt, [(0.0, (0.80, 0.45, 0.25)), (0.45, (0.75, 0.42, 0.26)), (0.52, (0.85, 0.62, 0.35)), (1.0, (0.80, 0.58, 0.32))])
    nt.links.new(sep.outputs["X"], col.inputs["Fac"])
    nt.links.new(col.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(b.outputs[0], out.inputs["Surface"])
    return m

def mat_simple(name, color, rough=0.4, transmission=0.0, alpha=1.0, sss=0.0):
    m, nt, out = new_mat(name)
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    principled_set(b, **{"Base Color": (*color, 1), "Roughness": rough, "transmission": transmission,
                         "Alpha": alpha, "subsurface": sss})
    nt.links.new(b.outputs[0], out.inputs["Surface"])
    return m

def mat_fiber():
    m, nt, out = new_mat("Fibra_muscolare")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    principled_set(b, **{"Roughness": 0.6, "subsurface": 0.3, "transmission": 0.3})
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"; wave.bands_direction = "X"
    wave.inputs["Scale"].default_value = 0.9; wave.inputs["Distortion"].default_value = 1.5
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
    col = ramp(nt, [(0.3, (0.30, 0.20, 0.45)), (0.7, (0.55, 0.32, 0.42))])
    nt.links.new(wave.outputs["Fac"], col.inputs["Fac"])
    nt.links.new(col.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(b.outputs[0], out.inputs["Surface"])
    return m

# ------------------------------------------------------------------ geometrie
def link(obj):
    scene.collection.objects.link(obj)
    return obj

LEN, WID = 25.5, 14.0
def lemon(name, L, W, p, mat, n=160, seg=96):
    """Superficie di rivoluzione a limone lungo l'asse X (come LatheGeometry nell'anteprima)."""
    verts, faces = [], []
    for i in range(n + 1):
        t = -1 + 2 * i / n
        r = max(W * (1 - t * t) ** p * (1 - 0.06 * t), 1e-3)
        for j in range(seg):
            a = 2 * math.pi * j / seg
            verts.append((t * L, r * math.cos(a), r * math.sin(a)))
    for i in range(n):
        for j in range(seg):
            a, b = i * seg + j, i * seg + (j + 1) % seg
            faces.append((a, b, b + seg, a + seg))
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
    for poly in me.polygons:
        poly.use_smooth = True
    ob = link(bpy.data.objects.new(name, me)); ob.data.materials.append(mat)
    return ob

wall_m = mat_wall()
lemon("Capsula_esterna", LEN, WID, 0.72, wall_m)
inner = lemon("Capsula_interna", LEN - 2.2, WID - 1.8, 0.62, wall_m)
# normali verso l'interno: la parete diventa un guscio spesso tra le due superfici
bpy.context.view_layer.objects.active = inner
inner.select_set(True)
bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.flip_normals(); bpy.ops.object.mode_set(mode="OBJECT")
inner.select_set(False)

CX, CY, CZ = 17.0, 12.2, 11.5
bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=64, radius=1.0)
cyto = bpy.context.active_object; cyto.name = "Citoplasma"
cyto.scale = (CX, CY, CZ); bpy.ops.object.shade_smooth()
cyto.data.materials.append(mat_cyto())

nuc_m = mat_nucleus()
for i in range(46):
    u, ph, rr = rng.uniform(-1, 1), rng.uniform(0, 2 * math.pi), 0.78 + 0.17 * rng.random()
    s = math.sqrt(1 - u * u); k = 0.75 + 0.45 * rng.random()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=1.0,
        location=(CX * u * rr, CY * s * math.cos(ph) * rr, CZ * s * math.sin(ph) * rr),
        rotation=(rng.random() * 3, rng.random() * 3, rng.random() * 3))
    o = bpy.context.active_object; o.name = f"Nucleo_{i:02d}"
    o.scale = (1.1 * k, 0.8 * k, 0.65 * k); bpy.ops.object.shade_smooth()
    o.data.materials.append(nuc_m)

# ------------------------------------------------------------------ larva (curva animata)
NPTS, TURNS = 160, 2.45
def larva_radius(s):
    r = 1.25 + 0.45 * s
    head, tail = min(1, s / 0.025), min(1, (1 - s) / 0.04)
    return r * math.sqrt(head * (2 - head)) * (tail * (2 - tail)) ** 0.7

def larva_point(s, t):
    drift = 0.18 * math.sin(2 * math.pi * t / LOOP)
    th = 0.35 + drift + s * TURNS * 2 * math.pi
    wave = 0.32 * math.sin(34 * s - 2 * math.pi * 3 * t / LOOP)
    rad = 10.6 - 7.0 * s + wave
    z = 4.6 * (s - 0.5) + 0.35 * math.sin(21 * s + 2 * math.pi * 2 * t / LOOP)
    return Vector((1.27 * rad * math.cos(th), 0.98 * rad * math.sin(th), z))

cu = bpy.data.curves.new("Larva_curva", "CURVE")
cu.dimensions = "3D"; cu.bevel_depth = 1.0; cu.bevel_resolution = 6
cu.use_fill_caps = True; cu.resolution_u = 4
if hasattr(cu, "use_uv_as_generated"):
    cu.use_uv_as_generated = True
sp = cu.splines.new("POLY"); sp.points.add(NPTS - 1)
for i, p in enumerate(sp.points):
    s = i / (NPTS - 1)
    p.co = (*larva_point(s, 0), 1.0); p.radius = larva_radius(s)
larva = link(bpy.data.objects.new("Larva_L1", cu))
cu.materials.append(mat_larva())
for f in range(1, FRAMES + 2, KEY_STEP):
    t = (f - 1) / FPS
    for i, p in enumerate(sp.points):
        p.co = (*larva_point(i / (NPTS - 1), t), 1.0)
        p.keyframe_insert("co", frame=f)

# ------------------------------------------------------------------ capillari e globuli rossi
cap_m = mat_simple("Capillare", (0.95, 0.45, 0.50), rough=0.2, transmission=0.85)
rbc_m = mat_simple("Globulo_rosso", (0.75, 0.10, 0.12), rough=0.35, sss=0.3)
bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.38)
rbc_proto = bpy.context.active_object; rbc_proto.name = "GR_prototipo"
rbc_proto.scale = (1, 1, 0.42); bpy.ops.object.transform_apply(scale=True); bpy.ops.object.shade_smooth()
rbc_proto.data.materials.append(rbc_m); rbc_proto.hide_render = rbc_proto.hide_viewport = True

for k in range(7):
    phi0 = k / 7 * 2 * math.pi + rng.random() * 0.4
    pts = []
    for i in range(25):
        x = -42 + 84 * i / 24; t = x / (LEN + 3)
        shell = (WID + 1.6) * (1 - t * t) ** 0.6 if abs(t) < 1 else 0
        R = max(shell, 3.5 + 0.8 * math.sin(k + i)) + 0.6 * math.sin(i * 1.3 + k)
        phi = phi0 + 0.45 * math.sin(i * 0.5 + k * 1.7) + 0.02 * x
        pts.append((x, R * math.cos(phi), R * math.sin(phi)))
    c = bpy.data.curves.new(f"Capillare_{k}", "CURVE"); c.dimensions = "3D"
    c.bevel_depth = 0.42; c.bevel_resolution = 4; c.use_path = True; c.path_duration = FRAMES
    s = c.splines.new("NURBS"); s.points.add(len(pts) - 1); s.use_endpoint_u = True; s.order_u = 4
    for p, co in zip(s.points, pts):
        p.co = (*co, 1.0)
    cob = link(bpy.data.objects.new(f"Capillare_{k}", c)); c.materials.append(cap_m)
    direction = 1 if k % 2 else -1
    for i in range(14):
        o = link(bpy.data.objects.new(f"GR_{k}_{i:02d}", rbc_proto.data))
        o.rotation_euler = (rng.random() * 3, rng.random() * 3, rng.random() * 3)
        con = o.constraints.new("FOLLOW_PATH"); con.target = cob; con.use_fixed_location = True
        start = (rng.random() + i / 14) % 1
        # flusso lento e ciclico: due passaggi completi per loop
        d = con.driver_add("offset_factor").driver
        d.expression = f"(({start} + {2 * direction} * (frame - 1) / {FRAMES}) % 1)"

# ------------------------------------------------------------------ fibre muscolari
fib_m = mat_fiber()
def fiber(y, z, r, length=320, name="Fibra"):
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=r, depth=length, location=(0, y, z), rotation=(0, math.pi / 2, 0))
    o = bpy.context.active_object; o.name = name; bpy.ops.object.shade_smooth()
    o.data.materials.append(fib_m)
    return o
for y, z, r in [(-34, -30, 11), (-8, -42, 13), (24, -38, 12), (40, -12, 10), (-38, 4, 9), (6, -70, 14), (-30, -75, 13), (42, -60, 12)]:
    fiber(y, z, r)
# fibra ospite: guscio sottile e trasparente attorno alla capsula
host = fiber(0, 0, 16.5, name="Fibra_ospite")
host.data.materials[0] = mat_simple("Fibra_ospite", (0.55, 0.42, 0.70), rough=0.3, transmission=0.95)

# ------------------------------------------------------------------ orientamento
# la geometria è costruita come nell'anteprima three.js (Y in alto); la ruotiamo di +90° su X
# così in Blender Z è in alto e la spirale guarda verso -Y (vista frontale).
root = link(bpy.data.objects.new("Nurse_cell", None)); root.rotation_euler = (math.pi / 2, 0, 0)
for o in list(scene.collection.objects):
    if o is not root and o.parent is None:
        o.parent = root
bpy.context.view_layer.update()

# ------------------------------------------------------------------ mondo, luci, camera
world = bpy.data.worlds.new("Sfondo"); scene.world = world; world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.11, 0.10, 0.24, 1); bg.inputs["Strength"].default_value = 0.6

def light(name, kind, loc, energy, color, size=10):
    ld = bpy.data.lights.new(name, kind); ld.energy = energy; ld.color = color
    if kind == "AREA":
        ld.size = size
    o = link(bpy.data.objects.new(name, ld)); o.location = loc
    tc = o.constraints.new("TRACK_TO"); tc.target = cyto
    return o
# coordinate già in Blender (Z in alto, camera dal lato -Y)
light("Luce_chiave", "AREA", (-45, -55, 60), 60000, (1.0, 0.85, 0.7), 30)
light("Luce_fredda", "AREA", (55, -35, -30), 25000, (0.55, 0.65, 1.0), 30)
light("Controluce", "AREA", (0, 90, 0), 40000, (0.75, 0.55, 1.0), 80)   # controluce, come in microscopia

cam_d = bpy.data.cameras.new("Camera"); cam_d.lens_unit = "FOV"; cam_d.angle = math.radians(28 * 16 / 9 * 0.62)
cam_d.clip_start, cam_d.clip_end = 1, 600
cam_d.dof.use_dof = True; cam_d.dof.focus_object = cyto; cam_d.dof.aperture_fstop = 2.8
cam = link(bpy.data.objects.new("Camera", cam_d)); scene.camera = cam
tc = cam.constraints.new("TRACK_TO"); tc.target = cyto
for f in range(1, FRAMES + 2, 10):
    t = (f - 1) / FPS; w = 2 * math.pi * t / LOOP
    az = 0.55 * math.sin(w); el = 0.22 * math.sin(2 * w + 0.6) + 0.12
    d = 78 - 8 * (0.5 - 0.5 * math.cos(w))
    # three.js (x, y, z) -> Blender (x, -z, y), coerente con la rotazione della radice
    x, y3, z3 = d * math.sin(az) * math.cos(el), d * math.sin(el), d * math.cos(az) * math.cos(el)
    cam.location = (x, -z3, y3)
    cam.keyframe_insert("location", frame=f)

# ------------------------------------------------------------------ salvataggio / render
if "--save" in args:
    bpy.ops.wm.save_as_mainfile(filepath=opt("--save", "nurse_cell.blend"))
if "--render" in args:
    scene.render.filepath = opt("--render", "//render/frame_")
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(animation=True)
