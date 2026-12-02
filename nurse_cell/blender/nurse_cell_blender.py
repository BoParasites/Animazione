"""
Nurse cell di Trichinella spiralis - scena Blender (Cycles).

Stessa scena dell'anteprima three.js (nurse_cell/realistic.html), unità 1 = 10 µm:
  - fascio compatto di fibre muscolari striate; la fibra ospite si assottiglia fino ai poli della capsula
  - capsula di collagene a limone, irregolare (vetro leggermente smerigliato)
  - citoplasma della nurse cell: involucro a trasmissione + volume torbido a rumore (la "velatura")
  - nuclei ipertrofici con nucleolo
  - larva L1 avvolta a spirale (curva con raggio variabile, punti animati con keyframe)
  - capillari aderenti alla capsula con globuli rossi biconcavi che scorrono
  - camera che si avvicina alla testa della larva, profondità di campo
Sequenza di 20 s: la larva a riposo si risveglia (onde di contrazione dalla testa alla coda), scivola
lungo la propria spirale con la testa in avanti, solleva la testa e la fa ondeggiare, poi torna a riposo.

Uso (testato con Blender 5.3 / modulo bpy 5.3):
  - in Blender: Scripting > apri questo file > Run Script (costruisce la scena da zero)
  - da terminale:  blender -b -P nurse_cell_blender.py -- [opzioni]
                   oppure  python3 nurse_cell_blender.py -- [opzioni]   (con il modulo bpy)
Opzioni dopo "--":
  --frames N        durata in frame (default 600 = 20 s a 30 fps)
  --samples N       campioni Cycles (default 64)
  --res P           percentuale della risoluzione 1920x1080
  --save file.blend salva la scena
  --still F --out file.png        renderizza un solo fotogramma
  --render prefisso [--fstart A --fend B]   renderizza l'animazione (o un intervallo) in PNG
  --gpu             renderizza sulla GPU (Metal su Mac, OptiX/CUDA su NVIDIA, HIP su AMD), se c'è
"""
import math
import random
import sys

import bpy
from mathutils import Vector, noise

FPS = 30
DUR = 20      # durata della sequenza (s)
LOOP = 60     # periodo dei moti di fondo: deriva lenta della larva, flusso nei capillari
KEY_STEP = 3  # passo delle chiavi della larva (fotogrammi)
KEY_PAD = 3   # chiavi in più prima del fotogramma 1 e dopo FRAMES+1: Blender appiattisce le maniglie della prima e
              # dell'ultima chiave e il lisciamento delle maniglie propaga l'effetto ai segmenti vicini; senza
              # imbottitura il moto partirebbe da fermo (e poi accelererebbe) nei primi fotogrammi

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
def opt(name, default):
    return type(default)(args[args.index(name) + 1]) if name in args else default
FRAMES = opt("--frames", FPS * DUR)
SAMPLES = opt("--samples", 64)

rng = random.Random(7)

# ------------------------------------------------------------------ scena
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = FPS
scene.frame_start, scene.frame_end = 1, FRAMES
scene.render.engine = "CYCLES"
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 10
scene.cycles.transmission_bounces = 12
scene.cycles.transparent_max_bounces = 12
scene.cycles.volume_bounces = 1
scene.cycles.volume_step_rate = 4.0
scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
vt = [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items]
scene.view_settings.view_transform = "AgX" if "AgX" in vt else "Filmic"
scene.view_settings.exposure = -0.2

def link(obj):
    scene.collection.objects.link(obj)
    return obj

def n3(x, y, z):
    return noise.noise(Vector((x, y, z)))

# ------------------------------------------------------------------ utilità materiali
def pset(node, **kw):
    """Imposta input del Principled BSDF tollerando i nomi diversi tra versioni."""
    alias = {"transmission": ["Transmission Weight", "Transmission"],
             "subsurface": ["Subsurface Weight", "Subsurface"],
             "coat": ["Coat Weight", "Clearcoat"],
             "sheen": ["Sheen Weight", "Sheen"],
             "sheen_tint": ["Sheen Tint"],
             "specular": ["Specular IOR Level", "Specular"]}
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
    return m, nt, nt.nodes.new("ShaderNodeOutputMaterial")

def node(nt, kind, **inputs):
    n = nt.nodes.new(kind)
    for k, v in inputs.items():
        n.inputs[k].default_value = v
    return n

def ramp(nt, stops):
    r = nt.nodes.new("ShaderNodeValToRGB")
    els = r.color_ramp.elements
    for i, (pos, col) in enumerate(stops):
        e = els[i] if i < len(els) else els.new(pos)
        e.position, e.color = pos, (*col, 1.0)
    return r

def hexc(h):
    h = h.lstrip("#")
    srgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb)

# fibra muscolare: rosa-salmone, bande A/I trasversali (asse x), miofibrille longitudinali, subsurface
def mat_fiber():
    m, nt, out = new_mat("Fibra_muscolare")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    pset(b, Roughness=0.5, subsurface=0.35, sheen=0.3, **{"Subsurface Scale": 0.8})
    if "Subsurface Radius" in b.inputs:
        b.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.25)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(tc.outputs["Object"], sep.inputs[0])
    # fase delle bande disturbata dal rumore: linee Z ondulate e sfalsate tra miofibrille vicine
    mpj = nt.nodes.new("ShaderNodeMapping"); mpj.inputs["Scale"].default_value = (0.25, 2.5, 2.5)
    nt.links.new(tc.outputs["Object"], mpj.inputs["Vector"])
    jit = node(nt, "ShaderNodeTexNoise", Scale=1.5, Detail=4.0); nt.links.new(mpj.outputs["Vector"], jit.inputs["Vector"])
    jk = node(nt, "ShaderNodeMath"); jk.operation = "MULTIPLY_ADD"; jk.inputs[1].default_value = 0.9; jk.inputs[2].default_value = -0.45
    nt.links.new(jit.outputs["Fac"], jk.inputs[0])
    xj = node(nt, "ShaderNodeMath"); xj.operation = "ADD"
    nt.links.new(sep.outputs["X"], xj.inputs[0]); nt.links.new(jk.outputs[0], xj.inputs[1])
    mul = node(nt, "ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = 2 * math.pi / 0.55
    sn = node(nt, "ShaderNodeMath"); sn.operation = "SINE"
    nt.links.new(xj.outputs[0], mul.inputs[0]); nt.links.new(mul.outputs[0], sn.inputs[0])
    mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (0.04, 1.6, 1.6)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nz = node(nt, "ShaderNodeTexNoise", Scale=4.0, Detail=6.0)
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    band = ramp(nt, [(0.0, hexc("#c07a6d")), (1.0, hexc("#c98a7c"))])
    mr = node(nt, "ShaderNodeMapRange"); mr.inputs["From Min"].default_value = -1
    # contrasto delle bande variabile lungo la fibra (in alcuni tratti quasi invisibili)
    mpc = nt.nodes.new("ShaderNodeMapping"); mpc.inputs["Scale"].default_value = (0.06, 0.8, 0.8)
    nt.links.new(tc.outputs["Object"], mpc.inputs["Vector"])
    cn = node(nt, "ShaderNodeTexNoise", Scale=2.0, Detail=2.0); nt.links.new(mpc.outputs["Vector"], cn.inputs["Vector"])
    cmix = nt.nodes.new("ShaderNodeMix"); cmix.data_type = "FLOAT"
    nt.links.new(cn.outputs["Fac"], cmix.inputs["Factor"]); cmix.inputs[2].default_value = 0.5
    nt.links.new(sn.outputs[0], mr.inputs["Value"]); nt.links.new(mr.outputs[0], cmix.inputs[3])
    nt.links.new(cmix.outputs[0], band.inputs["Fac"])
    streak = ramp(nt, [(0.3, (0.8, 0.8, 0.8)), (0.7, (1, 1, 1))])
    nt.links.new(nz.outputs["Fac"], streak.inputs["Fac"])
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.6
    nt.links.new(band.outputs["Color"], mix.inputs[6]); nt.links.new(streak.outputs["Color"], mix.inputs[7])
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    bump = node(nt, "ShaderNodeBump", Strength=0.04)
    nt.links.new(cmix.outputs[0], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    nt.links.new(b.outputs[0], out.inputs["Surface"])
    return m

# collagene: vetro appena smerigliato, leggero assorbimento caldo
def mat_wall():
    m, nt, out = new_mat("Capsula_collagene")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    pset(b, **{"Base Color": (*hexc("#f8eadf"), 1), "Roughness": 0.14, "IOR": 1.05, "transmission": 1.0})
    # IOR 1.05: è relativo al tessuto intorno (indici ~1.36-1.42), non all'aria
    # Roughness 0.14 (era 0.1): con 0.1 la luce chiave, rifratta dalla capsula, faceva una striscia bianca
    # sulla larva tra 9,5 e 12 s; più ruvido la allarga e la attenua, a costo di un interno un po' più velato
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (0.15, 1.5, 1.5)
    nz = node(nt, "ShaderNodeTexNoise", Scale=3.0, Detail=6.0)
    bump = node(nt, "ShaderNodeBump", Strength=0.08)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    nt.links.new(nz.outputs["Fac"], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")          # collagene leggermente torbido
    vol.inputs["Color"].default_value = (*hexc("#f0d8c4"), 1); vol.inputs["Density"].default_value = 0.015
    vol.inputs["Absorption Color"].default_value = (*hexc("#e8b898"), 1)
    nt.links.new(b.outputs[0], out.inputs["Surface"]); nt.links.new(vol.outputs[0], out.inputs["Volume"])
    return m

# citoplasma: superficie a trasmissione quasi senza rifrazione + volume torbido e granulare (velatura)
def mat_cyto():
    m, nt, out = new_mat("Citoplasma_nurse_cell")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    pset(b, **{"Base Color": (1, 1, 1, 1), "Roughness": 0.04, "IOR": 1.02, "transmission": 1.0, "specular": 0.3})
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = node(nt, "ShaderNodeTexNoise", Scale=1.2, Detail=8.0, Roughness=0.6)
    gr = node(nt, "ShaderNodeTexNoise", Scale=6.0, Detail=3.0)
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"]); nt.links.new(tc.outputs["Object"], gr.inputs["Vector"])
    col = ramp(nt, [(0.35, hexc("#d09a84")), (0.65, hexc("#b8a088"))])
    dens = ramp(nt, [(0.45, (0.25, 0.25, 0.25)), (0.75, (0.6, 0.6, 0.6))])
    grains = ramp(nt, [(0.64, (0, 0, 0)), (0.78, (0.6, 0.6, 0.6))])
    nt.links.new(nz.outputs["Fac"], col.inputs["Fac"]); nt.links.new(nz.outputs["Fac"], dens.inputs["Fac"])
    nt.links.new(gr.outputs["Fac"], grains.inputs["Fac"])
    add = node(nt, "ShaderNodeMath"); add.operation = "ADD"
    nt.links.new(dens.outputs["Color"], add.inputs[0]); nt.links.new(grains.outputs["Color"], add.inputs[1])
    scl = node(nt, "ShaderNodeMath"); scl.operation = "MULTIPLY"; scl.inputs[1].default_value = 0.025   # densità: velatura leggera
    nt.links.new(add.outputs[0], scl.inputs[0])
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    nt.links.new(col.outputs["Color"], pv.inputs["Color"]); nt.links.new(scl.outputs[0], pv.inputs["Density"])
    pv.inputs["Anisotropy"].default_value = 0.4
    pv.inputs["Absorption Color"].default_value = (*hexc("#dca888"), 1)
    nt.links.new(b.outputs[0], out.inputs["Surface"]); nt.links.new(pv.outputs[0], out.inputs["Volume"])
    return m

def mat_simple(name, color, rough=0.5, transmission=0.0, sss=0.0, sheen=0.0, coat=0.0):
    m, nt, out = new_mat(name)
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    pset(b, **{"Base Color": (*hexc(color), 1), "Roughness": rough, "transmission": transmission,
               "subsurface": sss, "sheen": sheen, "coat": coat})
    nt.links.new(b.outputs[0], out.inputs["Surface"])
    return m

# larva: ambra traslucida, superficie liscia con le sole annulazioni finissime della cuticola.
# Lungo la curva (UV: U = lunghezza) il tono passa gradualmente dalla metà anteriore, un po' più scura
# (dove sta lo stichosoma), a quella posteriore. Lo stichosoma non è disegnato come bande: nella larva
# vera è una fila di cellule interne lungo l'esofago, non anelli sulla superficie.
def mat_larva():
    m, nt, out = new_mat("Larva_L1")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    pset(b, Roughness=0.42, subsurface=0.45, coat=0.35, IOR=1.45, sheen=0.2, **{"Subsurface Scale": 1.0})
    if "Subsurface Radius" in b.inputs:
        b.inputs["Subsurface Radius"].default_value = (1.0, 0.6, 0.35)
    if "Coat Roughness" in b.inputs:
        b.inputs["Coat Roughness"].default_value = 0.3
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(tc.outputs["UV"], sep.inputs[0])
    s = sep.outputs["X"]
    # annulazioni della cuticola (~500, appena percettibili)
    mul = node(nt, "ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = 3200.0
    sn = node(nt, "ShaderNodeMath"); sn.operation = "SINE"
    nt.links.new(s, mul.inputs[0]); nt.links.new(mul.outputs[0], sn.inputs[0])
    bump = node(nt, "ShaderNodeBump", Strength=0.12)
    nt.links.new(sn.outputs[0], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    body = ramp(nt, [(0.0, hexc("#a37552")), (0.3, hexc("#9e7150")), (0.6, hexc("#b08960")), (1.0, hexc("#ad8660"))])
    nt.links.new(s, body.inputs["Fac"])
    nt.links.new(body.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(b.outputs[0], out.inputs["Surface"])
    return m

# ------------------------------------------------------------------ fibre muscolari (fascio compatto)
LEN, WID = 25.5, 14.0
fib_m = mat_fiber()

def fiber_mesh(name, r, x0, x1, seed, taper=None, seg=40, rings=90):
    verts, faces = [], []
    for i in range(rings + 1):
        x = x0 + (x1 - x0) * i / rings
        tk = taper(x) if taper else 1.0
        for j in range(seg):
            a = 2 * math.pi * j / seg
            k = 1 + 0.07 * n3(x * 0.04, math.cos(a) * 1.2 + seed, math.sin(a) * 1.2) + 0.03 * n3(x * 0.2, a, seed)
            rr = r * k * tk
            verts.append((x, rr * math.cos(a) + 0.9 * math.sin(x * 0.021 + seed),
                             rr * math.sin(a) + 0.7 * math.sin(x * 0.017 + seed * 2)))
    for i in range(rings):
        for j in range(seg):
            a, b = i * seg + j, i * seg + (j + 1) % seg
            faces.append((a, b, b + seg, a + seg))
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
    for p in me.polygons:
        p.use_smooth = True
    o = link(bpy.data.objects.new(name, me)); o.data.materials.append(fib_m)
    return o

n = 0
for row in range(-8, 5):
    for col in range(-8, 9):
        r = 4.3 + 1.6 * rng.random()
        y = col * 10.6 + (row & 1) * 5.3 + (rng.random() - 0.5) * 2.2
        z = row * 9.2 + (rng.random() - 0.5) * 2.2
        if math.hypot(y, z) < WID + 4.5 + r:      # spazio della nurse cell e della sua rete capillare
            continue
        if z > -3 and abs(y) < 17:                # davanti alla capsula: vista libera
            continue
        if z > 32:
            continue
        o = fiber_mesh(f"Fibra_{n:03d}", r, -170, 170, rng.random() * 10, seg=28, rings=60)
        o.location = (0, y, z); n += 1

def host_taper(x):
    u = min(1.0, max(0.0, (abs(x) - (LEN - 1)) / 14))
    return 0.02 + 0.98 * u * u * (3 - 2 * u)
fiber_mesh("Fibra_ospite_sx", 6.2, -170, -(LEN - 1), -3, host_taper, rings=120)
fiber_mesh("Fibra_ospite_dx", 6.2, LEN - 1, 170, 3, host_taper, rings=120)

# ------------------------------------------------------------------ capsula di collagene (limone irregolare)
def lemon(name, L, W, p, mat, n=160, seg=96, flip=False):
    verts, faces = [], []
    for i in range(n + 1):
        t = -1 + 2 * i / n
        r = max(W * (1 - t * t) ** p * (1 - 0.06 * t), 1e-3)
        for j in range(seg):
            a = 2 * math.pi * j / seg
            x, y, z = t * L, r * math.cos(a), r * math.sin(a)
            k = 1 + 0.05 * n3(x * 0.09, y * 0.12, z * 0.12) + 0.02 * n3(x * 0.3, y * 0.3, z * 0.3 + 5)
            verts.append((x + 0.6 * n3(y * 0.1, z * 0.1, 3), y * k, z * k))
    for i in range(n):
        for j in range(seg):
            a, b = i * seg + j, i * seg + (j + 1) % seg
            faces.append((a, a + seg, b + seg, b) if flip else (a, b, b + seg, a + seg))
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
    for poly in me.polygons:
        poly.use_smooth = True
    ob = link(bpy.data.objects.new(name, me)); ob.data.materials.append(mat)
    return ob

wall_m = mat_wall()
# i gusci trasparenti non proiettano ombre: in path tracing la luce diretta non passerebbe
# attraverso il vetro rifrangente (servirebbero le caustiche) e l'interno resterebbe buio
for ob in (lemon("Capsula_esterna", LEN, WID, 0.72, wall_m),
           lemon("Capsula_interna", LEN - 1.6, WID - 1.4, 0.66, wall_m, flip=True)):   # interna: normali verso l'interno
    ob.visible_shadow = False

# ------------------------------------------------------------------ larva: forma e azione
# Testa = estremo esterno della spirale (s = 0, più sottile), coda al centro (s = 1).
# Azione (t in secondi): 3-6 s si risveglia (onde di contrazione dalla testa alla coda); 5-15 s scivola lungo
# la propria spirale con la testa in avanti; 6.5-9 s solleva la testa dalla spirale (scostandosi un poco
# verso l'esterno per non toccare il giro vicino); 8.5-14.5 s la piega sopra la spirale verso il centro e la
# fa ondeggiare (esplora il citoplasma); 13.5-16 s la riabbassa; 14-17.5 s torna a riposo.
# L'ampiezza dei movimenti è una scelta di regia: non ci sono misure di quanto si muova la larva nella capsula.
NPTS, TURNS = 200, 2.45
SLIDE = 1.15   # avanzamento lungo la spirale (rad, ~65°)
WAVE = 0.9     # ampiezza delle onde di contrazione (unità = 10 µm)
HEAD = 0.13    # tratto anteriore che si stacca dalla spirale (frazione della lunghezza)
LIFT = 5.0     # sollevamento della testa sopra la spirale
CURL = 2.6     # quanto la testa si piega verso il centro, sopra il giro vicino

def larva_radius(s):
    r = 1.25 + 0.45 * s
    head, tail = min(1, s / 0.025), min(1, (1 - s) / 0.04)
    return r * math.sqrt(head * (2 - head)) * (tail * (2 - tail)) ** 0.7

def ease(a, b, x):
    """0 prima di a, 1 dopo b, raccordo morbido."""
    u = min(1.0, max(0.0, (x - a) / (b - a)))
    return u * u * u * (u * (6 * u - 15) + 10)

def activity(t):
    return ease(3.0, 6.0, t) * (1 - ease(14.0, 17.5, t))

def head_lift(t):
    return ease(6.5, 9.0, t) * (1 - ease(13.5, 16.0, t))

def head_curl(t):
    return ease(8.5, 10.5, t) * (1 - ease(12.5, 14.5, t))

def coil_point(s, t):
    """Spirale di base (senza onde), con lo scivolamento lungo la spirale: testa in avanti."""
    drift = 0.18 * math.sin(2 * math.pi * t / LOOP) - SLIDE * ease(5.0, 15.0, t)
    th = 0.35 + drift + s * TURNS * 2 * math.pi
    irr = 1 + 0.07 * math.sin(th + 0.8) + 0.04 * math.sin(2 * th + 2.1)    # spirale irregolare
    rad = (10.6 - 7.0 * s) * irr
    z = 5.2 * (s - 0.5) + 0.9 * math.sin(th + 0.3)
    return Vector((1.27 * rad * math.cos(th), 0.98 * rad * math.sin(th), z))

def larva_points(t):
    """Asse della larva al tempo t: spirale di base + onde + testa che esplora.
    Le onde spostano ogni punto perpendicolarmente alla direzione del giro adiacente: i giri non si toccano."""
    P = [coil_point(i / (NPTS - 1), t) for i in range(NPTS)]
    a, h, hc = activity(t), head_lift(t), head_curl(t)
    step = round((NPTS - 1) / TURNS)                   # un giro: stesso angolo sul giro vicino
    # sollevamento della testa: il tratto anteriore si alza per intero, poi si raccorda alla spirale
    UP = [h * (1 - ease(0.4, 1.0, i / (NPTS - 1) / HEAD)) if i / (NPTS - 1) < HEAD else 0.0 for i in range(NPTS)]
    out = []
    for i, p in enumerate(P):
        s = i / (NPTS - 1)
        T = (P[min(i + 1, NPTS - 1)] - P[max(i - 1, 0)]).normalized()
        D = (P[i + step] if i + step < NPTS else P[i - step]) - p
        n = T.cross(D).normalized()
        if n.z < 0:
            n = -n                                     # fuori dal piano della spirale, verso l'osservatore
        w = 0.3 * math.sin(34 * s - 2 * math.pi * 3 * t / LOOP) + 0.25 * math.sin(21 * s + 2 * math.pi * 2 * t / LOOP)
        sn, up = s / HEAD, UP[i]                       # sn: 0 = punta, 1 = raccordo con la spirale
        calm = 1 - max(up, UP[i - step] if i >= step else 0.0)   # niente onde sotto e dentro la testa sollevata
        w += WAVE * a * (1 - 0.5 * s) * math.sin(2 * math.pi * (3.0 * s - 0.7 * t)) * calm   # contrazioni
        d = n * w
        if up > 0:
            out_r = Vector((p.x, p.y, 0)).normalized()
            d += Vector((0, 0, LIFT * up)) + out_r * (0.55 * math.sin(math.pi * up))
            if sn < 0.4 and hc > 0:                    # sopra la spirale: si piega verso il centro e ondeggia
                ph = 2 * math.pi * 0.35 * (t - 10.5)
                d += (-out_r * (CURL * (0.65 + 0.35 * math.sin(ph))) + T * (0.8 * math.sin(ph + 1.3))) * ((1 - sn / 0.4) ** 2 * hc)
        out.append(p + d)
    return out

# ------------------------------------------------------------------ citoplasma e nuclei
CX, CY, CZ = 17.0, 12.2, 11.5
bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=64, radius=1.0)
cyto = bpy.context.active_object; cyto.name = "Citoplasma"
for v in cyto.data.vertices:
    k = 1 + 0.04 * n3(v.co.x * 2, v.co.y * 2, v.co.z * 2 + 9)
    v.co *= k
cyto.scale = (CX, CY, CZ); bpy.ops.object.shade_smooth()
cyto.data.materials.append(mat_cyto()); cyto.visible_shadow = False

def mat_volume(name, color, absorb, density, noise_scale=None):
    """Solo volume, nessuna superficie: bordi morbidi che si fondono col citoplasma."""
    m, nt, out = new_mat(name)
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (*hexc(color), 1)
    pv.inputs["Absorption Color"].default_value = (*hexc(absorb), 1)
    if noise_scale:                                    # cromatina granulare
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nz = node(nt, "ShaderNodeTexNoise", Scale=noise_scale, Detail=5.0)
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        d = ramp(nt, [(0.3, (density * 0.3,) * 3), (0.7, (density,) * 3)])
        nt.links.new(nz.outputs["Fac"], d.inputs["Fac"]); nt.links.new(d.outputs["Color"], pv.inputs["Density"])
    else:
        pv.inputs["Density"].default_value = density
    nt.links.new(pv.outputs[0], out.inputs["Volume"])
    return m
nuc_m = mat_volume("Nucleo", "#a88290", "#6a4858", 6.5, noise_scale=2.5)
nl_m = mat_volume("Nucleolo", "#7a3a4c", "#5a2438", 12.0)
SWEEP = [larva_points(j / 4) for j in range(DUR * 4 + 1)]   # posizioni della larva ogni 0.25 s
def larva_gap(p, ext):
    """Distanza minima tra un oggetto di ingombro ext e la superficie della larva in tutta la sequenza."""
    return min((p - P[i]).length - larva_radius(i / (NPTS - 1)) - ext for P in SWEEP for i in range(0, NPTS, 2))
n_moved = n_stuck = 0
for i in range(46):
    u, ph, rr = rng.uniform(-1, 1), rng.uniform(0, 2 * math.pi), 0.78 + 0.17 * rng.random()
    k = 0.5 + 0.3 * rng.random()
    e = 1.3 * k; ext = e + 0.4                         # semiasse massimo del nucleo; + margine
    # se la larva in movimento lo attraverserebbe, il nucleo scorre sul guscio verso l'alto o il basso;
    # vicino ai poli, dove l'anello è troppo stretto, si sposta anche verso l'equatore
    for du in (0.0, 0.15, 0.3, 0.45):
        uu = u * (1 - du); s = math.sqrt(1 - uu * uu)
        for dph in [0.0] + [q * sg * 0.12 for q in range(1, 14) for sg in (1, -1)]:
            loc = Vector((CX * uu * rr, CY * s * math.cos(ph + dph) * rr, CZ * s * math.sin(ph + dph) * rr))
            f_in = math.sqrt((loc.x / (CX - e)) ** 2 + (loc.y / (CY - e)) ** 2 + (loc.z / (CZ - e)) ** 2)
            if f_in > 0.96:
                loc *= 0.96 / f_in                     # interamente dentro il citoplasma, senza sporgere
            if larva_gap(loc, ext) > 0:
                break
        if larva_gap(loc, ext) > 0:
            break
    n_moved += (du, dph) != (0.0, 0.0); n_stuck += larva_gap(loc, ext) <= 0
    rot = (rng.random() * 3, rng.random() * 3, rng.random() * 3)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=1.0, location=loc, rotation=rot)
    o = bpy.context.active_object; o.name = f"Nucleo_{i:02d}"
    for v in o.data.vertices:                          # contorno irregolare
        v.co *= 1 + 0.12 * n3(v.co.x * 1.5 + i, v.co.y * 1.5, v.co.z * 1.5)
    o.scale = (1.15 * k, 0.8 * k, 0.6 * k); bpy.ops.object.shade_smooth(); o.data.materials.append(nuc_m)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.28)
    nl = bpy.context.active_object; nl.name = f"Nucleolo_{i:02d}"; nl.data.materials.append(nl_m)
    nl.parent = o; nl.location = (0.25, 0.1, 0.3); nl.scale = (1 / 1.1, 1 / 0.8, 1 / 0.65)
print(f"nuclei: {n_moved} spostati fuori dal percorso della larva, {n_stuck} ancora a contatto")

# ------------------------------------------------------------------ larva (curva animata)
cu = bpy.data.curves.new("Larva_curva", "CURVE")
cu.dimensions = "3D"; cu.bevel_depth = 1.0; cu.bevel_resolution = 6
cu.use_fill_caps = True; cu.resolution_u = 3
sp = cu.splines.new("POLY"); sp.points.add(NPTS - 1)
for i, (p, c) in enumerate(zip(sp.points, larva_points(0))):
    p.co = (*c, 1.0); p.radius = larva_radius(i / (NPTS - 1))
link(bpy.data.objects.new("Larva_L1", cu))
cu.materials.append(mat_larva())
for f in range(1 - KEY_PAD * KEY_STEP, FRAMES + 2 + KEY_PAD * KEY_STEP, KEY_STEP):
    for p, c in zip(sp.points, larva_points((f - 1) / FPS)):
        p.co = (*c, 1.0)
        p.keyframe_insert("co", frame=f)

# ------------------------------------------------------------------ capillari e globuli rossi
def mat_capillary():
    """Parete endoteliale sottile e torbida (non plastica): semitrasparente, ruvida, IOR relativo al tessuto."""
    m, nt, out = new_mat("Capillare")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    pset(b, **{"Base Color": (*hexc("#c88080"), 1), "Roughness": 0.45, "IOR": 1.03, "transmission": 0.6,
               "specular": 0.2})
    # opacità in funzione dell'angolo di vista: il bordo del vaso (parete vista di taglio) si vede,
    # il centro resta trasparente. Così anche i vasi lontani hanno un contorno senza velare la larva.
    lw = nt.nodes.new("ShaderNodeLayerWeight"); lw.inputs["Blend"].default_value = 0.5
    pw = node(nt, "ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = 1.6
    al = node(nt, "ShaderNodeMath"); al.operation = "MULTIPLY_ADD"; al.inputs[1].default_value = 0.38; al.inputs[2].default_value = 0.04
    nt.links.new(lw.outputs["Facing"], pw.inputs[0]); nt.links.new(pw.outputs[0], al.inputs[0])
    nt.links.new(al.outputs[0], b.inputs["Alpha"])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = node(nt, "ShaderNodeTexNoise", Scale=1.2, Detail=4.0)          # nuclei endoteliali, irregolarità
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    bump = node(nt, "ShaderNodeBump", Strength=0.2)
    nt.links.new(nz.outputs["Fac"], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    nt.links.new(b.outputs[0], out.inputs["Surface"])
    return m
cap_m = mat_capillary()
rbc_m = mat_simple("Globulo_rosso", "#80161a", rough=0.5, sss=0.4)          # scuro e opaco: niente "lucine"

def rbc_mesh():
    """Globulo rosso biconcavo (profilo di Evans-Fung, scalato)."""
    prof = []
    for i in range(25):
        x = i / 24
        h = 0.4 * math.sqrt(max(0, 1 - x * x)) * (0.21 + 2.0 * x * x - 1.12 * x ** 4) * 0.5
        prof.append((0.4 * x, h))
    ring = prof + [(r, -h) for r, h in reversed(prof)]
    seg, verts, faces = 32, [], []
    for r, h in ring:
        for j in range(seg):
            a = 2 * math.pi * j / seg
            verts.append((r * math.cos(a), r * math.sin(a), h))
    for i in range(len(ring) - 1):
        for j in range(seg):
            a, b = i * seg + j, i * seg + (j + 1) % seg
            faces.append((a, b, b + seg, a + seg))
    me = bpy.data.meshes.new("GR"); me.from_pydata(verts, [], faces); me.update()
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(rbc_m)
    return me
rbc_me = rbc_mesh()

def smax(a, b, k=1.5):
    return (a + b + math.sqrt((a - b) ** 2 + k * k)) / 2

def catmull_rom(pts, sub=8):
    """Polilinea fitta e liscia: la stessa geometria serve al tubo e al moto dei globuli."""
    P = [Vector(p) for p in pts]
    P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for j in range(sub):
            t = j / sub
            out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return out

class Path:
    def __init__(self, pts):
        self.p = pts; self.L = [0.0]
        for a_, b_ in zip(pts, pts[1:]):
            self.L.append(self.L[-1] + (b_ - a_).length)
    def at(self, u):
        """Posizione e tangente alla frazione u (0..1) della lunghezza."""
        d = (u % 1) * self.L[-1]
        lo, hi = 0, len(self.L) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.L[mid] <= d: lo = mid
            else: hi = mid
        seg = self.L[hi] - self.L[lo] or 1e-9
        t = (d - self.L[lo]) / seg
        return self.p[lo].lerp(self.p[hi], t), (self.p[hi] - self.p[lo]).normalized()

# --- rete capillare: maglia irregolare (anastomosi) sulla superficie della capsula --------------------
# nodi sparsi a caso sulla capsula + nodi lungo la fibra ospite oltre i poli; ogni nodo è collegato ai
# vicini più prossimi; il sangue entra da un polo ed esce dall'altro seguendo percorsi attraverso la maglia.
from mathutils import Quaternion
RBC_KEY = 10
ZAX = Vector((0, 0, 1))

def vessel_R(x):
    """Distanza dall'asse: appena fuori dalla capsula e, oltre i poli, appena fuori dalla fibra ospite
    (che si assottiglia verso la punta della capsula: i vasi la seguono invece di restare sospesi)."""
    t = x / (LEN + 0.5)
    shell = (WID * 1.08 + 0.4) * (1 - t * t) ** 0.72 if abs(t) < 1 else 0
    host = 6.2 * 1.1 * host_taper(x) + 1.2          # raggio della fibra ospite + margine per la sua ondulazione
    return smax(shell, host) + 0.5

def node_pos(x, phi):
    R = vessel_R(x)
    return Vector((x, R * math.cos(phi), R * math.sin(phi)))

nodes = []                                   # (x, phi)
tries = 0
while len(nodes) < 58 and tries < 20000:     # campionamento "blue noise" sulla capsula
    tries += 1
    x = rng.uniform(-0.9, 0.9) * LEN; phi = rng.uniform(0, 2 * math.pi)
    p = node_pos(x, phi)
    if all((p - node_pos(*q)).length > 6.3 for q in nodes):
        nodes.append((x, phi))
for xs in (-54, -45, -36, -28, 28, 36, 45, 54):   # anelli lungo la fibra ospite, fino ai poli
    for j in range(5):
        nodes.append((xs + rng.uniform(-2, 2), (j + 0.5 * (xs % 2)) / 5 * 2 * math.pi + rng.uniform(-0.3, 0.3)))
ends_l, ends_r = [], []
for j in range(7):                           # ingressi / uscite, fuori inquadratura
    ends_l.append(len(nodes)); nodes.append((-62, j / 7 * 2 * math.pi + rng.uniform(-0.3, 0.3)))
    ends_r.append(len(nodes)); nodes.append((62, j / 7 * 2 * math.pi + rng.uniform(-0.3, 0.3)))
P = [node_pos(*n) for n in nodes]

edges = set()
for i, p in enumerate(P):
        # lungo la fibra ospite i nodi si collegano agli anelli vicini, non a quelli dello stesso anello
    ring = abs(nodes[i][0]) > 26
    near = sorted((j for j in range(len(P)) if j != i and not (ring and abs(nodes[j][0] - nodes[i][0]) < 4)),
                  key=lambda j: (P[j] - p).length)
    for j in near[:3 if rng.random() < 0.7 else 4]:
        if (P[j] - p).length < 15:
            edges.add((min(i, j), max(i, j)))
adj = {i: set() for i in range(len(P))}
for i, j in edges:
    adj[i].add(j); adj[j].add(i)
# niente vasi a fondo cieco: si eliminano a ripetizione i nodi con un solo collegamento (tranne ingressi/uscite)
_keep = set(ends_l) | set(ends_r)
_changed = True
while _changed:
    _changed = False
    for i in range(len(P)):
        if i not in _keep and len(adj[i]) == 1:
            j = adj[i].pop(); adj[j].discard(i); edges.discard((min(i, j), max(i, j))); _changed = True

def edge_points(i, j, seed):
    """Vaso tra due nodi: segue la superficie, con una sinuosità tangenziale nulla agli estremi."""
    (x0, f0), (x1, f1) = nodes[i], nodes[j]
    df = (f1 - f0 + math.pi) % (2 * math.pi) - math.pi
    n = max(6, int((P[j] - P[i]).length / 0.5))
    amp = rng.uniform(0.4, 1.4)
    pts = []
    for k in range(n + 1):
        u = k / n
        x = x0 + (x1 - x0) * u
        w = amp * math.sin(math.pi * u) * n3(u * 2.5, seed, 0.5)        # sinuosità
        R = vessel_R(x)
        phi = f0 + df * u + w / R
        pts.append(Vector((x + 0.3 * w, R * math.cos(phi), R * math.sin(phi))))
    return pts

edge_geo, edge_rad = {}, {}
for n_e, (i, j) in enumerate(sorted(edges)):
    pts = edge_points(i, j, n_e * 1.7)
    edge_geo[(i, j)] = pts
    edge_rad[(i, j)] = rng.uniform(0.36, 0.52)                         # calibro variabile
    c = bpy.data.curves.new(f"Capillare_{n_e:03d}", "CURVE"); c.dimensions = "3D"
    c.bevel_depth = edge_rad[(i, j)]; c.bevel_resolution = 3; c.use_fill_caps = False
    sp_ = c.splines.new("POLY"); sp_.points.add(len(pts) - 1)
    for pt, co in zip(sp_.points, pts):
        pt.co = (*co, 1.0)
    cob = link(bpy.data.objects.new(f"Capillare_{n_e:03d}", c)); c.materials.append(cap_m); cob.visible_shadow = False

# raccordi agli incroci: una piccola sfera per nodo nasconde le estremità dei tubi e ammorbidisce la giunzione
bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=1.0)
_junc = bpy.context.active_object; _junc.data.materials.append(cap_m); bpy.ops.object.shade_smooth()
_junc_me = _junc.data; bpy.data.objects.remove(_junc)
for i in range(len(P)):
    if len(adj[i]) >= 2:
        rj = max(edge_rad[(min(i, j), max(i, j))] for j in adj[i]) * 1.15
        o = link(bpy.data.objects.new(f"Raccordo_{i:03d}", _junc_me))
        o.location = P[i]; o.scale = (rj, rj, rj); o.visible_shadow = False

def oriented(i, j):
    return edge_geo[(i, j)] if i < j else list(reversed(edge_geo[(j, i)]))

# percorsi di flusso da sinistra a destra, senza riusare vasi (niente globuli sovrapposti):
# percorso più breve (Dijkstra) con pesi casuali e penalità per i tratti all'indietro, ripetuto
import heapq
used, walks = set(), []
right = set(ends_r)
for attempt in range(40):
    if len(walks) >= 12:
        break
    jitter = {e: rng.uniform(1.0, 2.5) for e in edges}
    dist = {i: 0.0 for i in ends_l}; prev_n = {}
    heap = [(0.0, i) for i in ends_l]; goal = None
    while heap:
        d0, a_ = heapq.heappop(heap)
        if d0 > dist.get(a_, 1e18):
            continue
        if a_ in right:
            goal = a_; break
        for b_ in adj[a_]:
            e = (min(a_, b_), max(a_, b_))
            if e in used:
                continue
            back = max(0.0, nodes[a_][0] - nodes[b_][0])
            nd = d0 + (P[b_] - P[a_]).length * jitter[e] + 4 * back
            if nd < dist.get(b_, 1e18):
                dist[b_] = nd; prev_n[b_] = a_; heapq.heappush(heap, (nd, b_))
    if goal is None:
        break
    chain = [goal]
    while chain[-1] in prev_n:
        chain.append(prev_n[chain[-1]])
    chain.reverse()
    pts = []
    for a_, b_ in zip(chain, chain[1:]):
        used.add((min(a_, b_), max(a_, b_)))
        seg = oriented(a_, b_)
        pts += seg if not pts else seg[1:]
    walks.append(Path(pts))

def add_rbc(name, scale_k):
    o = link(bpy.data.objects.new(name, rbc_me))
    sxy = 0.8 * scale_k * rng.uniform(0.92, 1.05)
    o.scale = (sxy, sxy * rng.uniform(0.85, 1.0), 0.8 * scale_k * rng.uniform(0.9, 1.3))   # leggera deformazione
    o.rotation_mode = "QUATERNION"
    return o

n_rbc = 0
for w_i, path in enumerate(walks):
    L = path.L[-1]
    laps = max(1, round(180 / L))                # giri interi in LOOP secondi: velocità ~0.1 unità/fotogramma
    v = laps / (FPS * LOOP)
    # treni di globuli stipati alternati a tratti vuoti
    starts, d = [], rng.uniform(0, 5)
    while d < L - 1:
        for _ in range(rng.randint(3, 22)):        # colonna di globuli quasi a contatto
            if d >= L - 1:
                break
            starts.append(d / L); d += rng.uniform(0.35, 0.8)
        d += rng.uniform(2.0, 12)
    for start in starts:
        o = add_rbc(f"GR_{w_i:02d}_{n_rbc:04d}", 1.0); n_rbc += 1
        tilt = Vector((rng.random() - 0.5, rng.random() - 0.5, 0)).normalized()
        tilt_ang = 0.6 * rng.random() ** 1.5; spin0 = rng.random() * 6.28; spin_v = (rng.random() - 0.5) * 0.006
        side = Vector((rng.random() - 0.5, rng.random() - 0.5, rng.random() - 0.5)).normalized()
        side_amt = 0.1 * rng.random()                # non perfettamente centrato nel lume: niente pile regolari
        frames = list(range(1 - KEY_PAD * RBC_KEY, FRAMES + 2 + KEY_PAD * RBC_KEY, RBC_KEY))
        f_lo, f_hi = frames[0], frames[-1]
        # rientro dal polo sinistro: salto fuori inquadratura (anche nelle chiavi d'imbottitura)
        for nwrap in range(math.floor(start + v * (f_lo - 1)) + 1, math.floor(start + v * (f_hi - 1)) + 1):
            fw = 1 + (nwrap - start) / v
            if f_lo < fw - 0.01 and fw + 0.01 < f_hi:
                frames += [fw - 0.01, fw + 0.01]
        prev = None
        for f in sorted(frames):
            pos, tan = path.at(start + v * (f - 1))
            off = side - tan * side.dot(tan)
            if off.length > 1e-6:
                pos = pos + off.normalized() * side_amt
            q = ZAX.rotation_difference(tan) @ Quaternion(tilt, tilt_ang) @ Quaternion(ZAX, spin0 + spin_v * f)
            if prev is not None and prev.dot(q) < 0:
                q.negate()
            prev = q
            o.location = pos; o.rotation_quaternion = q
            o.keyframe_insert("location", frame=f); o.keyframe_insert("rotation_quaternion", frame=f)

# vasi fuori dai percorsi: pochi globuli fermi (flusso lento o stasi), qualcuno vuoto
for (i, j) in sorted(edges - used):
    pts = edge_geo[(i, j)]; pth = Path(pts)
    for _ in range(rng.choice((0, 0, 1, 2, 3))):
        pos, tan = pth.at(rng.uniform(0.15, 0.85))
        o = add_rbc(f"GR_fermo_{n_rbc:04d}", 1.0); n_rbc += 1
        o.location = pos
        o.rotation_quaternion = ZAX.rotation_difference(tan) @ Quaternion(Vector((1, 0, 0)), rng.uniform(-0.5, 0.5))
print(f"rete capillare: {len(edges)} vasi, {len(walks)} percorsi di flusso, {n_rbc} globuli rossi")

# ------------------------------------------------------------------ orientamento
# geometria costruita come nell'anteprima three.js (Y in alto): ruotiamo di +90° su X,
# così in Blender Z è in alto e la spirale guarda verso -Y. three.js (x, y, z) -> Blender (x, -z, y).
root = link(bpy.data.objects.new("Nurse_cell", None)); root.rotation_euler = (math.pi / 2, 0, 0)
for o in list(scene.collection.objects):
    if o is not root and o.parent is None:
        o.parent = root
bpy.context.view_layer.update()

# ------------------------------------------------------------------ mondo, luci, camera
world = bpy.data.worlds.new("Sfondo"); scene.world = world; world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (*hexc("#2a1410"), 1); bg.inputs["Strength"].default_value = 0.5

def sun(name, rot_from, strength, color, angle=12):
    ld = bpy.data.lights.new(name, "SUN"); ld.energy = strength; ld.color = hexc(color); ld.angle = math.radians(angle)
    o = link(bpy.data.objects.new(name, ld))
    o.rotation_euler = (-Vector(rot_from)).to_track_quat("-Z", "Y").to_euler()
    return o
sun("Luce_chiave", (-40, -55, 60), 4.0, "#fff0de")     # alto a sinistra, davanti
sun("Luce_riempimento", (55, -30, -30), 0.7, "#ffc8b8", 25)
sun("Controluce", (10, 80, 15), 2.0, "#ffb59a", 20)     # da dietro, come la luce trasmessa al microscopio

cam_d = bpy.data.cameras.new("Camera")
cam_d.sensor_fit = "VERTICAL"; cam_d.lens_unit = "FOV"; cam_d.angle_y = math.radians(28)
cam_d.clip_start, cam_d.clip_end = 1, 600
cam_d.dof.use_dof = True; cam_d.dof.aperture_fstop = 0.12   # fibre in primo piano morbide
cam = link(bpy.data.objects.new("Camera", cam_d)); scene.camera = cam
mira = link(bpy.data.objects.new("Mira_camera", None))   # punto inquadrato: dal centro verso la testa
tc = cam.constraints.new("TRACK_TO"); tc.target = mira; tc.track_axis = "TRACK_NEGATIVE_Z"; tc.up_axis = "UP_Y"
def cam_state(t):
    """Distanza, azimut, elevazione e punto mirato (coordinate three.js) al tempo t: parte dall'inquadratura
    della clip precedente e si avvicina lentamente, spostandosi verso il lato in cui la testa si solleva."""
    d = 78 - 18 * ease(1.0, 16.0, t) - 0.12 * t
    az = 0.30 * ease(2.0, 17.0, t) + 0.004 * t
    el = 0.24 + 0.06 * ease(2.0, 17.0, t)
    tgt = Vector((3.0, -2.0, 1.0)) * ease(4.0, 16.0, t)
    return d, az, el, tgt
for f in range(1 - KEY_PAD * 10, FRAMES + 2 + KEY_PAD * 10, 10):
    t = (f - 1) / FPS
    d, az, el, tgt = cam_state(t)
    p = tgt + Vector((d * math.sin(az) * math.cos(el), d * math.sin(el), d * math.cos(az) * math.cos(el)))
    cam.location = (p.x, -p.z, p.y); cam.keyframe_insert("location", frame=f)
    mira.location = (tgt.x, -tgt.z, tgt.y); mira.keyframe_insert("location", frame=f)
    cam_d.dof.focus_distance = d - 4 + 3 * ease(4.0, 16.0, t); cam_d.dof.keyframe_insert("focus_distance", frame=f)

# ------------------------------------------------------------------ salvataggio / render
if "--gpu" in args:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue  # backend non disponibile in questa build di Blender
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == kind]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            print("GPU:", kind, ", ".join(d.name for d in gpus))
            break
    else:
        print("nessuna GPU trovata: render sulla CPU")
if "--res" in args:
    scene.render.resolution_percentage = opt("--res", 100)
if "--save" in args:
    bpy.ops.wm.save_as_mainfile(filepath=opt("--save", "nurse_cell.blend"))
if "--still" in args:
    scene.frame_set(opt("--still", 1))
    scene.render.filepath = opt("--out", "//still.png")
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)
if "--render" in args:
    # --fstart / --fend: intervallo da renderizzare (l'animazione resta definita sull'intera sequenza)
    scene.frame_start = opt("--fstart", 1); scene.frame_end = opt("--fend", FRAMES)
    scene.render.use_persistent_data = True
    scene.render.filepath = opt("--render", "//render/frame_")
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(animation=True)
