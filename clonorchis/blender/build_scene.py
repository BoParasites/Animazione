"""Costruisce la scena Blender di Clonorchis sinensis in 3D (unità: 1 = 1 mm).

Uso:  python build_scene.py [--out clonorchis.blend]
(con bpy come modulo Python, oppure: blender -b -P build_scene.py -- --out ...)

La scena contiene:
- corpo lenticolare a margini sottili con il contorno del verme fotografato e la disposizione vera
  degli organi (foto/viva_*.png), oppure con --organi disegnati la mappa di texture_organi.py;
- materiale opaco con subsurface scattering (nessun riflesso speculare apprezzabile), colori presi
  dal video di colangioscopia di riferimento (texture_viva.py);
- armatura e shape key del margine animate da moto.py (parti comuni in scena.py);
- luce quasi coassiale alla camera (come l'endoscopio), radente debole da più lati e poca luce
  trasmessa da sotto, su fondo nero; camera fissa a 70°.
"""
import bpy, math, os, sys
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from forma import L0, W, T, prof_w, prof_t
import scena

args = scena.argomenti()
OUT = os.path.abspath(args.get('out', os.path.join(HERE, 'clonorchis.blend')))
# organi: 'foto' = disposizione vera dal preparato fotografato, ricolorata come un verme vivo
# (foto_profilo.py + texture_viva.py); 'disegnati' = mappa disegnata da texture_organi.py
ORGANI = args.get('organi', 'foto' if os.path.exists(os.path.join(HERE, 'foto', 'viva_colore.png')) else 'disegnati')
print('organi:', ORGANI)
sc = scena.nuova_scena()
if ORGANI == 'foto':
    from foto_forma import semilarg, mediana, uv
    tex_dir = os.path.join(HERE, 'foto')
    MAPPE = ('viva_colore.png', 'viva_densita.png', 'viva_rilievo.png')
else:
    semilarg, mediana, uv = (lambda u: W * prof_w(u)), (lambda u: 0.0), (lambda u, c: (u, 0.5 * (c + 1)))
    tex_dir = os.path.join(HERE, 'tex')
    MAPPE = ('colore.png', 'densita.png', 'rilievo.png')
# spessore: il preparato è schiacciato sotto il vetrino; qui il corpo è 1,6 volte più spesso del profilo
# di forma.py (circa 1 mm al massimo) perché abbia volume. È una scelta, non una misura.
SPESS = float(args.get('spessore', 1.6))
body, verts, vu, vc = scena.corpo(sc, semilarg, lambda u: SPESS * T * prof_t(u), mediana, uv)
arm, frame_pts = scena.scheletro_e_moto(sc, body, verts, vu, vc, semilarg)

# ------------------------------------------------------------------ materiale
mat = bpy.data.materials.new('tessuto_vivo')
nt = mat.node_tree
nodes, links = nt.nodes, nt.links
bsdf = nodes.get('Principled BSDF')


def img_node(fn, noncolor, x, y):
    n = nodes.new('ShaderNodeTexImage')
    n.image = bpy.data.images.load(os.path.join(tex_dir, fn), check_existing=True)
    if noncolor:
        n.image.colorspace_settings.name = 'Non-Color'
    n.interpolation = 'Cubic'
    n.location = (x, y)
    return n


uvn = nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'organi'; uvn.location = (-1100, 0)
col = img_node(MAPPE[0], False, -800, 300)
den = img_node(MAPPE[1], True, -800, 0)
ril = img_node(MAPPE[2], True, -800, -300)
for n in (col, den, ril):
    links.new(uvn.outputs['UV'], n.inputs['Vector'])
links.new(col.outputs['Color'], bsdf.inputs['Base Color'])
bsdf.subsurface_method = 'RANDOM_WALK'
bsdf.inputs['Subsurface Weight'].default_value = 1.0
bsdf.inputs['Subsurface Radius'].default_value = (1.0, 0.9, 0.82)   # quasi neutro: il verme vivo è grigio
if 'Subsurface IOR' in bsdf.inputs:
    bsdf.inputs['Subsurface IOR'].default_value = 1.38
bsdf.inputs['Roughness'].default_value = 0.75
bsdf.inputs['Specular IOR Level'].default_value = 0.08     # niente lucido: tessuto opaco
bsdf.inputs['IOR'].default_value = 1.38
# negli organi il tessuto è più denso: il cammino medio di diffusione si accorcia
mr = nodes.new('ShaderNodeMapRange'); mr.location = (-450, 0)
mr.inputs['To Min'].default_value = 0.4
mr.inputs['To Max'].default_value = 0.12
links.new(den.outputs['Color'], mr.inputs['Value'])
links.new(mr.outputs['Result'], bsdf.inputs['Subsurface Scale'])
# rilievo degli organi + grana fine del tegumento
bump1 = nodes.new('ShaderNodeBump'); bump1.location = (-450, -300)
bump1.inputs['Strength'].default_value = float(args.get('rilievo', 0.6))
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

# ------------------------------------------------------------------ mondo, camera, luci, render
scena.mondo_nero(sc)
cam, CEN = scena.camera_prospettica(sc, frame_pts, el_deg=70, az_deg=12, fill=0.92)
# luce quasi dalla direzione della camera, come la luce dell'endoscopio nel video di riferimento
# (il verme appare opaco e grigio, non luminoso); un po' di luce radente da più lati per staccare i
# margini sottili dal fondo nero e poca luce trasmessa da sotto, invisibile alla camera
scena.area(sc, CEN, 'luce_camera', (-5, -15, 36), 1750, 18, (1.0, 0.98, 0.96))
# luce principale bassa da sinistra: modella il dorso bombato (chiaro da un lato, più scuro verso il
# margine opposto) e fa leggere il rilievo degli organi
scena.area(sc, CEN, 'luce_chiave', (-24, 10, 12), 1500, 8, (1.0, 0.98, 0.95))
for k, (az, pw) in enumerate([(30, 500), (130, 340), (215, 450), (310, 280)]):
    a = math.radians(az)
    scena.area(sc, CEN, f'luce_radente_{k}', (30 * math.cos(a), 30 * math.sin(a), 9), pw, 14, (1.0, 0.97, 0.93))
sotto = scena.area(sc, CEN, 'luce_trasmessa', (0, 0, -16), 1500, 34, (1.0, 0.97, 0.92))   # margini appena traslucidi
sotto.visible_camera = False
scena.impostazioni_render(sc, exposure=0.2)
scena.salva(OUT)
