"""Versione foto: la foto vera del verme, ritagliata da foto_profilo.py, animata con lo stesso
scheletro e lo stesso movimento della versione 3D e ripresa esattamente dall'alto.

Uso:  python foto_profilo.py FOTO --testa destra   (una volta, scrive foto/)
      python build_foto.py [--out clonorchis_foto.blend] [--sfondo nero|chiaro]

La forma del corpo (contorno e linea mediana) viene dalla foto, scalata a L0 mm; lo spessore da forma.py.
La foto è applicata come colore emesso (l'aspetto resta quello della foto), con una piccola parte
di luce diffusa perché le pieghe del margine si leggano.
"""
import bpy, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from forma import L0, T, prof_t
import scena

args = scena.argomenti()
OUT = os.path.abspath(args.get('out', os.path.join(HERE, 'clonorchis_foto.blend')))
SFONDO = args.get('sfondo', 'nero')
from foto_forma import semilarg, mediana, uv


sc = scena.nuova_scena()
body, verts, vu, vc = scena.corpo(sc, semilarg, lambda u: T * prof_t(u), mediana, uv)
arm, frame_pts = scena.scheletro_e_moto(sc, body, verts, vu, vc, semilarg)

# ------------------------------------------------------------------ materiale: la foto
mat = bpy.data.materials.new('foto')
nt = mat.node_tree
nodes, links = nt.nodes, nt.links
for n in list(nodes):
    nodes.remove(n)
out = nodes.new('ShaderNodeOutputMaterial'); out.location = (600, 0)
uvn = nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'organi'; uvn.location = (-900, 0)
img = nodes.new('ShaderNodeTexImage'); img.location = (-650, 0)
img.image = bpy.data.images.load(os.path.join(HERE, 'foto', 'texture.png'), check_existing=True)
img.image.alpha_mode = 'STRAIGHT'
img.interpolation = 'Cubic'
img.extension = 'EXTEND'
links.new(uvn.outputs['UV'], img.inputs['Vector'])
em = nodes.new('ShaderNodeEmission'); em.location = (-250, 120)
links.new(img.outputs['Color'], em.inputs['Color'])
em.inputs['Strength'].default_value = 0.82
dif = nodes.new('ShaderNodeBsdfDiffuse'); dif.location = (-250, -60)
links.new(img.outputs['Color'], dif.inputs['Color'])
add = nodes.new('ShaderNodeAddShader'); add.location = (0, 60)
links.new(em.outputs['Emission'], add.inputs[0])
links.new(dif.outputs['BSDF'], add.inputs[1])
tr = nodes.new('ShaderNodeBsdfTransparent'); tr.location = (0, -120)
mix = nodes.new('ShaderNodeMixShader'); mix.location = (300, 0)
links.new(img.outputs['Alpha'], mix.inputs['Fac'])
links.new(tr.outputs['BSDF'], mix.inputs[1])
links.new(add.outputs['Shader'], mix.inputs[2])
links.new(mix.outputs['Shader'], out.inputs['Surface'])
body.data.materials.append(mat)

# ------------------------------------------------------------------ mondo, camera, luce
if SFONDO == 'chiaro':
    world = bpy.data.worlds.new('chiaro')
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.92, 0.92, 0.92, 1)
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = 1.0
    sc.world = world
else:
    scena.mondo_nero(sc)
cam, CEN = scena.camera_dall_alto(sc, frame_pts)
# luce diffusa morbida dall'alto: dà solo un leggero modellato alle pieghe
scena.area(sc, CEN, 'luce_alto', (-6, -8, 40), 2200, 60, (1.0, 1.0, 1.0))
scena.impostazioni_render(sc, samples=24, res=(1280, 720), view='Standard', exposure=0.0)
sc.cycles.use_denoising = False
scena.salva(OUT)
