"""
Strobilo di sfondo: un mucchio di nastro segmentato (proglottidi) che sta dietro agli scolici,
fuori fuoco. Uno solo, generico: non è di una specie in particolare.

Il mucchio si rende una volta sola, da sopra e di sbieco, e si sfoca; l'immagine (EXR lineare)
diventa il fondale dell'animazione (anima.py --sfondo). Così lo sfocato è pulito e non costa
nulla a ogni fotogramma.

  python strobilo.py --out mesh/fondale.exr

Forma del nastro (a occhio, proporzioni indicative): proglottidi prima più larghe che lunghe,
poi quadrate, poi più lunghe che larghe; ognuna si allarga un poco verso il margine posteriore,
che sporge sopra l'attacco della successiva (bordo a dente di sega); solco a ogni giunzione.
"""
import os, sys, argparse
import numpy as np
import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scena


def sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def larghezza(u):
    """Larghezza del nastro lungo la sua lunghezza (u da 0 a 1): stretta all'inizio (vicino al
    collo), poi piena; le proglottidi gravide un po' più strette."""
    return 0.45 + 1.25 * sstep(0.0, 0.45, u) - 0.25 * sstep(0.75, 1.0, u)


def linea(L, ds, seed, box):
    """Linea mediana del nastro sul piano del mucchio: curve dolci, tenuta dentro il riquadro.
    La curvatura nel piano è limitata dalla larghezza (un nastro piatto non può piegare di
    taglio più stretto di così senza accavallarsi su sé stesso)."""
    rng = np.random.default_rng(seed)
    n = int(L / ds)
    s = np.arange(n) * ds
    k = np.zeros(n)
    for _ in range(5):
        k += rng.uniform(0.08, 0.20) * np.sin(2 * np.pi * rng.uniform(0.02, 0.12) * s + rng.uniform(0, 6.28))
    kmax = 0.55 / larghezza(s / L)
    p = np.zeros((n, 2))
    p[0] = (-box[0] - 1.5, rng.uniform(-0.5, 0.5) * box[1])
    th = 0.0
    for i in range(1, n):
        x, y = p[i - 1]
        fuori = max(abs(x) / box[0], abs(y) / box[1])
        verso = np.arctan2(-y, -x)
        sterza = 0.0 if fuori < 0.6 or i * ds < 4 else 2.0 * (fuori - 0.6)
        kk = np.clip(k[i] + sterza * np.sin(verso - th), -kmax[i], kmax[i])
        th += kk * ds
        p[i] = p[i - 1] + ds * np.array([np.cos(th), np.sin(th)])
    return s, p


def costruisci(L=120.0, ds=0.012, seed=4, box=(6.5, 4.5), M=28):
    s, p = linea(L, ds, seed, box)
    n = len(s)
    rng = np.random.default_rng(seed + 7)
    u = s / L
    W = larghezza(u)
    # lunghezza delle proglottidi rispetto alla larghezza: da 0.25 (giovani) a 1.9 (gravide)
    Lp = W * (0.25 + 1.65 * sstep(0.15, 0.95, u))
    fase = np.cumsum(ds / Lp)
    f = fase % 1.0                                  # 0 = margine anteriore, 1 = posteriore
    # profilo di ogni proglottide: si allarga verso il fondo e il margine posteriore sporge
    w = W * (0.90 + 0.08 * f + 0.025 * sstep(0.85, 1.0, f))
    # dente di sega appena ammorbidito all'attacco della successiva
    w *= 1 - 0.035 * np.exp(-(f / 0.04) ** 2)
    t = 0.05 * W + 0.03
    giunto = np.exp(-(np.minimum(f, 1 - f) * Lp / 0.08) ** 2)
    t = t * (1 - 0.25 * giunto) * (1 + 0.10 * sstep(0.7, 1.0, f))
    # mucchio: ogni tratto si appoggia sopra i precedenti; un po' di torsione lungo il nastro
    h = 0.022 * s + 0.05 * np.sin(s * 0.7)
    rot = np.zeros(n)
    for _ in range(3):
        rot += rng.uniform(0.05, 0.12) * np.sin(2 * np.pi * rng.uniform(0.03, 0.10) * s + rng.uniform(0, 6.28))

    T = np.gradient(p, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    lat = np.stack([-T[:, 1], T[:, 0]], axis=1)   # di lato, sul piano
    a = np.linspace(0, 2 * np.pi, M, endpoint=False)
    cx = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.35
    cy = np.sin(a)
    V = np.zeros((n, M, 3))
    for j in range(M):
        dx = 0.5 * w * cx[j]; dz = 0.5 * t * cy[j]
        # torsione attorno alla linea mediana
        ox = dx * np.cos(rot) - dz * np.sin(rot)
        oz = dx * np.sin(rot) + dz * np.cos(rot)
        V[:, j, 0] = p[:, 0] + lat[:, 0] * ox
        V[:, j, 1] = p[:, 1] + lat[:, 1] * ox
        V[:, j, 2] = h + oz
    V = V.reshape(-1, 3)
    F = []
    idx = np.arange(n * M).reshape(n, M)
    for j in range(M):
        j2 = (j + 1) % M
        a0 = idx[:-1, j]; a1 = idx[:-1, j2]; b0 = idx[1:, j]; b1 = idx[1:, j2]
        F.append(np.stack([a0, b0, b1], 1)); F.append(np.stack([a0, b1, a1], 1))
    F = np.concatenate(F)
    # tappi alle estremità
    c0 = len(V); c1 = c0 + 1
    V = np.vstack([V, p[0].tolist() + [h[0]], p[-1].tolist() + [h[-1]]])
    tap = [(c0, idx[0, (j + 1) % M], idx[0, j]) for j in range(M)] + \
          [(c1, idx[-1, j], idx[-1, (j + 1) % M]) for j in range(M)]
    F = np.vstack([F, np.array(tap)])
    g = np.concatenate([np.repeat(giunto, M), [0.0, 0.0]]).astype(np.float32)
    return V.astype(np.float32), F.astype(np.int32), g


def mesh_blender(V, F, nome, coll):
    me = bpy.data.meshes.new(nome)
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel())
    me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, 3, dtype=np.int32))
    me.update(calc_edges=True); me.validate(); me.shade_smooth()
    ob = bpy.data.objects.new(nome, me); coll.objects.link(ob)
    return ob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True, help='immagine EXR del fondale (già sfocata)')
    ap.add_argument('--nitido', default=None, help='salva anche la versione a fuoco (PNG), per controllo')
    ap.add_argument('--campioni', type=int, default=96)
    ap.add_argument('--larg', type=int, default=2240)
    ap.add_argument('--sfoca', type=float, default=0.0045, help='sfocatura, in frazioni della larghezza')
    a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:])

    sc = scena.prepara(a.campioni, 'foto')
    sc.render.resolution_x = a.larg
    sc.render.resolution_y = int(round(a.larg / 1.75))
    V, F, g = costruisci()
    ob = mesh_blender(V, F, 'strobilo', sc.collection)
    at = ob.data.attributes.new('giunto', 'FLOAT', 'POINT'); at.data.foreach_set('value', g)
    ob.data.materials.append(scena.materiale_foto('foto_strobilo', tipo='strobilo'))
    # piano scuro sotto il mucchio, appena visibile tra un nastro e l'altro
    pv = np.array([[-30, -30, -0.15], [30, -30, -0.15], [30, 30, -0.15], [-30, 30, -0.15]], np.float32)
    piano = mesh_blender(pv, np.array([[0, 1, 2], [0, 2, 3]], np.int32), 'piano', sc.collection)
    mp = bpy.data.materials.new('piano'); mp.use_nodes = True
    mp.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.012, 0.012, 0.014, 1)
    mp.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = 0.6
    piano.data.materials.append(mp)
    # camera di sbieco dall'alto, come chi guarda un mucchio sul tavolo
    pos, guarda = Vector((0.0, -12.0, 11.5)), Vector((0.0, 0.5, 1.2))
    cam = scena.camera(sc, tuple(pos), tuple(guarda), focale=34)
    cam.data.sensor_fit = 'HORIZONTAL'
    scena.piazza_luci_foto(pos, cam.matrix_world.to_3x3(), guarda)
    sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'
    sc.render.image_settings.file_format = 'OPEN_EXR'
    sc.render.image_settings.color_depth = '32'
    tmp = a.out.replace('.exr', '') + '_nitido.exr'      # tenuto: si può risfocare senza rifare il render
    sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True)

    from scipy.ndimage import gaussian_filter
    im = bpy.data.images.load(tmp)
    w_, h_ = im.size
    px = np.array(im.pixels[:], dtype=np.float32).reshape(h_, w_, 4)
    if a.nitido:
        sc.view_settings.view_transform = 'AgX'
        sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_depth = '8'
        im.save_render(a.nitido, scene=sc)
    sig = a.sfoca * w_
    for c in range(3):
        px[:, :, c] = gaussian_filter(px[:, :, c], sig, mode='nearest')
    out = bpy.data.images.new('sfocato', w_, h_, alpha=True, float_buffer=True)
    out.pixels[:] = px.ravel()
    # EXR lineare a mezza precisione e compresso: poche centinaia di kB, abbastanza per uno sfondo sfocato
    st = sc.render.image_settings
    st.file_format = 'OPEN_EXR'; st.color_depth = '16'; st.exr_codec = 'DWAA'; st.color_mode = 'RGB'
    out.save_render(a.out, scene=sc)
    print('scritto', a.out)


if __name__ == '__main__':
    main()
