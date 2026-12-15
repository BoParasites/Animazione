"""
Strobilo di sfondo: un mucchio di nastro segmentato (proglottidi) che sta dietro agli scolici,
fuori fuoco. Uno solo, generico: non è di una specie in particolare.

Il mucchio si rende una volta sola, da sopra e di sbieco, e si sfoca; l'immagine (EXR lineare)
diventa il fondale dell'animazione (anima.py --sfondo). Così lo sfocato è pulito e non costa
nulla a ogni fotogramma.

  python strobilo.py --out mesh/fondale.exr

Forma del nastro (a occhio, proporzioni indicative, sul modello dell'animazione 3D di
riferimento): sezione piatta e carnosa con i margini arrotondati; proglottidi un po' gonfie al
centro, con un solco a ogni giunzione e il margine posteriore appena più largo; nel tratto
sottile a perline, con strozzature marcate, più avanti quasi il doppio più lunghe che larghe.

Il mucchio: il nastro curva poco finché sta di piatto e, per tornare indietro ai margini del
mucchio, fa a volte un'ansa stretta stando di taglio. Ogni tratto si posa su ciò che è già stato
posato (mappa delle altezze) e si adagia sui nastri sotto come una tagliatella bagnata: la
sezione segue l'appoggio e scende dai bordi con pendenza limitata. Dove sta di taglio resta a
quota costante, perché un nastro di taglio non si piega in verticale.
"""
import os, sys, argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d, gaussian_filter, maximum_filter, maximum_filter1d, label, find_objects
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
    return SCALA * (0.22 + 1.20 * sstep(0.0, 0.40, u) - 0.25 * sstep(0.75, 1.0, u))


SCALA = 0.5         # larghezza del nastro rispetto al mucchio
P_ANSA = 0.35       # quota di inversioni fatte con un'ansa di taglio (le altre: curva larga di piatto)


def linea(L, ds, seed, box):
    """Linea mediana del nastro sul piano del mucchio. Un nastro piatto curva poco di piatto
    (curvatura limitata dalla larghezza); per tornare indietro fa una curva stretta stando di
    taglio, come fa un nastro vero. Le inversioni scattano quando il nastro esce dal riquadro:
    le anse di taglio restano così ai margini del mucchio e non ci passa sopra altro nastro."""
    rng = np.random.default_rng(seed)
    n = int(L / ds)
    s = np.arange(n) * ds
    W = larghezza(s / L)
    kr = np.zeros(n)
    for _ in range(5):
        kr += rng.uniform(0.05, 0.14) * np.sin(2 * np.pi * rng.uniform(0.03, 0.15) * s + rng.uniform(0, 6.28))
    kpiatto = 0.42 / W
    p = np.zeros((n, 2)); k = np.zeros(n)
    p[0] = (-box[0] - 1.0, rng.uniform(-0.4, 0.4) * box[1])
    th = rng.uniform(-0.3, 0.3)
    giro, kg, ultimo = 0.0, 0.0, -1e9
    soglia = 0.9
    for i in range(1, n):
        x, y = p[i - 1]
        fuori = max(abs(x) / box[0], abs(y) / box[1])
        verso = np.arctan2(-y, -x)
        if giro <= 0 and s[i] - ultimo > 4.0 and s[i] > 3.0 and fuori > soglia and np.cos(verso - th) < 0.2:
            if rng.random() < P_ANSA:
                r = max(W[i] * rng.uniform(0.60, 0.85), 0.20)
                kg = (np.sign(np.sin(verso - th)) or 1.0) / r
                giro = np.pi * rng.uniform(0.85, 1.15) * r
            ultimo = s[i]
            soglia = rng.uniform(0.80, 1.05)
        if giro > 0:
            kk = kg; giro -= ds
        else:
            sterza = 0.0 if fuori < 0.6 or s[i] < 3 else 3.0 * (fuori - 0.6)
            kk = np.clip(kr[i] + sterza * np.sin(verso - th), -kpiatto[i], kpiatto[i])
        k[i] = kk
        th += kk * ds
        p[i] = p[i - 1] + ds * np.array([np.cos(th), np.sin(th)])
    return s, p, k


def adagia(hr, ds):
    """Altezza della linea mediana: liscia lungo il nastro ma mai sotto quella richiesta."""
    h = hr.copy()
    for sig in (0.35, 0.20):
        h = np.maximum(gaussian_filter1d(h, sig / ds, axis=0, mode='nearest', truncate=2.0), hr)
    return h


def costruisci(L=380.0, ds=0.008, seed=4, box=(6.5, 4.5), M=32, K=15):
    s, p, k = linea(L, ds, seed, box)
    n = len(s)
    rng = np.random.default_rng(seed + 7)
    u = s / L
    W = larghezza(u)
    # proglottidi: lunghe circa quanto larghe nel tratto sottile, quasi il doppio in fondo
    Lp = W * (0.85 + 0.95 * sstep(0.35, 0.95, u))
    fase = np.cumsum(ds / Lp)
    f = fase % 1.0                                   # 0 = margine anteriore, 1 = posteriore
    cusc = np.sin(np.pi * f)                         # 0 alle giunzioni, 1 a metà proglottide
    giunto = np.exp(-(np.minimum(f, 1 - f) * Lp / (0.035 * np.sqrt(W / 1.4))) ** 2)
    stretto = 1 - sstep(0.30, 1.0, W)                # 1 dove il nastro è stretto
    # margini convessi, un po' più larghi in fondo a ogni proglottide (bordo a dente di sega),
    # strozzatura alla giunzione più marcata dove il nastro è stretto
    c_w = 0.93 - 0.25 * stretto
    w = W * (c_w + (1 - c_w) * cusc ** 0.6) * (0.97 + 0.05 * f)
    # spessore: carnoso, cuscinetto al centro, solco alla giunzione
    T0 = 0.10 * W + 0.03
    c_t = 0.80 - 0.30 * stretto
    t = T0 * (c_t + (1 - c_t) * cusc ** 0.6) * (1 - 0.12 * giunto)

    # torsione: di taglio nelle curve strette, piccoli ondeggiamenti, due mezzi giri lenti
    alza = sstep(0.30, 0.85, np.abs(k) * W)
    alza = gaussian_filter1d(maximum_filter1d(alza, int(1.2 / ds)), 0.35 / ds)
    lab, nl = label(alza > 0.02)
    rot = 1.25 * alza * rng.choice([-1.0, 1.0], nl + 1)[lab]      # anse un po' coricate
    for _ in range(3):
        rot += rng.uniform(0.03, 0.07) * np.sin(2 * np.pi * rng.uniform(0.05, 0.2) * s + rng.uniform(0, 6.28))
    for s0 in rng.uniform(0.15, 0.85, 2) * L:
        rot += rng.choice([-1, 1]) * np.pi * sstep(s0, s0 + rng.uniform(2.5, 4.0), s)
    ts = sstep(0.12, 0.5, np.abs(np.sin(rot)))      # 1 dove il nastro sta di taglio

    # mucchio: ogni tratto si posa su ciò che è già stato posato (mappa delle altezze); dove è
    # piatto si adagia sui nastri sotto come una tagliatella bagnata (la sezione segue l'appoggio
    # e scende dai bordi con pendenza limitata); dove sta di taglio resta a quota costante, perché
    # un nastro di taglio non si piega in verticale.
    passo = 0.05
    x0, y0 = p[:, 0].min() - 3, p[:, 1].min() - 3
    G = np.zeros((int((p[:, 0].max() + 3 - x0) / passo) + 1, int((p[:, 1].max() + 3 - y0) / passo) + 1))
    T2 = np.gradient(p, axis=0); T2 /= np.linalg.norm(T2, axis=1)[:, None]
    lat2 = np.stack([-T2[:, 1], T2[:, 0]], axis=1)
    mezzo_l = 0.5 * w * np.abs(np.cos(rot)) + 0.5 * t * np.abs(np.sin(rot))   # metà ingombro sul piano
    mezzo_h = 0.5 * w * np.abs(np.sin(rot)) + 0.5 * t * np.abs(np.cos(rot))   # metà ingombro in altezza
    offK = np.linspace(-1, 1, K)
    offS = np.linspace(-1, 1, 29)
    pend = 0.9

    def celle(i, off):
        q = p[i][None, :] + lat2[i][None, :] * (off[:, None] * mezzo_l[i])
        return ((q[:, 0] - x0) / passo).astype(int), ((q[:, 1] - y0) / passo).astype(int)

    def locale(i):
        ci, cj = celle(i, offK)
        d = G[ci, cj] + mezzo_h[i] + 0.005
        xk = offK * mezzo_l[i]
        z = (d[None, :] - pend * np.abs(xk[:, None] - xk[None, :])).max(axis=1)
        return z, d.max()

    D = int(1.6 / ds); B = int(0.5 / ds); pad = int(2.2 / ds)
    h_raw = np.zeros(n); dl_raw = np.zeros((n, K))
    h = np.zeros(n); dl = np.zeros((n, K))

    def finalizza(lo, hi, top):
        # inviluppo liscio delle quote richieste, lungo il nastro e attraverso la sezione:
        # massimo locale e poi media su una finestra non più larga (così non scende sotto)
        a0 = max(0, lo - pad)
        z = h_raw[a0:top, None] + dl_raw[a0:top]
        z = maximum_filter(z, size=(2 * int(0.2 / ds) + 1, 5), mode='nearest')
        z = gaussian_filter(z, (0.10 / ds, 0.8), mode='nearest', truncate=2.0)
        z = adagia(z, ds)
        h[lo:hi] = z[lo - a0:hi - a0, K // 2]
        dl[lo:hi] = z[lo - a0:hi - a0] - h[lo:hi, None]

    def scrivi(lo, hi):
        for j in range(lo, hi):
            ci, cj = celle(j, offS)
            np.maximum.at(G, (ci, cj), h[j] + np.interp(offS, offK, dl[j]) + mezzo_h[j])

    zone, nz = label(ts > 0.01)
    limiti = find_objects(zone)
    fatta = np.zeros(nz + 1, bool)
    lo = 0
    for i in range(n):
        z = zone[i]
        if z == 0:
            zk, _ = locale(i)
            h_raw[i] = zk[K // 2]; dl_raw[i] = zk - zk[K // 2]
        elif not fatta[z]:
            a_, b_ = limiti[z - 1][0].start, limiti[z - 1][0].stop
            zs, mx = zip(*[locale(j) for j in range(a_, b_)])
            zs = np.array(zs); mx = np.array(mx)
            hz = gaussian_filter1d(maximum_filter1d(mx, int(1.5 / ds), mode='nearest'), 0.4 / ds, mode='nearest')
            hz = np.maximum(hz, mx)
            tz = ts[a_:b_]; mid = zs[:, K // 2]
            h_raw[a_:b_] = (1 - tz) * mid + tz * hz
            dl_raw[a_:b_] = (1 - tz)[:, None] * (zs - mid[:, None])
            fatta[z] = True
        if i - D >= lo + B:
            finalizza(lo, lo + B, i + 1); scrivi(lo, lo + B); lo += B
    finalizza(lo, n, n)

    # sistema di riferimento lungo il nastro, in 3D
    C = np.column_stack([p, h])
    T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    lat0 = np.column_stack([-T[:, 1], T[:, 0], np.zeros(n)]); lat0 /= np.linalg.norm(lat0, axis=1)[:, None]
    N = np.cross(T, lat0); N /= np.linalg.norm(N, axis=1)[:, None]
    lat = np.cross(N, T)
    dW = lat * np.cos(rot)[:, None] + N * np.sin(rot)[:, None]
    dT = -lat * np.sin(rot)[:, None] + N * np.cos(rot)[:, None]
    # sezione: piatta con i margini arrotondati (superellisse)
    a = np.linspace(0, 2 * np.pi, M, endpoint=False)
    e = 2 / 2.6
    cx = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** e
    cy = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** e
    V = C[:, None, :] + (0.5 * w)[:, None, None] * cx[None, :, None] * dW[:, None, :] \
        + (0.5 * t)[:, None, None] * cy[None, :, None] * dT[:, None, :]
    # adagiamento: ogni punto della sezione scende o sale secondo l'appoggio sotto di lui
    q = (cx + 1) / 2 * (K - 1)
    i0 = np.clip(np.floor(q).astype(int), 0, K - 2); fr = q - i0
    V[:, :, 2] += (dl[:, i0] * (1 - fr) + dl[:, i0 + 1] * fr) * (1 - ts)[:, None]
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
    V = np.vstack([V, C[0], C[-1]])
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
    ap.add_argument('--sfoca', type=float, default=0.002, help='sfocatura, in frazioni della larghezza')
    ap.add_argument('--da-nitido', default=None, help='non rifà il render: risfoca questo EXR nitido già salvato')
    a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:])

    sc = scena.prepara(a.campioni, 'foto')
    if a.da_nitido:
        sfoca(sc, a.da_nitido, a.out, a.sfoca)
        return
    sc.render.resolution_x = a.larg
    sc.render.resolution_y = int(round(a.larg / 1.75))
    V, F, g = costruisci()
    ob = mesh_blender(V, F, 'strobilo', sc.collection)
    at = ob.data.attributes.new('giunto', 'FLOAT', 'POINT'); at.data.foreach_set('value', g)
    ob.data.materials.append(scena.materiale_foto('foto_strobilo', tipo='strobilo'))
    # piano scuro sotto il mucchio, appena visibile tra un nastro e l'altro
    pv = np.array([[-30, -30, -0.002], [30, -30, -0.002], [30, 30, -0.002], [-30, 30, -0.002]], np.float32)
    piano = mesh_blender(pv, np.array([[0, 1, 2], [0, 2, 3]], np.int32), 'piano', sc.collection)
    mp = bpy.data.materials.new('piano'); mp.use_nodes = True
    mp.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.012, 0.012, 0.014, 1)
    mp.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = 0.6
    piano.data.materials.append(mp)
    # camera di sbieco dall'alto, come chi guarda un mucchio sul tavolo
    pos, guarda = Vector((0.0, -12.0, 11.5)), Vector((0.0, -0.1, 0.5))
    cam = scena.camera(sc, tuple(pos), tuple(guarda), focale=34)
    cam.data.sensor_fit = 'HORIZONTAL'
    scena.piazza_luci_foto(pos, cam.matrix_world.to_3x3(), guarda)
    sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'
    sc.render.image_settings.file_format = 'OPEN_EXR'
    sc.render.image_settings.color_depth = '32'
    tmp = a.out.replace('.exr', '') + '_nitido.exr'      # tenuto: si può risfocare senza rifare il render
    sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    if a.nitido:
        im = bpy.data.images.load(tmp)
        sc.view_settings.view_transform = 'AgX'
        sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_depth = '8'
        im.save_render(a.nitido, scene=sc)
    sfoca(sc, tmp, a.out, a.sfoca)


def sfoca(sc, nitido, uscita, quanto):
    """Sfoca l'EXR nitido e lo salva come fondale. Il fondale nei fotogrammi è ingrandito circa
    1,8 volte: la sfocatura va tenuta bassa, o le giunzioni tra le proglottidi spariscono."""
    im = bpy.data.images.load(nitido)
    w_, h_ = im.size
    px = np.array(im.pixels[:], dtype=np.float32).reshape(h_, w_, 4)
    sig = quanto * w_
    for c in range(3):
        px[:, :, c] = gaussian_filter(px[:, :, c], sig, mode='nearest')
    out = bpy.data.images.new('sfocato', w_, h_, alpha=True, float_buffer=True)
    out.pixels[:] = px.ravel()
    # EXR lineare a mezza precisione e compresso: poche centinaia di kB, abbastanza per uno sfondo sfocato
    st = sc.render.image_settings
    st.file_format = 'OPEN_EXR'; st.color_depth = '16'; st.exr_codec = 'DWAA'; st.color_mode = 'RGB'
    out.save_render(uscita, scene=sc)
    print('scritto', uscita)


if __name__ == '__main__':
    main()
