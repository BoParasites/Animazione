"""Gli stadi uno per uno: per ogni modello di modelli/ una scena breve su fondo nero, con la camera che gira
lentamente attorno all'organismo, che resta al centro e si muove come nel video di riferimento. Niente scritte.

Uso:
    python anima_stadi.py -- [--solo cercaria,giovane] [--secondi 6] [--res 960x540] [--campioni 8] [--render]
Salva clip/NN_stadio.blend (collegati ai file di modelli/, come la scena del ciclo); con --render scrive i
fotogrammi in clip/NN_stadio/ (si può interrompere e riprendere: salta quelli già fatti).

Movimenti, dal video di riferimento (Bennett & Barlow 2021; i tempi sono quelli del video, che in alcuni tratti è
accelerato e lo dice):
  uovo          fermo; nel video le uova in acqua quasi non si muovono (1:04–1:09). Qui ruota appena.
  uovo embr.    il miracidio formato si gira dentro il guscio e le ciglia battono (1:10–1:21, accelerato 5 volte).
  miracidio     nuota veloce girando sul suo asse e si piega a banana quando cambia direzione (1:43–1:45,
                accelerato 4 volte). Qui un giro ogni 2 s e una piegata a metà clip.
  sporocisti,   non sono nel video. Sacchi che si contraggono piano, a onde (stima mia); la redia è più
  redia         mobile della sporocisti (si sposta nei tessuti della lumaca), quindi onde più ampie e veloci.
  cercaria      la coda batte a S, con circa una lunghezza d'onda lungo la coda e un'ampiezza simile al diametro
                del corpo, circa 3 battiti al secondo sullo schermo; il corpo oscilla e tutto l'animale si
                capovolge di continuo, così il piano del battito gira (2:16–2:25, nessuna accelerazione dichiarata).
  cisti         ferma (2:43).
  giovane       si allunga e si accorcia di circa due volte ogni 1,5 s circa, con la testa che sonda a destra e a
                sinistra e il corpo che si incurva a banana (3:13–3:31).
  adulto        lento: il cono cefalico si allunga e si ritira, i margini ondeggiano, la larghezza cambia a onde
                (0:25–1:01 e 3:34–3:41). Qui periodi di 5–6 s.
I periodi e le ampiezze sono letti a occhio sul video: sono stime.
"""
import math
import os
import sys
import time

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, QUI)

import bpy  # noqa: E402
import addon_utils  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

import anima_ciclo as AC  # noqa: E402
import costruisci_modelli as CM  # noqa: E402
from fb import gn, rig  # noqa: E402

FPS = 24
TAU = 2 * math.pi


def rot(axis, ang):
    return Matrix.Rotation(ang, 4, Vector(axis))


def oggetti_corpo(m, escludi=('forma',)):
    """Oggetti del modello da deformare insieme: mesh e nuvole di punti figli diretti della radice."""
    r = AC.radice(m)
    return [o for o in m.values() if o.parent == r and o.type == 'MESH' and not o.hide_render
            and not any(e in o.name for e in escludi)]


# ------------------------------------------------------------------------------------------- movimenti
def m_uovo(R, m, D):
    r = AC.radice(m)
    B = r.matrix_basis.copy()
    R.posa(r, lambda t: rot((0.3, 0.2, 1.0), 0.18 * t / D) @ B)


def m_uovo_embrionato(R, m, D):
    m_uovo(R, m, D)
    mir = m['Miracidio']
    B = mir.matrix_basis.copy()
    # si gira lentamente sul suo asse, avanti e indietro, e si sposta appena verso l'opercolo
    R.posa(mir, lambda t: Matrix.Translation((0.0, 2.0 * math.sin(TAU * t / 3.0), 0.0)) @ B @
           rot((0, 1, 0), 0.9 * math.sin(TAU * t / D)))
    for o in m.values():
        for mo in o.modifiers:
            if mo.name == 'istanze':
                gn.set_input(mo, 'Frequenza', 3.0)


def m_miracidio(R, m, D):
    r = AC.radice(m)
    L = float(136.0)
    corpo = oggetti_corpo(m)
    bend = []
    for o in corpo:
        mo = gn.add_wave(o, L / 2 + 2.0, L + 4.0, angle=0.0, wavelength=2 * (L + 4.0), phase=math.pi, envelope=1.0)
        o.modifiers.move(len(o.modifiers) - 1, 0)       # prima di ciglia e strato: si piegano i punti
        bend.append((o, mo))
        if 'istanze' in o.modifiers:
            gn.set_input(o.modifiers['istanze'], 'Frequenza', 3.0)

    def piega(t):
        return 0.55 * (AC.ramp(t, 0.30 * D, 0.45 * D) - AC.ramp(t, 0.55 * D, 0.75 * D))
    for o, mo in bend:
        R.ingresso(o, mo, 'Angolo', piega)
    # gira sul suo asse (un giro ogni 2 s) con l'asse che descrive un piccolo cono (nuoto a elica)
    R.posa(r, lambda t: rot((0, 0, 1), 0.10 * math.sin(TAU * t / 2.0)) @ rot((1, 0, 0), 0.10 * math.cos(TAU * t / 2.0))
           @ rot((0, 0, 1), -0.5 * piega(t)) @ rot((0, 1, 0), TAU * t / 2.0))


def _peristalsi(R, m, D, ampiezza, passo_frac, periodo, chiavi=None, L=None):
    r = AC.radice(m)
    if L is None:
        L = float(r.get('lunghezza_um', 300.0))
    obs = [o for o in oggetti_corpo(m) if not chiavi or any(k in o.name for k in chiavi)]
    for o in obs:
        mo = gn.add_deform(o, Peristalsi=ampiezza, Passo=passo_frac * L)
        R.ingresso(o, mo, 'Fase peristalsi', lambda t: TAU * t / periodo)
    return r


def m_sporocisti(R, m, D):
    r = _peristalsi(R, m, D, 0.035, 1.1, 4.0, chiavi=('parete',), L=300.0)
    B = r.matrix_basis.copy()
    R.posa(r, lambda t: rot((0, 0, 1), 0.06 * math.sin(TAU * t / D)) @ B)


def m_redia(R, m, D):
    r = _peristalsi(R, m, D, 0.045, 0.8, 3.0, chiavi=('redia · corpo',), L=2000.0)
    B = r.matrix_basis.copy()
    R.posa(r, lambda t: rot((0, 0, 1), 0.08 * math.sin(TAU * t / D)) @ B)


def m_cercaria(R, m, D, f=3.0):
    r = AC.radice(m)
    tail = float(r.get('lunghezza_coda_um', 980.0))
    for o in m.values():
        mo = o.modifiers.get('onda') if o.type == 'MESH' else None
        if mo is None:
            continue
        gn.set_input(mo, 'Velocità', TAU * f)
        gn.set_input(mo, 'Angolo', 2.0)
        gn.set_input(mo, "Lunghezza d'onda", 0.95 * tail)
        gn.set_input(mo, 'Inviluppo', 0.35)
    yb = float(r.get('base_coda_y', -132.0))
    perno = Vector((0.0, yb - 0.25 * tail, 0.0))          # circa il baricentro dell'animale con la coda

    def posa(t):
        # il corpo oscilla contro il battito della coda; l'animale si capovolge sul suo asse (un giro in 4 s)
        # e l'asse descrive un cono lento
        yaw = 0.22 * math.sin(TAU * f * t + 1.3)
        roll = TAU * t / 4.0
        prec = rot((1, 0, 0), 0.35 * math.sin(TAU * t / D)) @ rot((0, 0, 1), 0.25 * math.cos(TAU * t / D))
        return (Matrix.Translation(perno) @ prec @ rot((0, 1, 0), roll) @ rot((0, 0, 1), yaw) @
                Matrix.Translation(-perno))
    R.posa(r, posa)


def m_metacercaria(R, m, D):
    r = AC.radice(m)
    B = r.matrix_basis.copy()
    R.posa(r, lambda t: rot((0.2, 1.0, 0.3), 0.12 * t / D) @ B)


def m_giovane(R, m, D, T=1.5):
    r = AC.radice(m)
    L = float(r.get('lunghezza_um', 330.0))
    for o in oggetti_corpo(m):
        mo = gn.add_deform(o, Peristalsi=0.05, Passo=0.8 * L, **{'Inizio allungamento': 0.15 * L,
                                                                 'Raccordo': 0.3 * L})
        R.ingresso(o, mo, 'Fase peristalsi', lambda t: TAU * t / T)
        R.ingresso(o, mo, 'Allungamento', lambda t: 0.22 * math.sin(TAU * t / T - 0.7))
        ond = o.modifiers.get('onda')
        if ond is not None:
            gn.set_input(ond, "Lunghezza d'onda", 2.4 * L)
            gn.set_input(ond, 'Fase', math.pi)
            gn.set_input(ond, 'Inviluppo', 1.0)
            R.ingresso(o, ond, 'Angolo', lambda t: 0.55 * math.sin(TAU * t / (2 * T)))

    def posa(t):
        a = 1.0 + 0.30 * math.sin(TAU * t / T)               # allungamento (circa 1,9 volte fra min e max)
        k = 0.92
        S = Matrix.Diagonal((k / math.sqrt(a), k * a, k / math.sqrt(a), 1.0))
        return rot((0, 0, 1), -0.25 * math.sin(TAU * t / (2 * T))) @ S
    R.posa(r, posa)


def m_adulto(R, m, D):
    r = AC.radice(m)
    L = float(r.get('lunghezza_um', 22000.0))
    for o in oggetti_corpo(m):
        mo = gn.add_deform(o, Peristalsi=0.035, Passo=0.6 * L, Increspatura=0.014 * L, Onde=9.0,
                           Centro=-0.05 * L, Semilarghezza=0.2 * L,
                           **{'Inizio allungamento': 0.31 * L, 'Raccordo': 0.05 * L})
        R.ingresso(o, mo, 'Fase peristalsi', lambda t: TAU * t / 5.0)
        R.ingresso(o, mo, 'Fase increspatura', lambda t: TAU * t / 6.0)
        R.ingresso(o, mo, 'Allungamento', lambda t: 0.03 + 0.22 * math.sin(TAU * t / 5.0))
    B = r.matrix_basis.copy()
    R.posa(r, lambda t: rot((0, 0, 1), 0.05 * math.sin(TAU * t / D)) @ B)


# nome del file, titolo, modulo per le luci, movimento, giro della camera (radianti in tutta la clip)
STADI = [
    ('01_uovo', 'Uovo', 'uovo', m_uovo, 0.7),
    ('02_uovo_embrionato', 'Uovo embrionato', 'uovo', m_uovo_embrionato, 0.7),
    ('03_miracidio', 'Miracidio', 'miracidio', m_miracidio, 0.8),
    ('04_sporocisti', 'Sporocisti', 'sporocisti', m_sporocisti, 0.7),
    ('05_redia', 'Redia', 'redia', m_redia, 0.7),
    ('06_cercaria', 'Cercaria', 'cercaria', m_cercaria, 0.8),
    ('07_metacercaria', 'Metacercaria', 'metacercaria', m_metacercaria, 0.8),
    ('08_giovane', 'Giovane (NEJ)', 'giovane', m_giovane, 0.8),
    ('09_adulto', 'Adulto', 'adulto', m_adulto, 0.6),
]


def opzioni():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    o = {'solo': None, 'secondi': 6.0, 'res': (960, 540), 'campioni': 8, 'render': False, 'fotogrammi': None}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--solo':
            o['solo'] = set(argv[i + 1].split(','))
            i += 1
        elif a == '--secondi':
            o['secondi'] = float(argv[i + 1])
            i += 1
        elif a == '--res':
            w, h = argv[i + 1].split('x')
            o['res'] = (int(w), int(h))
            i += 1
        elif a == '--campioni':
            o['campioni'] = int(argv[i + 1])
            i += 1
        elif a == '--render':
            o['render'] = True
        elif a == '--fotogrammi':                     # solo alcuni fotogrammi, per prova: 1,30,60
            o['fotogrammi'] = [int(x) for x in argv[i + 1].split(',')]
            i += 1
        i += 1
    return o


def camera_in(target, dist, az, el):
    d = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    pos = Vector(target) + dist * d
    q = (-d).to_track_quat('-Z', 'Y')
    return Matrix.Translation(pos) @ q.to_matrix().to_4x4()


def prepara(nome, titolo, modulo, moto, giro, o):
    from importlib import import_module
    mod = import_module('fb.stadi.' + modulo)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable('cycles', default_set=True)
    prefs = bpy.context.preferences
    prefs.filepaths.save_version = 0
    sc = bpy.context.scene
    sc.name = titolo
    os.makedirs(os.path.join(QUI, 'clip'), exist_ok=True)
    path = os.path.join(QUI, 'clip', nome + '.blend')
    bpy.ops.wm.save_as_mainfile(filepath=path)
    rig.render_settings(sc, samples=o['campioni'], res=o['res'])
    rig.black_world(sc)
    sc.cycles.volume_bounces = 4
    sc.render.use_persistent_data = False
    sc.render.use_motion_blur = True             # le ciglia e la coda della cercaria nel video sono mosse
    sc.render.motion_blur_shutter = 0.5
    D = o['secondi']
    nf = int(round(D * FPS))
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, nf
    sc.render.image_settings.file_format = 'PNG'
    sc.render.filepath = '//%s/f_' % nome
    coll = bpy.data.collections.new(titolo)
    sc.collection.children.link(coll)
    m = AC.carica(nome, titolo, coll)
    AC.NF, AC.FPS = nf, FPS
    R = AC.Regia()
    moto(R, m, D)

    # inquadratura come nelle anteprime (vedi costruisci_modelli.STADI), misurata sul modello fermo
    az, el, size, target = [st for st in CM.STADI if st[0] == nome][0][4]
    bpy.context.view_layer.update()
    lo, hi = CM.riquadro(coll.all_objects)
    if target is None:
        target = tuple((lo + hi) * 0.5)
    if size is None:
        size = max(hi.x - lo.x, hi.y - lo.y, hi.z - lo.z) * 1.08
    luci = getattr(mod, 'LUCI', {})
    rigc = bpy.data.collections.new(titolo + ' · camera e luci')
    sc.collection.children.link(rigc)
    vfov = math.radians(24.0)
    hfov = 2 * math.atan(math.tan(vfov / 2) * o['res'][0] / o['res'][1])
    dist = (size / 0.62) / (2 * math.tan(hfov / 2))
    cam = rig.camera(sc, rigc, titolo + ' · camera', target, dist, az, el)
    rig.darkfield_lights(rigc, cam, back=luci.get('back', 4.0), front=luci.get('front', 0.35))
    R.posa(cam, lambda t: camera_in(target, dist, az + giro * t / D, el))
    R.scrivi()
    AC.tutto_lineare()
    bpy.ops.wm.save_as_mainfile(filepath=path, relative_remap=True)
    return sc, nf


def rendi(nome, sc, nf, o):
    out = os.path.join(QUI, 'clip', nome)
    os.makedirs(out, exist_ok=True)
    frames = o['fotogrammi'] or range(1, nf + 1)
    for f in frames:
        fp = os.path.join(out, 'f_%04d.png' % f)
        if os.path.exists(fp):
            continue
        t0 = time.time()
        sc.frame_set(f)
        sc.render.filepath = os.path.join(out, 'tmp_%04d.png' % f)
        bpy.ops.render.render(write_still=True, scene=sc.name)
        os.replace(sc.render.filepath, fp)
        print('FOTOGRAMMA %s %d %.1f s' % (nome, f, time.time() - t0), flush=True)


def main():
    o = opzioni()
    scelti = [st for st in STADI if not o['solo'] or any(s in st[0] for s in o['solo'])]
    if len(scelti) == 1:
        sc, nf = prepara(*scelti[0], o)
        if o['render']:
            rendi(scelti[0][0], sc, nf, o)
        return
    import subprocess
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    resto, i = [], 0
    while i < len(argv):
        if argv[i] == '--solo':
            i += 2
            continue
        resto.append(argv[i])
        i += 1
    for st in scelti:
        subprocess.run([sys.executable, os.path.abspath(__file__), '--', '--solo', st[0]] + resto, check=True)


if __name__ == '__main__':
    main()
