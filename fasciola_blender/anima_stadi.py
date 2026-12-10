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
I periodi e le ampiezze sono letti a occhio sul video: sono stime. Nessun movimento è una sinusoide pura: ritmi
e ampiezze variano con un rumore liscio (funzione rumore), come in un animale vero.

Resa da microscopio (contro l'aspetto "da computer" di un render pulito):
  - profondità di campo sottile (funzione fuoco): a fuoco c'è una fascia dell'organismo, il piano di fuoco si
    sposta piano avanti e indietro come girando la vite micrometrica; l'apertura per stadio è APERTURA nel modulo;
  - particelle sospese nell'acqua (funzione detriti) a profondità diverse, sfocate, che derivano piano;
  - dopo il render, post_micro.py: morbidezza, alone, aberrazione cromatica, vignettatura, velatura e grana.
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


def rumore(seme, periodo):
    """Rumore liscio in [-1, 1] circa (valori a caso ogni `periodo` secondi, raccordati con Catmull-Rom): i
    movimenti degli animali veri non sono periodici, cambiano di ampiezza e di ritmo."""
    import random
    g = random.Random(seme)
    v = [g.uniform(-1.0, 1.0) for _ in range(256)]

    def f(t):
        x = t / periodo + 7.0
        i = int(math.floor(x))
        u = x - i
        p0, p1, p2, p3 = (v[(i + k) % 256] for k in (-1, 0, 1, 2))
        return 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u +
                      (3 * p1 - p0 - 3 * p2 + p3) * u ** 3)
    return f


def integrale(f, D, passo=1.0 / 240):
    """Primitiva numerica di f su [0, D + 1] (per una frequenza che varia: la fase è l'integrale)."""
    n = int((D + 1.0) / passo) + 2
    acc = [0.0]
    for i in range(1, n):
        a, b = (i - 1) * passo, i * passo
        acc.append(acc[-1] + 0.5 * (f(a) + f(b)) * passo)

    def F(t):
        x = min(max(t / passo, 0.0), n - 1.001)
        i = int(x)
        return acc[i] + (acc[i + 1] - acc[i]) * (x - i)
    return F


def oggetti_corpo(m, escludi=('forma',)):
    """Oggetti del modello da deformare insieme: mesh e nuvole di punti figli diretti della radice."""
    r = AC.radice(m)
    return [o for o in m.values() if o.parent == r and o.type == 'MESH' and not o.hide_render
            and not any(e in o.name for e in escludi)]


# ------------------------------------------------------------------------------------------- movimenti
# Nessun movimento è una sinusoide pura: ritmi e ampiezze cambiano col rumore liscio (vedi rumore), perché un
# animale vero non ripete mai due volte lo stesso gesto.
def deriva(seme, ampiezza, periodo=2.5):
    """Piccolo spostamento lento e irregolare (l'acqua non è mai ferma, l'animale si aggiusta)."""
    rx, ry, rz = rumore(seme, periodo), rumore(seme + 1, periodo), rumore(seme + 2, periodo)
    return lambda t: Matrix.Translation(ampiezza * Vector((rx(t), ry(t), 0.5 * rz(t))))


def capriola(seme, ampiezza, periodo=2.0):
    """Rotazione lenta e irregolare attorno a due assi."""
    a, b = rumore(seme, periodo), rumore(seme + 7, periodo * 1.3)
    return lambda t: rot((1, 0, 0), ampiezza * a(t)) @ rot((0, 0, 1), ampiezza * b(t))


def m_uovo(R, m, D):
    r = AC.radice(m)
    B = r.matrix_basis.copy()
    c, d = capriola(3, 0.10, 2.5), deriva(4, 1.5)
    R.posa(r, lambda t: d(t) @ c(t) @ rot((0.3, 0.2, 1.0), 0.15 * t / D) @ B)


def m_uovo_embrionato(R, m, D):
    m_uovo(R, m, D)
    mir = m['Miracidio']
    B = mir.matrix_basis.copy()
    # il miracidio formato si gira dentro il guscio, a scatti, e preme verso l'opercolo
    giro = rumore(21, 0.9)
    spinta = rumore(22, 0.7)
    R.posa(mir, lambda t: Matrix.Translation((0.0, 2.5 * spinta(t), 0.0)) @ B @ rot((0, 1, 0), 1.1 * giro(t)))
    for o in m.values():
        for mo in o.modifiers:
            if mo.name == 'istanze':
                gn.set_input(mo, 'Frequenza', 12.0)      # le ciglia battono veloci: col mosso diventano un velo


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
            gn.set_input(o.modifiers['istanze'], 'Frequenza', 15.0)
    nb = rumore(31, 0.6)

    def piega(t):
        # due svolte, di ampiezza diversa, più un fremito continuo
        return (0.55 * (AC.ramp(t, 0.22 * D, 0.34 * D) - AC.ramp(t, 0.42 * D, 0.55 * D)) -
                0.35 * (AC.ramp(t, 0.66 * D, 0.74 * D) - AC.ramp(t, 0.8 * D, 0.92 * D)) + 0.07 * nb(t))
    for o, mo in bend:
        R.ingresso(o, mo, 'Angolo', piega)
    # gira sul suo asse a velocità che cambia, con l'asse che descrive un cono irregolare (nuoto a elica)
    ns = rumore(32, 0.8)
    spin = integrale(lambda t: TAU / 2.0 * (1.0 + 0.35 * ns(t)), D)
    c = capriola(33, 0.14, 0.7)
    R.posa(r, lambda t: c(t) @ rot((0, 0, 1), -0.5 * piega(t)) @ rot((0, 1, 0), spin(t)))


def _peristalsi(R, m, D, ampiezza, passo_frac, periodo, L, seme, chiavi=None):
    obs = [o for o in oggetti_corpo(m) if not chiavi or any(k in o.name for k in chiavi)]
    nf = rumore(seme, periodo * 0.6)
    fase = integrale(lambda t: TAU / periodo * (1.0 + 0.3 * nf(t)), D)
    na = rumore(seme + 1, periodo * 0.8)
    for o in obs:
        mo = gn.add_deform(o, Peristalsi=ampiezza, Passo=passo_frac * L)
        R.ingresso(o, mo, 'Fase peristalsi', fase)
        R.ingresso(o, mo, 'Peristalsi', lambda t: ampiezza * (1.0 + 0.35 * na(t)))
    return obs


def _piega_lenta(R, obs, L, ampiezza, periodo, seme):
    """Il sacco si incurva piano da una parte e dall'altra (onda lunga su tutto il corpo)."""
    nb = rumore(seme, periodo)
    for o in obs:
        mo = gn.add_wave(o, L / 2, L, angle=0.0, wavelength=2.2 * L, phase=math.pi, envelope=1.0)
        R.ingresso(o, mo, 'Angolo', lambda t: ampiezza * nb(t))


def m_sporocisti(R, m, D):
    r = AC.radice(m)
    obs = _peristalsi(R, m, D, 0.07, 1.0, 3.0, 300.0, 41)
    _piega_lenta(R, obs, 300.0, 0.18, 1.8, 43)
    B = r.matrix_basis.copy()
    c, d = capriola(44, 0.06, 2.2), deriva(45, 4.0)
    R.posa(r, lambda t: d(t) @ c(t) @ B)


def m_redia(R, m, D):
    r = AC.radice(m)
    # niente piega del corpo: le cercarie mature sono oggetti a sé e ne uscirebbero
    obs = _peristalsi(R, m, D, 0.05, 0.7, 2.2, 2000.0, 51)
    # le cercarie mature dentro la redia si muovono appena
    for o in m.values():
        mo = o.modifiers.get('onda') if o.type == 'MESH' and o not in obs else None
        if mo is not None:
            gn.set_input(mo, 'Velocità', TAU * 0.9)
    B = r.matrix_basis.copy()
    c, d = capriola(54, 0.05, 2.0), deriva(55, 25.0)
    R.posa(r, lambda t: d(t) @ c(t) @ B)


def m_cercaria(R, m, D, f0=4.0):
    r = AC.radice(m)
    tail = float(r.get('lunghezza_coda_um', 980.0))
    # nel video (2:16–2:25) la coda batte a scatti, con onde ampie che a volte arrotolano la punta; il battito
    # accelera e rallenta e non è simmetrico (la cercaria cambia direzione di continuo)
    nf, na, nc = rumore(61, 0.5), rumore(62, 0.7), rumore(63, 0.9)
    fase = integrale(lambda t: TAU * f0 * (1.0 + 0.3 * nf(t)), D)
    for o in m.values():
        mo = o.modifiers.get('onda') if o.type == 'MESH' else None
        if mo is None:
            continue
        gn.set_input(mo, 'Velocità', 0.0)
        gn.set_input(mo, "Lunghezza d'onda", 0.8 * tail)
        gn.set_input(mo, 'Inviluppo', 0.5)
        R.ingresso(o, mo, 'Fase', lambda t: 1.3 + fase(t))
        R.ingresso(o, mo, 'Angolo', lambda t: 2.3 + 0.5 * na(t))
        R.ingresso(o, mo, 'Ricciolo', lambda t: 0.6 * nc(t))
    yb = float(r.get('base_coda_y', -132.0))
    perno = Vector((0.0, yb - 0.25 * tail, 0.0))          # circa il baricentro dell'animale con la coda
    ncap = rumore(64, 0.9)
    p1, p2 = rumore(65, 1.1), rumore(66, 1.4)
    sx, sy = rumore(67, 0.9), rumore(68, 0.9)

    def posa(t):
        # il corpo rincula contro ogni colpo di coda; l'animale rolla avanti e indietro (il piano del battito resta
        # quasi sempre vicino al piano di fuoco, come nel video, dove chi filma la segue) e il suo asse vaga;
        # a ogni colpo si sposta un poco
        yaw = 0.5 * (1.0 + 0.3 * na(t)) * math.sin(fase(t) + 1.3)
        prec = rot((1, 0, 0), 0.25 * p1(t)) @ rot((0, 0, 1), 0.6 * p2(t))
        roll = 0.55 * ncap(t)
        spost = Matrix.Translation(0.025 * tail * Vector((sx(t) + 0.3 * math.sin(fase(t)), sy(t), 0.0)))
        return (spost @ Matrix.Translation(perno) @ prec @ rot((0, 1, 0), roll) @ rot((0, 0, 1), yaw) @
                Matrix.Translation(-perno))
    R.posa(r, posa)


def m_metacercaria(R, m, D):
    r = AC.radice(m)
    B = r.matrix_basis.copy()
    c, d = capriola(71, 0.08, 2.5), deriva(72, 3.0)
    R.posa(r, lambda t: d(t) @ c(t) @ rot((0.2, 1.0, 0.3), 0.12 * t / D) @ B)


def m_giovane(R, m, D, T=1.5):
    r = AC.radice(m)
    L = float(r.get('lunghezza_um', 330.0))
    nT, nA, nB, nC = rumore(81, 1.1), rumore(82, 0.9), rumore(83, 0.7), rumore(84, 1.3)
    fase = integrale(lambda t: TAU / T * (1.0 + 0.3 * nT(t)), D)
    amp = lambda t: 1.0 + 0.3 * nA(t)
    for o in oggetti_corpo(m):
        mo = gn.add_deform(o, Peristalsi=0.05, Passo=0.8 * L, **{'Inizio allungamento': 0.15 * L,
                                                                 'Raccordo': 0.3 * L})
        R.ingresso(o, mo, 'Fase peristalsi', fase)
        R.ingresso(o, mo, 'Allungamento', lambda t: 0.22 * amp(t) * math.sin(fase(t) - 0.7))
        ond = o.modifiers.get('onda')
        if ond is not None:
            gn.set_input(ond, "Lunghezza d'onda", 2.4 * L)
            gn.set_input(ond, 'Fase', math.pi)
            gn.set_input(ond, 'Inviluppo', 1.0)
            # la testa sonda: si piega da una parte e dall'altra senza ritmo fisso
            R.ingresso(o, ond, 'Angolo', lambda t: 0.5 * nB(t) + 0.15 * math.sin(0.5 * fase(t)))
    d = deriva(85, 0.05 * L)

    def posa(t):
        a = 1.0 + 0.28 * amp(t) * math.sin(fase(t))          # allungamento (fino a circa 2 volte fra min e max)
        k = 0.92
        S = Matrix.Diagonal((k / math.sqrt(a), k * a, k / math.sqrt(a), 1.0))
        return d(t) @ rot((0, 0, 1), -0.3 * nB(t)) @ rot((0, 1, 0), 0.25 * nC(t)) @ S
    R.posa(r, posa)


def m_adulto(R, m, D):
    r = AC.radice(m)
    L = float(r.get('lunghezza_um', 22000.0))
    n1, n2 = rumore(91, 2.0), rumore(92, 2.0)
    fc = integrale(lambda t: TAU / 5.0 * (1.0 + 0.3 * n1(t)), D)
    fi = integrale(lambda t: TAU / 4.0 * (1.0 + 0.3 * n2(t)), D)
    nb = rumore(93, 1.8)
    for o in oggetti_corpo(m):
        # onde larghe e lente lungo il margine (poche, non una increspatura fitta), cono che si allunga e si ritira
        mo = gn.add_deform(o, Peristalsi=0.03, Passo=0.7 * L, Increspatura=0.007 * L, Onde=5.0,
                           Centro=-0.05 * L, Semilarghezza=0.26 * L,
                           **{'Inizio allungamento': 0.31 * L, 'Raccordo': 0.05 * L})
        R.ingresso(o, mo, 'Fase peristalsi', fc)
        R.ingresso(o, mo, 'Fase increspatura', fi)
        R.ingresso(o, mo, 'Allungamento', lambda t: 0.04 + 0.2 * math.sin(fc(t)))
        # la parte posteriore si incurva piano da un lato e dall'altro
        ond = gn.add_wave(o, 0.15 * L, 0.7 * L, angle=0.0, wavelength=2.6 * L, phase=math.pi, envelope=1.0)
        if len(o.modifiers) > 2:
            o.modifiers.move(len(o.modifiers) - 1, 1)    # dopo le contrazioni, prima delle istanze (spine)
        R.ingresso(o, ond, 'Angolo', lambda t: 0.12 * nb(t))
    B = r.matrix_basis.copy()
    c, d = capriola(94, 0.03, 3.0), deriva(95, 0.01 * L, 3.0)
    R.posa(r, lambda t: d(t) @ c(t) @ rot((0, 0, 1), 0.05 * nb(t)) @ B)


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


def fuoco(sc, cam, dist, size, D, nf, frac=0.13, respiro=0.06, seme=5):
    """Profondità di campo da microscopio: a fuoco c'è solo una fascia dell'organismo, il resto si sfoca; il
    piano di fuoco si sposta piano avanti e indietro, come quando si gira la vite micrometrica.
    frac: raggio dell'apertura in frazioni della dimensione dell'oggetto. Cycles calcola il raggio dell'apertura
    come obiettivo / (2 · f), con l'obiettivo in metri ma il risultato in unità della scena, senza tenere conto
    della scala delle unità (provato: con la scala applicata la sfocatura non si vede): qui 1 unità = 1 µm, quindi
    il numero f che ne esce è minuscolo."""
    cd = cam.data
    cd.dof.use_dof = True
    raggio_um = frac * size
    obiettivo_m = cd.lens * 1e-3
    cd.dof.aperture_fstop = obiettivo_m / (2.0 * raggio_um)
    print('APERTURA f/%g, raggio %.1f um' % (cd.dof.aperture_fstop, raggio_um), flush=True)
    cd.dof.aperture_blades = 0
    r = rumore(seme, 1.7)
    for f in range(1, nf + 1):
        t = (f - 1) / FPS
        cd.dof.focus_distance = dist + respiro * size * r(t)
        cd.dof.keyframe_insert('focus_distance', frame=f)


def materiale_detrito(nome='detrito'):
    import bpy as _b
    m = _b.data.materials.get(nome)
    if m is not None:
        return m
    m = _b.data.materials.new(nome)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    tl = nt.nodes.new('ShaderNodeBsdfTranslucent')
    tl.inputs['Color'].default_value = (0.85, 0.82, 0.74, 1)
    df = nt.nodes.new('ShaderNodeBsdfDiffuse')
    df.inputs['Color'].default_value = (0.7, 0.66, 0.58, 1)
    mx = nt.nodes.new('ShaderNodeMixShader')
    mx.inputs['Fac'].default_value = 0.35
    nt.links.new(tl.outputs['BSDF'], mx.inputs[1])
    nt.links.new(df.outputs['BSDF'], mx.inputs[2])
    nt.links.new(mx.outputs['Shader'], out.inputs['Surface'])
    return m


def detriti(R, coll, lo, hi, size, D, n=45, seme=11):
    """Particelle sospese nell'acqua (detriti, batteri, granuli): piccole, irregolari, a profondità diverse, così
    la profondità di campo le sfoca e la camera che gira le fa scorrere a velocità diverse. Derivano piano."""
    import random
    import numpy as np
    from fb import core
    g = random.Random(seme)
    c = (Vector(lo) + Vector(hi)) * 0.5
    semi = (Vector(hi) - Vector(lo)) * 0.5
    m = materiale_detrito()
    rng = np.random.default_rng(seme)
    fatti = 0
    while fatti < n:
        p = Vector((g.uniform(-1, 1), g.uniform(-1, 1), g.uniform(-1, 1))) * (1.25 * size)
        q = Vector((p.x / max(semi.x * 1.3, 1e-6), p.y / max(semi.y * 1.3, 1e-6), p.z / max(semi.z * 1.3 + 0.1 * size, 1e-6)))
        if q.length < 1.0:
            continue
        rad = size * (0.0025 + 0.010 * g.random() ** 3)
        V, F = core.uv_ellipsoid((0, 0, 0), (rad * g.uniform(0.6, 1.4), rad * g.uniform(0.6, 1.4), rad * g.uniform(0.5, 1.0)),
                                 nu=10, nv=12)
        V = np.asarray(V) * (1.0 + 0.08 * rng.normal(size=(len(V), 1)))
        ob = core.mesh_object('detrito %02d' % fatti, V, F, coll, material=m)
        base = c + p
        rx, ry, rz = rumore(seme * 31 + fatti, 2.5), rumore(seme * 37 + fatti, 2.5), rumore(seme * 41 + fatti, 2.5)
        deriva = 0.03 * size
        ang = g.uniform(0, 6.28)
        R.posa(ob, lambda t, b=base, rx=rx, ry=ry, rz=rz, a=ang: Matrix.Translation(
            b + deriva * Vector((rx(t), ry(t), rz(t)))) @ rot((0.3, 1, 0.2), a + 0.4 * t))
        fatti += 1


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
    if 'radente' in luci:                         # luce radente (gradi attorno a X e Y della camera, energia)
        rig.luce_radente(rigc, cam, *luci['radente'])
    R.posa(cam, lambda t: camera_in(target, dist, az + giro * t / D, el))
    if o.get('micro', True):
        detriti(R, rigc, lo, hi, size, D, seme=11 + len(nome))
    R.scrivi()
    if o.get('micro', True):
        fuoco(sc, cam, dist, size, D, nf, frac=getattr(mod, 'APERTURA', 0.13))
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
