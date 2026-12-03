"""Locomozione di un trematode digeneo (modello: Fasciola hepatica), applicata a Clonorchis sinensis.

Cosa dice la letteratura (vedi LEGGIMI.md per i riferimenti):
- F. hepatica giovane si muove "per attacco e distacco alternati delle ventose, con una peristalsi
  vermiforme" (Bennett 1975); il ciclo locomotorio è un'azione stereotipata (Sukhdeo et al. 1988);
- i giovani si accorciano sul posto, avanzano, o restano fermi con solo i movimenti dell'intestino
  (saggio di motilità, PLoS NTD 2026);
- l'adulto in vitro ha un movimento ritmico: raffiche di contrazioni più forti alternate a periodi
  di minore attività (Holmes e Fairweather 1983);
- in altri digenei: marcia a due ancore con ventosa orale e acetabolo, "looping" (Schistosoma:
  Basch 1984; Zhang et al. 2019), onde peristaltiche retrograde lungo il corpo, e l'avantcorpo più
  mobile del corpo posteriore (Krupenko e Dobrovolskij 2018).
La letteratura trovata non dà durate né velocità per l'adulto: tempi e ampiezze qui sotto sono stime.

Ciclo (passo):
 1. allungamento: l'acetabolo (u = 0,2) tiene; l'avantcorpo si allunga e si assottiglia, si alza
    appena e sonda di lato;
 2. presa: la punta si abbassa, la ventosa orale si attacca; l'acetabolo si stacca;
 3. contrazione: la ventosa orale tiene; l'avantcorpo si accorcia e si allarga e tira avanti
    l'acetabolo; il corpo posteriore viene trascinato e un'onda peristaltica lo percorre all'indietro;
 4. l'acetabolo si riattacca, la ventosa orale si stacca.
I passi vengono a raffiche, con una pausa in cui il verme resta fermo e sonda appena.

Assi Blender: Z in alto; il verme a riposo è lungo +X (testa a +X). Unità: mm, secondi.
"""
import math
from forma import L0, W, T, prof_w, prof_t, smooth, clamp

NB = 48                        # ossa lungo il corpo
U_VS = 0.2                     # acetabolo (ventosa ventrale)
JA = round(U_VS * NB)          # nodo dell'acetabolo: origine del riferimento del corpo
U_OS = 0.025                   # ventosa orale
DUR = 20.0

# programma: (inizio, durata allungamento, presa, contrazione, rilascio, direzione di sondaggio in rad)
CYCLES = [
    (0.5, 2.1, 0.35, 1.3, 0.35, 0.22),
    (4.75, 1.9, 0.35, 1.25, 0.35, -0.18),
    (8.75, 2.2, 0.4, 1.35, 0.35, 0.08),
    # pausa ~13 - 15,6 s: fermo, sonda appena
    (15.6, 2.0, 0.35, 1.3, 0.35, -0.14),
    (19.7, 2.0, 0.35, 1.3, 0.35, 0.1),
]
E_MIN, E_MAX = 0.82, 1.5       # allungamento dell'avantcorpo (tra le due ventose)


def ease(x):
    x = clamp(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def state(t):
    """stato del ciclo al tempo t: allungamento avantcorpo E, presa g (0 acetabolo, 1 ventosa orale),
    sollevamento, sondaggio, direzione del corpo th0 e del collo yawF, onda di trascinamento"""
    th0 = 0.0                  # direzione del corpo (accumulata sui passi)
    g, lift, yawF, drag, probe = 0.0, 0.0, 0.0, -1.0, 0.0
    prev_end = None            # fine del ciclo precedente
    E_REST = 0.95

    def relaxed(tt):
        # tra un ciclo e l'altro l'avantcorpo torna lentamente alla lunghezza di riposo
        if prev_end is None:
            return E_REST
        return E_REST + (E_MIN - E_REST) * math.exp(-(tt - prev_end) / 0.9)

    E = relaxed(t)
    for (ts, te, ta, tc, tr, tgt) in CYCLES:
        tend = ts + te + ta + tc + tr
        if t < ts:
            E = relaxed(t)
            # pausa: il verme resta fermo e sonda appena con la punta
            a = 0.0 if prev_end is None else smooth(prev_end, prev_end + 0.8, t) * smooth(ts, ts - 0.8, t)
            probe = 0.45 * a * math.sin(2 * math.pi * (t - (prev_end or 0)) / 2.4)
            lift = 0.08 * a * (0.5 - 0.5 * math.cos(2 * math.pi * (t - (prev_end or 0)) / 2.4))
            break
        if t >= tend:
            th0 += tgt
            prev_end = tend
            E = relaxed(t)
            continue
        tau = t - ts
        E0 = relaxed(ts)
        if tau < te:                                   # 1. allungamento, l'acetabolo tiene
            f = ease(tau / te)
            E = E0 + (E_MAX - E0) * f
            yawF = tgt * f
            lift = 0.3 * math.sin(math.pi * min(tau / (te * 0.92), 1.0)) ** 0.8
            probe = math.sin(2 * math.pi * tau / 1.1) * (0.5 - 0.5 * math.cos(2 * math.pi * tau / te))
        elif tau < te + ta:                            # 2. presa della ventosa orale, l'acetabolo si stacca
            E, yawF, g = E_MAX, tgt, ease((tau - te) / ta)
        elif tau < te + ta + tc:                       # 3. contrazione: l'acetabolo viene tirato avanti
            f = ease((tau - te - ta) / tc)
            E = E_MAX + (E_MIN - E_MAX) * f
            g = 1.0
            th0 += tgt * f                             # il corpo si riallinea dietro al collo
            yawF = tgt * (1 - f)
            drag = (tau - te - ta) / tc
        else:                                          # 4. l'acetabolo si riattacca, la ventosa orale molla
            E, g = E_MIN, 1.0 - ease((tau - te - ta - tc) / tr)
            th0 += tgt
            drag = 1.0 + (tau - te - ta - tc) / tc
        break
    return {'E': E, 'g': g, 'lift': lift, 'yawF': yawF, 'th0': th0, 'drag': drag, 'probe': probe}


def bump(u, c, w):
    return math.exp(-((u - c) / w) ** 2)


def body_frame(t):
    """forma del corpo nel riferimento dell'acetabolo (origine all'acetabolo, direzione th0)"""
    s = state(t)
    uc = [(i + 0.5) / NB for i in range(NB)]
    dsr = L0 / NB
    st, kap, pit, rol = [], [], [], []
    for u in uc:
        fwd = smooth(U_VS + 0.03, U_VS - 0.03, u)            # 1 nell'avantcorpo, 0 dietro l'acetabolo
        x = 1.0 + (s['E'] - 1.0) * fwd
        # corpo posteriore: peristalsi vermiforme lenta e continua, retrograda (dalla testa alla coda)
        hind = 1 - fwd
        x += hind * 0.035 * math.sin(2 * math.pi * (1.6 * u - t / 3.2))
        # onda di trascinamento durante la contrazione: corre lungo il corpo posteriore
        if s['drag'] >= 0:
            c = U_VS + (1.05 - U_VS) * s['drag']
            x -= hind * 0.13 * bump(u, c, 0.07) * smooth(0.0, 0.15, s['drag']) * (1 - smooth(0.8, 1.6, s['drag']))
        st.append(x)
        # curvatura: il collo si orienta verso la direzione sondata, la punta sonda di lato
        k = s['yawF'] * bump(u, 0.12, 0.08) / (0.08 * math.sqrt(math.pi) * L0)
        k += 0.35 * s['probe'] * bump(u, 0.05, 0.05) / (0.05 * math.sqrt(math.pi) * L0)
        k += 0.01 * math.sin(2 * math.pi * (1.1 * u - t / 7.0)) * hind     # appena sinuoso
        kap.append(k)
        # inclinazione: solo l'avantcorpo si solleva mentre sonda
        p = s['lift'] * smooth(U_VS + 0.02, 0.06, u) + 0.12 * s['lift'] * smooth(0.08, 0.0, u)
        pit.append(p)
        rol.append(0.08 * math.sin(2 * math.pi * t / 5.3) * fwd)
    ja = JA
    P = [None] * (NB + 1)
    Tn = [None] * NB
    P[ja] = (0.0, 0.0, T * 0.95)

    def tdir(th, ph):
        return (math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th), math.sin(ph))

    th = 0.0
    for i in range(ja - 1, -1, -1):                     # verso la testa
        ds = dsr * st[i]
        th += kap[i] * dsr
        d = tdir(th, pit[i])
        Tn[i] = d
        P[i] = tuple(P[i + 1][c] + d[c] * ds for c in range(3))
    th = 0.0
    for i in range(ja, NB):                             # verso la coda
        ds = dsr * st[i]
        th -= kap[i] * dsr
        d = tdir(th, pit[i])
        Tn[i] = d
        P[i + 1] = tuple(P[i][c] - d[c] * ds for c in range(3))
    # rotazione del corpo (direzione accumulata)
    c0, s0 = math.cos(s['th0']), math.sin(s['th0'])
    rotz = lambda v: (c0 * v[0] - s0 * v[1], s0 * v[0] + c0 * v[1], v[2])
    P = [rotz(p) for p in P]
    Tn = [rotz(d) for d in Tn]
    return P, Tn, st, rol, s


def node_at(P, u):
    f = u * NB
    i = min(int(f), NB - 1)
    a = f - i
    return tuple(P[i][c] * (1 - a) + P[i + 1][c] * a for c in range(3))


# spostamento nel piano: il punto che fa presa resta fermo (tabella deterministica)
_DT = 1 / 240
_tab = None


def _offset_table():
    global _tab
    if _tab is not None:
        return _tab
    X = [0.0, 0.0]
    tab = [tuple(X)]
    Pa, _, _, _, sa = body_frame(0.0)
    n = int(math.ceil((DUR + 1.0) / _DT))
    for k in range(n):
        tb = (k + 1) * _DT
        Pb, _, _, _, sb = body_frame(tb)
        g = 0.5 * (sa['g'] + sb['g'])
        ga = [(1 - g) * Pa[JA][c] + g * node_at(Pa, U_OS)[c] for c in range(2)]
        gb = [(1 - g) * Pb[JA][c] + g * node_at(Pb, U_OS)[c] for c in range(2)]
        X = [X[0] - (gb[0] - ga[0]), X[1] - (gb[1] - ga[1])]
        tab.append(tuple(X))
        Pa, sa = Pb, sb
    _tab = tab
    return tab


def offset(t):
    tab = _offset_table()
    f = clamp(t / _DT, 0, len(tab) - 1.001)
    k = int(f)
    a = f - k
    return (tab[k][0] * (1 - a) + tab[k + 1][0] * a, tab[k][1] * (1 - a) + tab[k + 1][1] * a, 0.0)


def body(t):
    """posa del corpo: per ogni osso (0 = punta anteriore) testa, assi e scale"""
    P, Tn, st, rol, s = body_frame(t)
    o = offset(t)
    P = [(p[0] + o[0], p[1] + o[1], p[2]) for p in P]
    bones = []
    for i in range(NB):
        Tv = Tn[i]
        n0 = norm(cross(Tv, (0, 0, 1)))
        Xb = rotate(n0, Tv, rol[i])
        Zb = cross(Xb, Tv)
        sx = st[i] ** (-0.55 if st[i] > 1 else -0.8)   # allungato si assottiglia, accorciato si allarga
        sz = st[i] ** -0.35
        bones.append({'head': P[i + 1], 'X': Xb, 'Y': Tv, 'Z': Zb, 'sx': sx, 'sy': st[i], 'sz': sz})
    # festoni dei margini quando l'avantcorpo è accorciato
    s['ruf'] = 0.015 + 0.07 * clamp((1.0 - s['E']) / 0.18, 0.0, 1.0)
    s['rufph'] = 2 * math.pi * 0.2 * t
    return bones, s


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def norm(a):
    l = math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2) or 1.0
    return (a[0] / l, a[1] / l, a[2] / l)


def rotate(v, k, ang):
    """Rodrigues: ruota v attorno all'asse unitario k"""
    c, s = math.cos(ang), math.sin(ang)
    kv = cross(k, v)
    kd = k[0] * v[0] + k[1] * v[1] + k[2] * v[2]
    return tuple(v[i] * c + kv[i] * s + k[i] * kd * (1 - c) for i in range(3))
