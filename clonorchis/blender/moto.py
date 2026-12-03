"""Locomozione di Clonorchis sinensis ricalcata sui filmati di Fasciola hepatica adulta forniti come riferimento.

Misure fatte sul filmato "Movimento fasciola 2", prima scena (0-9 s, camera ferma: le particelle dello
sfondo restano immobili), presumendo che sia a velocità reale:
- la parte anteriore resta attaccata (si sposta di pochi pixel);
- il corpo dietro di essa si contrae verso la testa in modo quasi uniforme: ogni punto avanza in
  proporzione alla sua distanza dalla testa, con un accorciamento del 25-29%;
- la contrazione dura circa 4 s, lenta all'inizio, più rapida a metà, lenta alla fine;
- durante la contrazione il corpo ondeggia appena di lato (circa 4% della lunghezza) e i margini si increspano.
Il resto del passo non si vede nei filmati: la fase in cui il corpo si riallunga e la testa va avanti
mentre la parte posteriore resta ferma l'ho dedotta dalla letteratura (attacco alternato delle
ventose: Bennett 1975; raffiche di attività alternate a quiete: Holmes e Fairweather 1983).
Le durate di questa fase, la pausa e i gesti di sondaggio sono stime.

Ciclo:
 1. allungamento: la parte posteriore tiene; il corpo si riallunga e l'avantcorpo sonda, la testa avanza;
 2. la ventosa orale si attacca;
 3. contrazione (dal filmato): la testa tiene, il corpo si accorcia del 25% e la parte posteriore
    viene tirata avanti; il corpo si riallinea dietro al collo;
 4. la parte posteriore si riappoggia e tiene.

Assi Blender: Z in alto; il verme a riposo è lungo +X (testa a +X). Unità: mm, secondi.
"""
import math
from forma import L0, W, T, prof_w, prof_t, smooth, clamp

NB = 48                        # ossa lungo il corpo
U_VS = 0.2                     # acetabolo: origine del riferimento del corpo
JA = round(U_VS * NB)
U_OS = 0.03                    # presa anteriore (ventosa orale)
U_RA = 0.88                    # presa posteriore (corpo posteriore appoggiato)
DUR_PROG = 20.0               # durata del programma qui sotto (s)
# velocità di riproduzione: 1,25 = il programma scorre il 25% più veloce delle misure (contrazione
# di circa 3,4 s invece dei 4 s misurati), su richiesta: a velocità misurata sembrava lento
VEL = 1.25
DUR = DUR_PROG / VEL          # durata della clip (s)
D = math.pi / 180

# --- programma (tempo s, valore); tra le chiavi spline di Hermite, ferma sugli estremi ---
# I tempi della contrazione sono quelli della parte anteriore: la parte posteriore segue in ritardo
# (vedi tempo_locale), come nel filmato, dove il corpo trascinato finisce di avanzare per ultimo.
# accorciamento del corpo dietro l'avantcorpo (1 = riposo, 0,75 = contratto come nel filmato)
K_EB = [(0, 0.8), (0.8, 0.8), (3.8, 1.0), (4.3, 1.0), (8.5, 0.75), (10.2, 0.75), (13.2, 1.0),
        (14.7, 1.0), (18.9, 0.75), (20.0, 0.75)]
CONTR = [(4.3, 8.5), (14.7, 18.9)]   # finestre di contrazione (testa attaccata)
LAG, STRASC = 0.35, 0.8              # ritardo e rallentamento della coda rispetto alla parte anteriore (s)
# presa: 0 = parte posteriore, 1 = ventosa orale
K_G = [(0, 0), (3.8, 0), (4.3, 1), (9.7, 1), (10.2, 0), (14.2, 0), (14.7, 1), (20, 1)]
# allungamento dell'avantcorpo
K_EF = [(0, 1.0), (0.8, 1.0), (3.8, 1.1), (4.3, 1.1), (8.5, 1.0), (10.2, 1.0), (13.2, 1.1),
        (14.2, 1.06), (14.7, 1.06), (18.9, 0.98), (20, 0.98)]
# piega del collo (gradi) e direzione del corpo (gradi): durante la contrazione il corpo si riallinea
K_YAW = [(0, 0), (0.8, 0), (3.8, 8), (4.3, 8), (8.5, 0), (10.2, 0), (13.2, -7), (14.7, -7),
         (18.9, 0), (20, 0)]
K_TH0 = [(0, 0), (4.3, 0), (8.5, 8), (14.7, 8), (18.9, 1), (20, 1)]
# ondeggiamento laterale del corpo trascinato (rad)
K_SWAY = [(0, 0), (4.3, 0), (6.6, 0.09), (9.4, 0), (14.7, 0), (17.0, -0.08), (19.8, 0), (20, 0)]
# sollevamento dell'avantcorpo e cenno della punta (gradi), solo quando la testa è libera
K_LIFT = [(0, 0), (0.8, 0), (2.4, 8), (3.4, 6), (3.9, 0), (10.2, 0), (11.8, 9), (12.9, 5),
          (13.4, 1), (13.8, 4), (14.2, 0), (20, 0)]
K_NOD = [(0, 0), (0.8, 0), (2.6, -6), (3.9, 0), (10.2, 0), (12.0, -8), (13.4, 0), (13.8, -4),
         (14.2, 0), (20, 0)]
# ampiezza del sondaggio laterale della punta (gradi)
K_PROBE = [(0, 1), (0.8, 2), (2.2, 5), (3.5, 3), (3.9, 0), (10.2, 0), (11.2, 5), (12.8, 4),
           (13.6, 3), (14.1, 0), (20, 0)]


def tempo_locale(u, t):
    """durante la contrazione la parte posteriore parte un po' dopo e finisce più tardi (trascinata)"""
    x = clamp((u - 0.15) / 0.8, 0.0, 1.0)
    lag, stra = LAG * x, STRASC * x
    for cs, ce in CONTR:
        if cs <= t <= ce + lag + stra:
            return cs + max(t - cs - lag, 0.0) * (ce - cs) / (ce - cs + stra)
    return t


def curve(keys, t):
    n = len(keys)
    if t <= keys[0][0]:
        return keys[0][1]
    if t >= keys[-1][0]:
        return keys[-1][1]
    i = 0
    while keys[i + 1][0] < t:
        i += 1
    (t0, p0), (t1, p1) = keys[i], keys[i + 1]

    def tang(j):
        a = keys[max(j - 1, 0)]
        b = keys[min(j + 1, n - 1)]
        m = (b[1] - a[1]) / (b[0] - a[0])
        if 0 < j < n - 1 and (keys[j][1] - a[1]) * (b[1] - keys[j][1]) <= 0:
            m = 0.0                                   # ferma sugli estremi e sui tratti piani
        if j in (0, n - 1):
            m = 0.0
        return m

    h = t1 - t0
    s = (t - t0) / h
    m0, m1 = tang(i) * h, tang(i + 1) * h
    s2, s3 = s * s, s * s * s
    return (2 * s3 - 3 * s2 + 1) * p0 + (s3 - 2 * s2 + s) * m0 + (-2 * s3 + 3 * s2) * p1 + (s3 - s2) * m1


def state(t):
    g = clamp(curve(K_G, t), 0.0, 1.0)
    free = 1.0 - g                                    # la testa è libera solo se non fa presa
    jit = lambda a, *ps: a * sum(math.sin(2 * math.pi * t / p + k) for k, p in enumerate(ps)) / len(ps)
    probe_amp = curve(K_PROBE, t) * free
    # attività: quanto il corpo si sta accorciando o allungando in questo momento (0-1)
    att = clamp(abs(curve(K_EB, t + 0.25) - curve(K_EB, t - 0.25)) / 0.05
                + abs(curve(K_EF, t + 0.25) - curve(K_EF, t - 0.25)) / 0.03, 0.0, 1.0)
    return {
        'attivita': att,
        'g': g,
        'Eb': curve(K_EB, t),
        'Ef': curve(K_EF, t) + jit(0.01, 2.9, 4.1) * free,
        'yaw': (curve(K_YAW, t) + jit(1.2, 3.7, 5.3) * free) * D,
        'th0': curve(K_TH0, t) * D,
        'sway': curve(K_SWAY, t),
        'lift': max(curve(K_LIFT, t), 0.0) * D * free,
        'nod': curve(K_NOD, t) * D * free,
        'probe': probe_amp * D * math.sin(2 * math.pi * t / 1.6 + 0.6 * math.sin(2 * math.pi * t / 4.3)),
    }


def bump(u, c, w):
    return math.exp(-((u - c) / w) ** 2)


def body_frame(t):
    """forma del corpo con origine nell'acetabolo"""
    s = state(t)
    uc = [(i + 0.5) / NB for i in range(NB)]
    dsr = L0 / NB
    st, kap, pit, rol, hd = [], [], [], [], []
    for u in uc:
        fwd = smooth(U_VS + 0.05, U_VS - 0.03, u)            # 1 nell'avantcorpo
        wb = smooth(0.1, 0.2, u) * smooth(1.0, 0.8, u)      # parte che si contrae (come nel filmato)
        wf = smooth(0.22, 0.12, u)
        tl = tempo_locale(u, t)
        x = 1.0 + (curve(K_EB, tl) - 1.0) * wb + (s['Ef'] - 1.0) * wf
        x += (1 - fwd) * 0.012 * math.sin(2 * math.pi * (0.8 * u - t / 6.5))   # respiro appena percettibile
        # il tessuto non si accorcia in modo uniforme: bande di contrazione irregolari che scorrono
        x *= 1 + (0.018 + 0.02 * s['attivita']) * (
            0.6 * math.sin(2 * math.pi * (u / 0.29 - t / 3.7) + 0.8 * math.sin(2 * math.pi * t / 9.1))
            + 0.4 * math.sin(2 * math.pi * (u / 0.17 + t / 5.3) + 1.3))
        st.append(x)
        k = s['yaw'] * fwd * bump(u, 0.15, 0.07) / (0.07 * math.sqrt(math.pi) * L0 * 0.84)
        k += s['probe'] * bump(u, 0.05, 0.045) / (0.045 * math.sqrt(math.pi) * L0 * 0.75)
        # ondeggiamento laterale del corpo che si contrae: una S lungo il corpo posteriore
        k += s['sway'] * (1 - fwd) * math.sin(2 * math.pi * (u - U_VS) / (1 - U_VS)) * 2.2 / L0
        # corpo mai perfettamente dritto: una leggera curvatura che cambia lentamente
        k += (1 - fwd) * (0.012 + 0.01 * math.sin(2 * math.pi * t / 11.0)) * math.sin(math.pi * u) / L0 * 6
        kap.append(k)
        hd.append(curve(K_TH0, tl) * D)
        p = s['lift'] * smooth(U_VS + 0.06, U_VS - 0.06, u) + s['nod'] * smooth(0.12, 0.02, u)
        pit.append(p)
        rol.append(0.03 * math.sin(2 * math.pi * t / 7.3) * fwd)
    P = [None] * (NB + 1)
    Tn = [None] * NB
    P[JA] = (0.0, 0.0, T * 0.95)

    def tdir(th, ph):
        return (math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th), math.sin(ph))

    th = s['th0']
    for i in range(JA - 1, -1, -1):                     # verso la testa
        ds = dsr * st[i]
        th += kap[i] * dsr
        d = tdir(th, pit[i])
        Tn[i] = d
        P[i] = tuple(P[i + 1][c] + d[c] * ds for c in range(3))
    acc = 0.0
    for i in range(JA, NB):                             # verso la coda: si riallinea in ritardo
        ds = dsr * st[i]
        acc -= kap[i] * dsr
        d = tdir(hd[i] + acc, pit[i])
        Tn[i] = d
        P[i + 1] = tuple(P[i][c] - d[c] * ds for c in range(3))
    return P, Tn, st, rol, s


def node_at(P, u):
    f = u * NB
    i = min(int(f), NB - 1)
    a = f - i
    return tuple(P[i][c] * (1 - a) + P[i + 1][c] * a for c in range(3))


# spostamento nel piano: il punto che fa presa resta fermo (tabella deterministica)
_DT = 1 / 240
_tab = None


def _grip(P, g):
    a, b = node_at(P, U_RA), node_at(P, U_OS)
    return [(1 - g) * a[c] + g * b[c] for c in range(2)]


def _offset_table():
    global _tab
    if _tab is not None:
        return _tab
    X = [0.0, 0.0]
    tab = [tuple(X)]
    Pa, sa = body_frame(0.0)[0], state(0.0)
    for k in range(int(math.ceil((DUR_PROG + 1.0) / _DT))):
        tb = (k + 1) * _DT
        Pb, sb = body_frame(tb)[0], state(tb)
        g = 0.5 * (sa['g'] + sb['g'])
        ga, gb = _grip(Pa, g), _grip(Pb, g)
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
    """posa del corpo al tempo t della clip: per ogni osso (0 = punta anteriore) testa, assi e scale"""
    t = t * VEL                                        # tempo del programma
    P, Tn, st, rol, s = body_frame(t)
    o = offset(t)
    P = [(p[0] + o[0], p[1] + o[1], p[2]) for p in P]
    bones = []
    for i in range(NB):
        Tv = Tn[i]
        n0 = norm(cross(Tv, (0, 0, 1)))
        Xb = rotate(n0, Tv, rol[i])
        Zb = cross(Xb, Tv)
        sx = st[i] ** (-0.55 if st[i] > 1 else -0.6)   # allungato si assottiglia, accorciato si allarga
        sz = st[i] ** (-0.35 if st[i] > 1 else -0.4)
        bones.append({'head': P[i + 1], 'X': Xb, 'Y': Tv, 'Z': Zb, 'sx': sx, 'sy': st[i], 'sz': sz})
    # margini: increspature lente, più marcate quando il corpo è contratto
    s['ruf'] = 0.02 + 0.06 * clamp((1.0 - s['Eb']) / 0.25, 0.0, 1.0)
    s['rufph'] = 2 * math.pi * 0.08 * t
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
