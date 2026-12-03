"""Movimento di Clonorchis sinensis ricalcato sui filmati di Fasciola hepatica adulta forniti come riferimento.

Cosa si vede e si misura nei filmati (presumendo che siano a velocità reale):
- il verme resta ancorato e non avanza: il corpo è quasi fermo (area che varia di pochi punti
  percentuali in 6 s, punta che si sposta dell'1% della lunghezza nelle riprese intere);
- si muove la parte anteriore (il cono cefalico in Fasciola; in Clonorchis l'avantcorpo davanti
  all'acetabolo): si piega lentamente di lato (circa 15-30 gradi, 5-10 gradi al secondo), si allunga
  e si accorcia di circa un quarto, a tratti si solleva dal piano e sonda, poi si riabbassa;
- fasi di attività alternate a fasi quasi immobili;
- le spalle e i margini si gonfiano e si increspano lentamente.
Questo concorda con la letteratura (attività a raffiche alternate a quiete: Holmes e Fairweather 1983;
avantcorpo più mobile del resto: Krupenko e Dobrovolskij 2018).
La sequenza dei movimenti e le ampiezze sono scelte da me entro i valori misurati.

Assi Blender: Z in alto; il verme a riposo è lungo +X (testa a +X). Unità: mm, secondi.
"""
import math
from forma import L0, W, T, prof_w, prof_t, smooth, clamp

NB = 48                        # ossa lungo il corpo
U_VS = 0.2                     # acetabolo (ventosa ventrale): punto di ancoraggio
JA = round(U_VS * NB)          # nodo dell'acetabolo: origine del riferimento del corpo
DUR = 20.0
D = math.pi / 180

# chiavi (tempo s, valore). Tra le chiavi: spline di Hermite con tangenti alle differenze centrali.
# piega laterale dell'avantcorpo (gradi, + = verso sinistra guardando dalla coda)
K_YAW = [(0, 0), (2.4, -3), (4.2, 9), (5.6, 16), (6.8, 18), (8.6, -8), (9.6, -10),
         (11.2, -5), (12.6, 1), (14.0, 0), (15.8, -2), (17.6, -19), (18.8, -21), (20.0, -15)]
# sollevamento dell'avantcorpo dal piano (gradi)
K_LIFT = [(0, 0), (2.6, 0), (4.6, 5), (6.6, 7), (8.4, 1), (9.2, 2), (10.4, 24), (11.4, 30),
          (12.2, 18), (13.2, 0), (16.2, 0), (17.6, 6), (19.0, 4), (20.0, 2)]
# cenno della punta (gradi, - = punta verso il basso)
K_NOD = [(0, 0), (4.0, 0), (5.6, -6), (7.0, 2), (9.4, 0), (10.8, -14), (11.6, -22),
         (12.4, -10), (13.2, 0), (17.0, 0), (18.4, -8), (20.0, -4)]
# allungamento dell'avantcorpo (1 = riposo)
K_EXT = [(0, 1.0), (2.4, 1.0), (4.4, 1.12), (6.4, 1.2), (8.6, 0.97), (9.4, 0.96), (10.8, 1.26),
         (11.6, 1.3), (12.6, 1.05), (13.4, 0.86), (14.6, 0.88), (16.2, 0.98), (18.2, 1.22),
         (20.0, 1.15)]
# ampiezza del sondaggio laterale della punta (gradi)
K_PROBE = [(0, 0), (3.0, 0), (5.0, 5), (6.8, 6), (8.4, 2), (10.2, 4), (11.6, 7), (13.0, 1),
           (16.6, 1), (18.0, 6), (20.0, 4)]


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
        # niente rimbalzi sulle chiavi che sono massimi o minimi locali
        if 0 < j < n - 1 and (keys[j][1] - a[1]) * (b[1] - keys[j][1]) <= 0:
            m = 0.0
        return m

    h = t1 - t0
    s = (t - t0) / h
    m0, m1 = tang(i) * h, tang(i + 1) * h
    s2, s3 = s * s, s * s * s
    return (2 * s3 - 3 * s2 + 1) * p0 + (s3 - 2 * s2 + s) * m0 + (-2 * s3 + 3 * s2) * p1 + (s3 - s2) * m1


def state(t):
    # piccole variazioni irregolari sovrapposte (somma di seni non commensurabili)
    jit = lambda a, *ps: a * sum(math.sin(2 * math.pi * t / p + k) for k, p in enumerate(ps)) / len(ps)
    probe_amp = curve(K_PROBE, t)
    return {
        'yaw': (curve(K_YAW, t) + jit(1.5, 3.7, 5.3)) * D,
        'lift': max(curve(K_LIFT, t), 0.0) * D,
        'nod': curve(K_NOD, t) * D,
        'E': curve(K_EXT, t) + jit(0.015, 2.9, 4.1),
        'probe': probe_amp * D * math.sin(2 * math.pi * t / 1.6 + 0.6 * math.sin(2 * math.pi * t / 4.3)),
    }


def bump(u, c, w):
    return math.exp(-((u - c) / w) ** 2)


def body_frame(t):
    """forma del corpo con origine nell'acetabolo, che resta fermo"""
    s = state(t)
    uc = [(i + 0.5) / NB for i in range(NB)]
    dsr = L0 / NB
    st, kap, pit, rol = [], [], [], []
    for u in uc:
        fwd = smooth(U_VS + 0.05, U_VS - 0.03, u)            # 1 nell'avantcorpo, 0 dietro l'acetabolo
        hind = 1 - fwd
        x = 1.0 + (s['E'] - 1.0) * fwd
        # corpo posteriore: respiro lento e appena percettibile (pochi punti percentuali)
        x += hind * 0.02 * math.sin(2 * math.pi * (0.8 * u - t / 6.5))
        st.append(x)
        # piega laterale alla base dell'avantcorpo + sondaggio della punta
        k = s['yaw'] * fwd * bump(u, 0.15, 0.07) / (0.07 * math.sqrt(math.pi) * L0 * 0.84)
        k += s['probe'] * bump(u, 0.05, 0.045) / (0.045 * math.sqrt(math.pi) * L0 * 0.75)
        k += 0.006 * math.sin(2 * math.pi * (1.1 * u - t / 9.0)) * hind     # corpo appena sinuoso
        kap.append(k)
        # sollevamento: l'avantcorpo si alza dalla base, la punta può fare un cenno in giù
        p = s['lift'] * smooth(U_VS + 0.06, U_VS - 0.06, u) + s['nod'] * smooth(0.12, 0.02, u)
        pit.append(p)
        rol.append(0.04 * math.sin(2 * math.pi * t / 7.3) * fwd)
    P = [None] * (NB + 1)
    Tn = [None] * NB
    P[JA] = (0.0, 0.0, T * 0.95)

    def tdir(th, ph):
        return (math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th), math.sin(ph))

    th = 0.0
    for i in range(JA - 1, -1, -1):                     # verso la testa
        ds = dsr * st[i]
        th += kap[i] * dsr
        d = tdir(th, pit[i])
        Tn[i] = d
        P[i] = tuple(P[i + 1][c] + d[c] * ds for c in range(3))
    th = 0.0
    for i in range(JA, NB):                             # verso la coda
        ds = dsr * st[i]
        th -= kap[i] * dsr
        d = tdir(th, pit[i])
        Tn[i] = d
        P[i + 1] = tuple(P[i][c] - d[c] * ds for c in range(3))
    return P, Tn, st, rol, s


def body(t):
    """posa del corpo: per ogni osso (0 = punta anteriore) testa, assi e scale"""
    P, Tn, st, rol, s = body_frame(t)
    bones = []
    for i in range(NB):
        Tv = Tn[i]
        n0 = norm(cross(Tv, (0, 0, 1)))
        Xb = rotate(n0, Tv, rol[i])
        Zb = cross(Xb, Tv)
        sx = st[i] ** (-0.55 if st[i] > 1 else -0.8)   # allungato si assottiglia, accorciato si allarga
        sz = st[i] ** -0.35
        bones.append({'head': P[i + 1], 'X': Xb, 'Y': Tv, 'Z': Zb, 'sx': sx, 'sy': st[i], 'sz': sz})
    # margini: increspature lente, più marcate quando l'avantcorpo si accorcia
    s['ruf'] = 0.02 + 0.06 * clamp((1.0 - s['E']) / 0.12, 0.0, 1.0)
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
