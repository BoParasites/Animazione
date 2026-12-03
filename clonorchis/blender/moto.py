"""Movimento di Clonorchis sinensis ricavato dal video endoscopico di riferimento.

Cosa si vede nel video (0-9 s, l'unico tratto in cui il verme è inquadrato):
- il verme non si sposta: la parte posteriore resta appoggiata alla parete;
- l'avantcorpo si allunga in un "collo" lungo e stretto, poi si accorcia e si allarga (in ~1,5 s);
- l'avantcorpo ondeggia lentamente a destra e sinistra, si piega a S e si torce, mostrando il margine;
- lungo i margini scorrono lentamente dei lobi (rigonfiamenti locali), diversi sui due lati;
- quando è accorciato i margini fanno festoni (come nell'immagine endoscopica).
Velocità e ampiezze sono stimate a occhio dal video: non sono misure.

Tutto è funzione del tempo (s). Assi Blender: Z in alto; il verme a riposo è lungo +X (testa a +X).
"""
import math
from forma import L0, W, T, prof_w, prof_t, smooth, clamp

NB = 48                       # ossa lungo il corpo
U_ANCHOR = 0.72               # punto che resta fermo (corpo posteriore appoggiato)


def knots(t, ks):
    """interpolazione liscia (coseno) tra nodi (tempo, valore)"""
    if t <= ks[0][0]:
        return ks[0][1]
    for (t0, v0), (t1, v1) in zip(ks[:-1], ks[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            f = 0.5 - 0.5 * math.cos(math.pi * f)
            return v0 + (v1 - v0) * f
    return ks[-1][1]


def wav(t, terms):
    return sum(a * math.sin(2 * math.pi * t / p + ph) for a, p, ph in terms)


# allungamento dell'avantcorpo: estensione lenta (~2,5 s), contrazione rapida (~1,4 s), pause irregolari
EXT = [(0.0, 1.38), (1.1, 1.45), (2.5, 0.80), (4.3, 0.76), (6.9, 1.48), (8.1, 1.52), (9.4, 0.84),
       (11.0, 0.78), (13.5, 1.55), (14.5, 1.50), (15.9, 0.80), (17.6, 0.77), (20.0, 1.36), (21.0, 1.40)]


def signals(t):
    E = knots(t, EXT)
    ext01 = clamp((E - 0.8) / 0.7, 0.0, 1.0)          # 0 accorciato, 1 allungato
    s = {}
    s['E'] = E
    # sollevamento dell'avantcorpo: si alza quando è allungato e sonda
    s['lift'] = 0.10 + 0.55 * ext01 + 0.08 * wav(t, [(1, 6.3, 0.4)])
    # cenno della testa
    s['nod'] = (0.12 + 0.2 * ext01) * wav(t, [(1, 2.3, 1.1), (0.45, 1.37, 0.2)])
    # spazzata laterale lenta dell'avantcorpo (rad)
    s['sweep'] = 0.6 * wav(t, [(1, 9.5, 0.3), (0.45, 5.1, 2.0)])
    # flessione a S
    s['sbend'] = 0.6 * wav(t, [(1, 6.6, 1.7), (0.35, 3.7, 0.5)])
    # punta che sonda di lato
    s['tip'] = (0.2 + 0.35 * ext01) * wav(t, [(1, 1.9, 0.0), (0.5, 1.13, 2.3)])
    # torsione dell'avantcorpo attorno al proprio asse
    # (positiva = l'avantcorpo mostra la faccia alla camera; di taglio solo di passaggio)
    s['twist'] = 0.3 + 0.35 * wav(t, [(1, 7.7, 2.4), (0.3, 3.1, 0.9)])
    # festoni dei margini: più marcati da accorciato
    s['ruf'] = 0.02 + 0.09 * (1 - ext01)
    s['rufph'] = 2 * math.pi * 0.22 * t
    s['breath'] = 0.03 * math.sin(2 * math.pi * t / 4.3)
    return s


def bump(u, c, w):
    return math.exp(-((u - c) / w) ** 2)


def lobes(u, t, side):
    """rigonfiamenti locali dei margini (2-3 per lato) che scorrono lentamente all'indietro"""
    sp = 0.34 if side > 0 else 0.43
    v = 0.03 if side > 0 else 0.024           # frazioni di lunghezza al secondo
    ph = 0.05 if side > 0 else 0.21
    a = 0.0
    for k in range(-1, 4):
        c = ph + k * sp + (v * t) % sp
        # ogni lobo ha la sua ampiezza, che cresce e cala nel tempo
        amp = 0.6 + 0.4 * math.sin(2.1 * k + 1.7 * side + t / 2.7)
        a += amp * bump(u, c, 0.04)
    return 0.16 * a * smooth(0.8, 0.5, u) * smooth(0.03, 0.12, u)


def body(t):
    """posa del corpo: per ogni osso (0 = punta anteriore) testa, coda, assi e scale"""
    s = signals(t)
    us = [j / NB for j in range(NB + 1)]
    uc = [(i + 0.5) / NB for i in range(NB)]
    dsr = L0 / NB
    st, kap, pit, rol = [], [], [], []
    for u in uc:
        wf = smooth(0.62, 0.12, u)                      # quanto partecipa all'allungamento
        peri = 0.05 * math.sin(2 * math.pi * (u * 2.2 - t / 2.9))
        st.append(max(1 + (s['E'] - 1) * wf + peri * wf, 0.5))
        # curvatura nel piano (rad per mm a riposo)
        k = 0.0
        k += s['sweep'] * bump(u, 0.47, 0.09) / (0.09 * math.sqrt(math.pi) * L0)
        k += s['sbend'] * (bump(u, 0.22, 0.07) - bump(u, 0.38, 0.07)) / (0.07 * math.sqrt(math.pi) * L0)
        k += s['tip'] * bump(u, 0.07, 0.06) / (0.06 * math.sqrt(math.pi) * L0)
        k += 0.025 * math.sin(2 * math.pi * (1.4 * u - t / 3.4)) * smooth(0.7, 0.3, u)
        k += 0.012 * math.sin(2 * math.pi * (0.8 * u + t / 11.0))            # leggera curva del corpo
        kap.append(k)
        # inclinazione (angolo assoluto): il corpo posteriore resta piatto
        p = s['lift'] * smooth(0.62, 0.3, u) + s['nod'] * smooth(0.22, 0.02, u)
        pit.append(0.5 * (p + math.sqrt(p * p + 0.01)))     # mai sotto il piano, senza spigoli
        rol.append(s['twist'] * smooth(0.62, 0.2, u) + 0.12 * math.sin(2 * math.pi * (u - t / 5.0)) * smooth(0.8, 0.4, u))
    # integrazione dal punto fermo verso le due estremità
    ja = round(U_ANCHOR * NB)
    P = [None] * (NB + 1)
    Tn = [None] * NB
    P[ja] = (0.0, 0.0, T * 0.95)
    th0 = 0.0

    def tdir(th, ph):
        return (math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th), math.sin(ph))

    th = th0
    for i in range(ja - 1, -1, -1):                     # verso la testa
        ds = dsr * st[i]
        th += kap[i] * dsr
        d = tdir(th, pit[i])
        Tn[i] = d
        P[i] = tuple(P[i + 1][c] + d[c] * ds for c in range(3))
    th = th0
    for i in range(ja, NB):                             # verso la coda
        ds = dsr * st[i]
        th -= kap[i] * dsr
        d = tdir(th, pit[i])
        Tn[i] = d
        P[i + 1] = tuple(P[i][c] - d[c] * ds for c in range(3))
    bones = []
    for i in range(NB):
        Tv = Tn[i]
        # asse della larghezza (X dell'osso): a riposo -Y; poi torsione attorno all'asse
        n0 = cross(Tv, (0, 0, 1))
        n0 = norm(n0)
        Xb = rotate(n0, Tv, rol[i])
        Zb = cross(Xb, Tv)
        u = uc[i]
        sxb = st[i] ** -0.8 * (1 + s['breath'] * smooth(0.4, 0.8, u))
        aR = sxb * (1 + lobes(u, t, +1))
        aL = sxb * (1 + lobes(u, t, -1))
        sx = 0.5 * (aL + aR)
        off = 0.5 * (aR - aL) * W * prof_w(u)          # spostamento verso il lato più gonfio
        sz = st[i] ** -0.35
        head = tuple(P[i + 1][c] + Xb[c] * off for c in range(3))
        bones.append({'head': head, 'X': Xb, 'Y': Tv, 'Z': Zb, 'sx': sx, 'sy': st[i], 'sz': sz})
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
