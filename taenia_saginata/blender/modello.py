"""Geometria di Taenia saginata adulta (solo numpy, niente Blender).

Unità: millimetri. Asse z verso l'alto; il verme giace sul piano z = 0.

Valori di riferimento (vedi README, sezione fonti):
  - 1000–2000 proglottidi; lunghezza: le fonti vanno da "di solito 5 m o meno" (CDC DPDx)
    a 4–12 m (CDC, scheda clinica). Qui 1100 proglottidi, ~5,8 m (scelta dentro gli intervalli)
  - gravide più lunghe che larghe, 16–20 × 5–7 mm (tabella CDC DPDx); immature più larghe che lunghe
  - pori genitali laterali, alternati in modo irregolare
  - utero delle gravide con 15–20 rami laterali principali per lato (CDC DPDx; altrove 12–30)
  - scolice 1–2 mm, inerme: 4 ventose, niente rostello né uncini (CDC DPDx)
  - collo: nessuna misura trovata (valore stimato)
Le curve fra questi punti sono interpolazioni morbide, non misure.

Rispetto a T. solium cambia solo la tabella delle proglottidi e la scala della testa;
sezione, contrazioni, irregolarità e separazione degli strati sono identiche.
"""
import math
import numpy as np

# ------------------------------------------------------------------ utilità

def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def keyed(keys, x):
    """Interpolazione a gradini morbidi fra coppie (x, valore)."""
    x = np.asarray(x, dtype=float)
    xs = np.array([k[0] for k in keys]); vs = np.array([k[1] for k in keys])
    i = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
    t = np.clip((x - xs[i]) / (xs[i + 1] - xs[i]), 0, 1)
    t = t * t * (3 - 2 * t)
    return vs[i] + (vs[i + 1] - vs[i]) * t


class Rumore1D:
    """Rumore di valore 1D con interpolazione Catmull-Rom (periodo `n`)."""

    def __init__(self, rng, n=4096):
        self.v = rng.uniform(-1, 1, n)
        self.n = n

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        i = np.floor(x).astype(int)
        t = x - i
        v = self.v; n = self.n
        p0, p1, p2, p3 = v[(i - 1) % n], v[i % n], v[(i + 1) % n], v[(i + 2) % n]
        return 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                      + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


def norm(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# ------------------------------------------------------------------ anatomia

N_PROG = 1100
# scala della testa rispetto al modello di T. solium (ingombro ~1 mm): lo scolice di
# T. saginata è largo 1–2 mm (CDC DPDx); qui ~1,5 mm di ingombro (ventose comprese). Scolice, collo e tratto anteriore
# sono il modello di solium ingrandito di SC_T (forme già messe a punto), tranne le ventose
SC_T = 1.55
NECK_LEN = 10.0                # collo non segmentato: STIMA (nessuna misura trovata per saginata)
NECK_HW, NECK_HT = 0.23 * SC_T, 0.17 * SC_T  # semiassi del collo (stessa proporzione di solium)
N_TILES = 4                    # l'atlante degli organi ha N_TILES × N_TILES varianti


def width_at(x):
    # parte dalla larghezza del collo; massimo ~7,3 mm nelle mature, ~6,3 mm in fondo
    # (gravide 5–7 mm di larghezza, CDC DPDx). Il massimo delle mature è una stima
    return 0.72 + (7.3 - 0.72) * smoothstep(0.0, 0.64, x) ** 0.9 - 1.0 * smoothstep(0.72, 1.0, x)


def aspect_at(x):
    # lunghezza/larghezza: le gravide arrivano a ~2,8 (16–20 × 5–7 mm, CDC DPDx);
    # la forma della curva è quella di solium, allungata in fondo
    return keyed([[0, 0.10], [0.25, 0.22], [0.5, 0.42], [0.64, 0.75], [0.76, 1.25], [0.87, 2.05], [1.0, 2.85]], x)


def thickness_at(w, x):
    # proglottidi carnose: nelle foto di esemplari freschi lo spessore sembra 1/4–1/5 della
    # larghezza (stima a occhio dalle foto, non una misura); le gravide un po' più spesse.
    # Il termine costante parte più alto, per raccordarsi al collo (più grosso che in solium)
    k0 = 0.25 + (0.25 * SC_T - 0.25) * (1 - smoothstep(0.0, 0.15, x))
    return k0 + 0.17 * w + 0.10 * smoothstep(0.8, 1.0, x)


def tabella(rng):
    N = N_PROG
    x = np.arange(N) / (N - 1)
    w0 = width_at(x)
    w = w0 * (1 + 0.04 * (rng.random(N) - 0.5))
    l = aspect_at(x) * w0 * (1 + 0.12 * (rng.random(N) - 0.5))
    th = thickness_at(w, x)
    # onde di contrazione (il verme non è mai disteso in modo uniforme): dove si accorcia le
    # proglottidi diventano corte, larghe e grosse; dove si stringe, lunghe, strette e grosse
    c = np.clip(1.6 * Rumore1D(np.random.default_rng(99))(np.arange(N) / 35.0), -1, 1)
    c = c * smoothstep(0.03, 0.2, x)                     # il collo e le prime restano come sono
    cp, cn = np.maximum(c, 0), np.maximum(-c, 0)
    w = w * (1 + 0.06 * cp - 0.32 * cn)
    l = l * (1 - 0.30 * cp + 0.25 * cn)
    th = th * (1 + 0.25 * cp + 0.30 * cn)
    s0 = NECK_LEN + np.concatenate([[0], np.cumsum(l)])
    side = np.empty(N, int); sd = 1
    for i in range(N):
        if rng.random() < 0.66:
            sd = -sd
        side[i] = sd
    return dict(
        N=N, x=x, w=w, l=l, th=th, s0=s0, S=s0[-1],
        poreSide=side, poreU=0.5 + (rng.random(N) - 0.5) * 0.07,
        poreAmp=smoothstep(0.28, 0.5, x),
        # la segmentazione compare gradualmente dietro al collo
        groove=smoothstep(0.0, 0.035, x) * (0.45 + 0.55 * smoothstep(0.0, 0.35, x)),
        tile=rng.integers(0, N_TILES * N_TILES, N),
        flip=rng.random(N) < 0.5,          # specchia l'atlante: varietà in più
    )


# ------------------------------------------------------------------ anelli di sezione

K = 32  # vertici per anello
E_SEZ = -0.4  # esponente in più della superellisse di sezione (2 = ellisse; < 0: margini sottili, a lente)
U_RINGS = np.array([0, 0.02, 0.06, 0.13, 0.24, 0.36, 0.45, 0.51, 0.57, 0.65, 0.76, 0.86, 0.925, 0.965, 0.988])
S_NECK0 = 1.0 * SC_T  # il nastro comincia qui; prima c'è la mesh dello scolice, cucita
N_NECK = 60


def neck_scale(s):
    """fattore di scala della sezione del collo (1 = NECK_HW × NECK_HT)."""
    return 0.955 + 0.045 * smoothstep(0.75 * SC_T, 1.4 * SC_T, s) + 0.04 * smoothstep(NECK_LEN - 1.2, NECK_LEN, s)


def anelli(T):
    """Anelli statici: ascissa s, proglottide, u, semiassi, forma della sezione."""
    N = T['N']
    rp, ru, rs = [], [], []
    for k in range(N_NECK):
        u = S_NECK0 + (NECK_LEN - S_NECK0) * k / N_NECK
        rp.append(-1); ru.append(u); rs.append(u)
    for i in range(N):
        for u in U_RINGS:
            rp.append(i); ru.append(u); rs.append(T['s0'][i] + u * T['l'][i])
    caps = [(1.0, 0.93), (1.006, 0.78), (1.011, 0.48), (1.014, 0.0)]
    for u, _ in caps:
        rp.append(N - 1); ru.append(u); rs.append(T['s0'][N - 1] + u * T['l'][N - 1])
    rp = np.array(rp); ru = np.array(ru); rs = np.array(rs)
    R = len(rp)
    prog = rp >= 0
    ip = np.where(prog, rp, 0)
    xm = np.where(prog, T['x'][ip], -0.02)
    hw = np.where(prog, T['w'][ip] * 0.5, NECK_HW)
    ht = np.where(prog, T['th'][ip] * 0.5, NECK_HT)
    # sezione: ellisse nel collo, bordi via via più smussati e carnosi nelle mature e gravide
    e = np.where(prog, 2.0 + E_SEZ * smoothstep(0.05, 0.6, xm), 2.0)
    groove = np.where(prog, T['groove'][ip], 0.0)
    # proglottide craspedota: la parte anteriore è più stretta e sottile (sta sotto il
    # margine della precedente), si gonfia verso il centro e si allarga fino al margine
    # posteriore, che sporge sulla successiva. Così il bordo del verme viene dentellato.
    # Ogni proglottide ha il suo grado di contrazione e il suo tono (generatore a parte,
    # così il resto della scena non cambia).
    rv = np.random.default_rng(1234)
    crasp = rv.uniform(0.55, 1.5, N)[ip]
    tono = rv.random(N)[ip]
    uu = np.minimum(ru, 1.0)
    # cuscinetti gonfi con strozzature fra l'una e l'altra (come nelle foto di esemplari
    # freschi); il margine anteriore resta un po' più stretto del posteriore
    pw = 1 - groove * crasp * (0.11 * (1 - smoothstep(0.0, 0.5, uu)) + 0.06 * smoothstep(0.78, 1.0, uu))
    pt = 1 - groove * crasp * (0.34 * (1 - smoothstep(0.0, 0.42, uu)) + 0.28 * smoothstep(0.72, 1.0, uu))
    pw = np.maximum(pw, 0.8); pt = np.maximum(pt, 0.45)
    # collo: si allarga appena verso la prima proglottide
    neck = ~prog
    kk = neck_scale(ru)
    pw = np.where(neck, kk, pw); pt = np.where(neck, kk, pt)
    capscale = {c[0]: c[1] for c in caps}
    for r in range(R - 4, R):
        pw[r] = pt[r] = capscale[ru[r]]
    pore = np.where(prog & (ru <= 1), T['poreAmp'][ip] * 0.10 * np.exp(-((ru - T['poreU'][ip]) / 0.05) ** 2), 0.0)
    poreSide = np.where(prog, T['poreSide'][ip], 0)
    # oscuramento alla giunzione fra proglottidi (solco)
    giunz = groove * (np.exp(-np.maximum(ru, 0) / 0.035) + 0.5 * np.exp(-np.maximum(0, 1 - ru) / 0.015))
    return dict(R=R, prog=rp, u=ru, s=rs, xm=xm, hw=hw, ht=ht, e=e, pw=pw, pt=pt,
                pore=pore, poreSide=poreSide, giunz=np.clip(giunz, 0, 1),
                tono=np.where(prog, tono, 0.5))


def sezione(A):
    """Coordinate locali (larghezza, spessore) di ogni vertice, normalizzate ai semiassi."""
    th = np.arange(K) / K * 2 * np.pi
    c, s = np.cos(th), np.sin(th)
    e = A['e'][:, None]
    x = np.sign(c) * np.abs(c) ** (2 / e) * A['pw'][:, None]
    y = np.sign(s) * np.abs(s) ** (2 / e) * A['pt'][:, None]
    bump = A['pore'][:, None] * np.abs(c) ** 6 * (np.sign(c) == A['poreSide'][:, None])
    x = x + np.sign(c) * bump
    v = np.sign(c) * np.abs(c) ** (2 / e)          # -1..1 sulla larghezza (per l'atlante)
    x, y = irregolarita(A, x, y, v, c, s)
    return x, y, np.broadcast_to(v, x.shape).copy()


def irregolarita(A, x, y, v, c, s):
    """Il tessuto molle non è mai una superficie di rivoluzione perfetta: margini appena
    ondulati e avvallamenti morbidi (passo di qualche mm) diversi sulle due facce.
    Solo verso l'interno, così non nascono compenetrazioni nuove con gli strati vicini."""
    rng = np.random.default_rng(4321)
    sa = A['s'][:, None]
    on = (A['prog'] >= 0)[:, None] * smoothstep(0.02, 0.10, A['xm'])[:, None]
    # margini: onda lenta e irregolare, indipendente sui due lati
    mp, mn = Rumore1D(rng), Rumore1D(rng)
    m = np.where(c > 0, mp(sa / 3.5 + 0 * c), mn(sa / 3.5 + 0 * c))
    x = x * (1 - on * 0.07 * np.abs(c) ** 3 * (0.5 + 0.5 * m))
    # facce: avvallamenti (somme di onde oblique con fasi a caso), diversi sopra e sotto
    def campo(seed):
        r = np.random.default_rng(seed)
        f = np.zeros(np.broadcast(sa, v).shape)
        for _ in range(5):
            lam = r.uniform(1.8, 4.5); kv = r.uniform(-2.5, 2.5); ph = r.uniform(0, 2 * np.pi)
            f = f + np.sin(2 * np.pi * sa / lam + kv * v + ph)
        return f / 5 ** 0.5
    d = np.where(s > 0, campo(11), campo(12))
    y = y * (1 - on * 0.13 * np.clip(0.5 + 0.5 * d, 0, 1) * (1 - np.abs(v) ** 4))
    return x, y


def facce_anelli(R):
    """Quadrilateri fra anelli consecutivi (orientati verso l'esterno)."""
    r = np.arange(R - 1)[:, None]; j = np.arange(K)[None, :]
    a = r * K + j; b = r * K + (j + 1) % K
    c = (r + 1) * K + (j + 1) % K; d = (r + 1) * K + j
    return np.stack([a, b, c, d], -1).reshape(-1, 4)


def uv_atlante(T, A, v):
    """UV per angolo di faccia: ogni proglottide usa una tessera dell'atlante.

    Le facce fra due proglottidi usano la tessera della proglottide anteriore
    (u del secondo anello portato a 1), così non c'è salto nell'atlante.
    """
    R = A['R']
    F = facce_anelli(R)
    ring_of = F // K
    r0 = ring_of[:, 0]                       # anello anteriore della faccia
    pr = A['prog'][r0]
    ip = np.maximum(pr, 0)
    u = A['u'][ring_of]
    same = A['prog'][ring_of] == pr[:, None]
    u = np.where(same, u, 1.0)
    u = np.clip(u, 0, 1)
    vv = v.reshape(-1)[F]
    vv = np.where(T['flip'][ip][:, None], -vv, vv)     # specchiata: varietà in più
    tile = T['tile'][ip]
    tx = (tile % N_TILES)[:, None]; ty = (tile // N_TILES)[:, None]
    pad = 0.03
    U = (tx + pad + (1 - 2 * pad) * u) / N_TILES
    V = (ty + pad + (1 - 2 * pad) * (vv + 1) * 0.5) / N_TILES
    neck = (pr < 0)[:, None]
    U = np.where(neck, 0.0, U); V = np.where(neck, 0.0, V)
    return np.stack([U, V], -1).reshape(-1, 2)


# ------------------------------------------------------------------ disposizione

S_STRAIGHT = 1.4 * SC_T   # primo tratto rigido, allineato allo scolice
S_LIFT = 14.0             # tratto anteriore che si solleva (animato); il resto è come l'ha posato la simulazione


def _rot(axis, ang):
    """Matrici di rotazione (n,3,3) attorno ad assi unitari (n,3)."""
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    c, s = np.cos(ang), np.sin(ang); C = 1 - c
    return np.stack([np.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s], -1),
                     np.stack([y * x * C + z * s, c + y * y * C, y * z * C - x * s], -1),
                     np.stack([z * x * C - y * s, z * y * C + x * s, c + z * z * C], -1)], -2)


def separa_strati(s_sim, X, s_q, ht_q, NV=9, ds_min=4.0, margine=0.03, iters=200, log=True):
    """Toglie le compenetrazioni residue fra strati, sulla forma che va al rendering.

    La simulazione controlla solo particelle contro triangoli: due bordi che si
    incrociano possono passarsi attraverso senza che nessun vertice entri. Qui la
    superficie mediana è campionata fitta (come la interpola il rendering: spline
    lungo s, parabola sulla larghezza) con il semispessore ellittico, e gli strati
    che si compenetrano vengono spinti via lungo la normale, metà ciascuno, finché
    si toccano soltanto. Gli spostamenti sono piccoli (frazioni di mm) e lisciati
    lungo s: non cambiano la forma del groviglio.
    """
    from scipy.interpolate import CubicSpline
    from scipy.spatial import cKDTree
    X = X.copy()
    n = len(s_sim)
    vv = np.linspace(-1, 1, NV)
    lL, lC, lR = 0.5 * (vv ** 2 - vv), 1 - vv ** 2, 0.5 * (vv ** 2 + vv)
    k = np.clip(np.searchsorted(s_sim, s_q) - 1, 0, n - 2)
    f = (s_q - s_sim[k]) / (s_sim[k + 1] - s_sim[k])
    ee = 2.0 + E_SEZ
    htv = (ht_q[:, None] * (1 - np.abs(vv[None]) ** ee + 1e-9) ** (1 / ee)).ravel()
    sf = np.repeat(s_q, NV)
    ki = np.repeat(k, NV); fi = np.repeat(f, NV)
    lw = np.tile(np.stack([lL, lC, lR], 1), (len(s_q), 1))          # (m, 3)
    r_cerca = 2 * ht_q.max() + 2 * margine + 0.35
    sopra = {}
    for it in range(iters):
        cs = CubicSpline(s_sim, X, axis=0)
        P = cs(s_q); dP = cs(s_q, 1)
        Lr, Cr, Rr = P[:, 0], P[:, 1], P[:, 2]
        Tg = norm(dP[:, 1])
        H1 = 0.5 * (Rr - Lr); H2 = 0.5 * (Lr + Rr) - Cr
        Q = (Cr[:, None] + vv[None, :, None] * H1[:, None] + (vv ** 2)[None, :, None] * H2[:, None]).reshape(-1, 3)
        dQ = H1[:, None] + 2 * vv[None, :, None] * H2[:, None]
        Nn = norm(np.cross(Tg[:, None, :], dQ)).reshape(-1, 3)
        pr = cKDTree(Q).query_pairs(r=r_cerca, output_type='ndarray')
        a, b = pr[:, 0], pr[:, 1]
        sw = sf[a] > sf[b]                                   # a = il pezzo più vicino alla testa
        a, b = np.where(sw, b, a), np.where(sw, a, b)
        m = sf[b] - sf[a] > ds_min
        a, b = a[m], b[m]
        off = Q[a] - Q[b]
        nm = norm(Nn[a] * np.sign((Nn[a] * Nn[b]).sum(1, keepdims=True) + 1e-9) + Nn[b])
        nm = nm * np.where(nm[:, 2] < 0, -1.0, 1.0)[:, None]  # orientata verso l'alto
        dn = (off * nm).sum(1)
        lat = np.linalg.norm(off - dn[:, None] * nm, axis=1)
        pen = htv[a] + htv[b] + margine - np.abs(dn)
        vic = lat < 0.3
        # chi sta sopra lo decide tutto il tratto di contatto, non il singolo punto: dove
        # i due pezzi si sono attraversati, i punti dicono cose opposte. Deciso una volta.
        # In una piega (i due bracci vicini lungo s) l'ordine giusto è quello vicino al
        # risvolto: lì i bracci non possono essersi attraversati. Voti pesati con 1/Δs².
        dS = sf[b] - sf[a]
        cl = np.where(dS < 40.0,
                      -1 - np.floor(0.5 * (sf[a] + sf[b]) / 15.0).astype(np.int64),
                      np.floor(sf[a] / 15.0).astype(np.int64) * 1000003 + np.floor(sf[b] / 15.0).astype(np.int64))
        u, inv = np.unique(cl[vic], return_inverse=True)
        voto = np.bincount(inv.ravel(), weights=(dn / dS ** 2)[vic], minlength=len(u))
        for key, vt in zip(u.tolist(), voto.tolist()):
            if key not in sopra:
                sopra[key] = 1.0 if vt >= 0 else -1.0
        m = (pen > 0) & vic
        a, b, pen, nm = a[m], b[m], pen[m], nm[m]
        sg = np.array([sopra[c] for c in cl[m].tolist()])[:, None]
        D = np.zeros((len(Q), 3)); W = np.zeros(len(Q))
        corr = 0.5 * pen[:, None] * sg * nm
        np.add.at(D, a, corr); np.add.at(D, b, -corr)
        np.add.at(W, a, 1.0); np.add.at(W, b, 1.0)
        # pavimento: la faccia di sotto non scende sotto z = 0
        zlow = Q[:, 2] - htv * np.abs(Nn[:, 2])
        fl = zlow < 0
        D[fl, 2] += -zlow[fl]; W[fl] += 1.0
        hit = W > 0
        if log and (it % 25 == 0 or not hit.any()):
            print(f'  separazione strati {it:2d}: coppie {len(pen):6d}  max {pen.max() - margine if len(pen) else 0:.3f} mm', flush=True)
        if not hit.any():
            break
        d = D[hit] / W[hit][:, None]
        # dai campioni alle particelle (pesi di interpolazione in s e di Lagrange sulla larghezza)
        num = np.zeros((n, 3, 3)); den = np.zeros((n, 3))
        for kk, wk in ((ki[hit], 1 - fi[hit]), (ki[hit] + 1, fi[hit])):
            for c in range(3):
                w = np.abs(wk * lw[hit, c])
                np.add.at(num[:, c], kk, w[:, None] * d)
                np.add.at(den[:, c], kk, w)
        dX = np.where(den[..., None] > 1e-9, num / np.maximum(den, 1e-9)[..., None], 0.0)
        for _ in range(2):          # liscia lungo s, ma non attraverso una piega (spinte opposte)
            mid = dX[1:-1]
            prv = np.where(((dX[:-2] * mid).sum(-1) < 0)[..., None], mid, dX[:-2])
            nxt = np.where(((dX[2:] * mid).sum(-1) < 0)[..., None], mid, dX[2:])
            dX[1:-1] = 0.25 * prv + 0.5 * mid + 0.25 * nxt
        X += 0.8 * dX
    return X


class Disposizione:
    """Il verme come l'ha posato la simulazione fisica (pila.py): tre file di punti
    (bordo, asse, bordo) su anelli lungo s. La testa e il collo si sollevano e
    oscillano piano: è l'unica parte animata."""

    def __init__(self, T, sim, X0=None):
        from scipy.interpolate import CubicSpline
        self._CS = CubicSpline
        self.T = T
        self.s = sim['s']
        self.hw = sim['hw']
        if X0 is None:      # X0: forma già separata (scena.py la conserva in cache)
            s_q = np.arange(0.3, self.s[-1], 0.4)
            X0 = separa_strati(self.s, sim['X'].astype(float), s_q, np.interp(s_q, self.s, sim['ht']))
        self.X0 = X0
        self.punti = self.X0[:, 1]
        self.kL = int(np.searchsorted(self.s, S_LIFT))
        self._telai_riposo()

    def _telai_riposo(self):
        X = self.X0[: self.kL + 2]
        C = X[:, 1]
        Tg = norm(np.gradient(C, self.s[: self.kL + 2], axis=0))
        B = X[:, 2] - X[:, 0]
        B = norm(B - (B * Tg).sum(1, keepdims=True) * Tg)
        N = np.cross(Tg, B)
        self.F0 = np.stack([B, N, Tg], -1)        # colonne: B, N, T
        # se in quel punto il nastro è rovesciato, "su" è -N
        self.su = 1.0 if N[self.kL, 2] >= 0 else -1.0
        self.C0 = C
        self.dC = C[:-1] - C[1:]                  # segmenti verso la testa

    def sollevamento(self, t):
        """Angoli aggiunti (beccheggio verso l'alto, imbardata) lungo il tratto anteriore."""
        s = self.s[: self.kL]
        # distribuzione: la piega è nella parte posteriore del tratto, la testa resta diritta
        wgt = smoothstep(0.25 * S_LIFT, 0.55 * S_LIFT, s) * (1 - smoothstep(0.75 * S_LIFT, S_LIFT, s))
        wgt = wgt / wgt.sum()
        pitch = self.su * (0.62 + 0.10 * math.sin(2 * math.pi * t / 7.3 + 1.9)
                           + 0.05 * math.sin(2 * math.pi * t / 4.1 + 0.3)) * wgt
        yaw = (0.20 * math.sin(2 * math.pi * t / 6.4 + 0.5) + 0.06 * math.sin(2 * math.pi * t / 3.3)) * wgt
        # la testa cerca: piccolo movimento in più vicino allo scolice
        near = np.exp(-s / (2.5 * SC_T)); near = near / near.sum()
        pitch = pitch + self.su * 0.08 * math.sin(2 * math.pi * t / 5.1) * near
        yaw = yaw + 0.10 * math.sin(2 * math.pi * t / 4.4 + 1.1) * near
        return pitch, yaw

    def righe(self, t):
        """Le tre file (n,3,3) al tempo t."""
        X = self.X0.copy()
        k0 = self.kL
        pitch, yaw = self.sollevamento(t)
        F = self.F0[k0].copy(); Cn = self.C0[k0].copy()
        for k in range(k0 - 1, -1, -1):
            Fk1 = self.F0[k + 1]
            loc_seg = Fk1.T @ self.dC[k]          # segmento nel telaio dell'anello successivo
            loc_F = Fk1.T @ self.F0[k]
            Q = _rot(np.array([[1.0, 0, 0]]), np.array([pitch[k]]))[0] @ \
                _rot(np.array([[0, 1.0, 0]]), np.array([yaw[k]]))[0]
            Cn = Cn + F @ (Q @ loc_seg)
            F = F @ Q @ loc_F
            B = F[:, 0]
            X[k, 1] = Cn
            X[k, 0] = Cn - B * self.hw[k]
            X[k, 2] = Cn + B * self.hw[k]
        return X

    def campiona(self, s, t):
        """File L, C, R, tangente e semilarghezza del modello fisico alle ascisse s."""
        X = self.righe(t)
        out = []
        for a in range(3):
            cs = self._CS(self.s, X[:, a], axis=0)
            out.append(cs(s))
            if a == 1:
                Tg = norm(cs(s, 1))
        return out[0], out[1], out[2], Tg, np.interp(s, self.s, self.hw)


def strobilo_vertici(D, A, X, Y, t):
    """Posizioni dei vertici di tutto lo strobilo al tempo t, e posa della testa.

    La sezione segue le tre file del modello fisico: una parabola fra bordo,
    asse e bordo (così il nastro si adagia anche di traverso sugli strati sotto),
    con lo spessore lungo la normale locale.
    """
    rs = np.maximum(A['s'], S_STRAIGHT)
    L, C, R, Tr, hwp = D.campiona(rs, t)
    H1 = 0.5 * (R - L)
    H2 = 0.5 * (L + R) - C
    v = X * (A['hw'] / hwp)[:, None]
    Q = C[:, None] + v[..., None] * H1[:, None] + (v ** 2)[..., None] * H2[:, None]
    dQ = H1[:, None] + 2 * v[..., None] * H2[:, None]
    Nn = norm(np.cross(Tr[:, None, :], dQ))
    V = Q + Nn * (Y * A['ht'][:, None])[..., None]
    # primo tratto rigido: prosegue in linea retta dalla testa
    head = A['s'] < S_STRAIGHT
    V[head] = V[head] + ((A['s'][head] - S_STRAIGHT)[:, None] * Tr[head])[:, None, :]
    B0 = norm(H1[0] - (H1[0] @ Tr[0]) * Tr[0])
    N0 = np.cross(Tr[0], B0)
    C0 = C[0] + (A['s'][0] - S_STRAIGHT) * Tr[0]
    # posa della testa: origine in s = 0 sul tratto rigido, z = asse anteriore = -T
    pose = dict(pos=C0 - A['s'][0] * Tr[0], x=B0, y=-N0, z=-Tr[0])
    return V.reshape(-1, 3), pose
