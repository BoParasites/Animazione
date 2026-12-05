"""Geometria di Taenia solium adulta (solo numpy, niente Blender).

Unità: millimetri. Asse z verso l'alto; il verme giace sul piano z = 0.

Valori di riferimento (vedi README):
  - lunghezza 2–7 m, fino a ~1000 proglottidi (qui ~3,5 m, 900)
  - gravide più lunghe che larghe, ~12 × 5,5 mm; immature più larghe che lunghe
  - pori genitali laterali, alternati in modo irregolare
  - utero delle gravide con 7–13 rami laterali per lato
  - scolice ~1 mm, collo indicativo (5–10 mm in una fonte non confermata)
Le curve fra questi punti sono interpolazioni morbide, non misure.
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

N_PROG = 900
NECK_LEN = 6.0                 # collo non segmentato (indicativo)
NECK_HW, NECK_HT = 0.23, 0.17  # semiassi del collo
N_TILES = 4                    # l'atlante degli organi ha N_TILES × N_TILES varianti


def width_at(x):
    return 0.48 + (6.3 - 0.48) * smoothstep(0.0, 0.66, x) ** 0.9 - 0.8 * smoothstep(0.74, 1.0, x)


def aspect_at(x):
    return keyed([[0, 0.10], [0.25, 0.22], [0.5, 0.42], [0.66, 0.75], [0.78, 1.15], [0.88, 1.75], [1.0, 2.2]], x)


def thickness_at(w, x):
    # sezione appiattita; le gravide un po' più spesse (utero pieno di uova)
    return 0.24 + 0.15 * w + 0.12 * smoothstep(0.8, 1.0, x)


def tabella(rng):
    N = N_PROG
    x = np.arange(N) / (N - 1)
    w0 = width_at(x)
    w = w0 * (1 + 0.04 * (rng.random(N) - 0.5))
    l = aspect_at(x) * w0 * (1 + 0.12 * (rng.random(N) - 0.5))
    th = thickness_at(w, x)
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
U_RINGS = np.array([0, 0.02, 0.06, 0.13, 0.24, 0.36, 0.45, 0.51, 0.57, 0.65, 0.76, 0.86, 0.925, 0.965, 0.988])
PROFILE = [[0, 0], [0.02, 0.2], [0.06, 0.4], [0.13, 0.56], [0.24, 0.69], [0.36, 0.77], [0.5, 0.84],
           [0.65, 0.9], [0.8, 0.945], [0.9, 0.978], [0.95, 0.993], [0.975, 0.99], [0.99, 0.95], [1.0, 0.0]]
S_NECK0 = 1.0        # il nastro comincia qui; prima c'è la mesh dello scolice, cucita
N_NECK = 60


def neck_scale(s):
    """fattore di scala della sezione del collo (1 = NECK_HW × NECK_HT)."""
    return 0.955 + 0.045 * smoothstep(0.75, 1.4, s) + 0.04 * smoothstep(NECK_LEN - 1.2, NECK_LEN, s)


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
    e = np.where(prog, 2.0 + 0.22 * smoothstep(0.05, 0.5, xm), 2.0)
    groove = np.where(prog, T['groove'][ip], 0.0)
    prof = np.interp(np.minimum(ru, 1.0), [p[0] for p in PROFILE], [p[1] for p in PROFILE])
    pw = 1 - 0.11 * groove * (1 - prof)
    pt = 1 - 0.15 * groove * (1 - prof)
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
                pore=pore, poreSide=poreSide, giunz=np.clip(giunz, 0, 1))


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
    return x, y, np.broadcast_to(v, x.shape).copy()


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

S_FREE = 150.0       # tratto anteriore libero (si muove), dal collo fino a Q
S_STRAIGHT = 1.4     # primo tratto rigido, allineato allo scolice
DS = 0.5             # passo della linea mediana


class Disposizione:
    """Il verme giace su un piano: groviglio largo e sovrapposto (statico)
    più il tratto anteriore che ne esce, con la testa sollevata (animato)."""

    def __init__(self, T, rng):
        self.T = T
        self.rng = rng
        self.S = T['S']
        self._groviglio()
        self._libero_riposo()

    # .............................................................. groviglio
    def _semi(self, s):
        """semilarghezza e semispessore alla posizione s."""
        T = self.T
        i = np.clip(np.searchsorted(T['s0'], s) - 1, 0, T['N'] - 1)
        neck = s < NECK_LEN
        hw = np.where(neck, NECK_HW, T['w'][i] * 0.5)
        ht = np.where(neck, NECK_HT, T['th'][i] * 0.5)
        return hw, ht

    def _groviglio(self):
        rng = self.rng
        S = self.S
        s = np.arange(S_FREE, S + DS, DS)
        n = len(s)
        hw, ht = self._semi(s)
        nz = Rumore1D(rng); nz2 = Rumore1D(rng)
        # cammino 2D: curvatura casuale, raggio minimo crescente con la larghezza
        AX, AY = 95.0, 70.0
        Q = np.array([AX * 0.62, -AY * 0.78])
        psi = math.atan2(-Q[1], -Q[0]) + 0.5        # entra nel groviglio
        P = np.zeros((n, 2)); P[0] = Q
        H = np.zeros(n); H[0] = psi
        for k in range(1, n):
            rmin = 2.2 * 2 * hw[k] + 4.0
            kap = (0.9 * nz(s[k] / 26.0) + 0.45 * nz2(s[k] / 9.0)) / rmin
            r = math.hypot(P[k - 1, 0] / AX, P[k - 1, 1] / AY)
            if r > 0.6:
                to_c = math.atan2(-P[k - 1, 1], -P[k - 1, 0])
                d = (to_c - psi + math.pi) % (2 * math.pi) - math.pi
                kap += np.sign(d) * 0.12 * min(1.0, (r - 0.6) / 0.25) ** 1.5
            psi += kap * DS
            H[k] = psi
            P[k] = P[k - 1] + DS * np.array([math.cos(psi), math.sin(psi)])
        self.Q2 = Q
        self.psiQ = H[0]

        # mezze torsioni occasionali: il nastro si gira sul bordo e ricade
        twist = np.zeros(n)
        for c in rng.uniform(S_FREE + 300, S - 200, 5):
            length = rng.uniform(14, 24)
            twist += np.pi * smoothstep(c - length / 2, c + length / 2, s) * rng.choice([-1, 1])
        self.twist = twist

        # appoggio: i tratti già posati (da Q verso la coda) stanno sotto.
        # Vicini calcolati una volta sola (le posizioni 2D non cambiano).
        cell = 8.0
        from collections import defaultdict
        grid = defaultdict(list)
        Bv = np.stack([-np.sin(H), np.cos(H)], -1)          # normale 2D (larghezza)
        offs = np.array([-0.8, 0.0, 0.8])
        cand = [[None] * 3 for _ in range(n)]
        for k in range(n):
            for q in range(3):
                pq = P[k] + Bv[k] * offs[q] * hw[k]
                gx, gy = int(math.floor(pq[0] / cell)), int(math.floor(pq[1] / cell))
                lst = []
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        lst += grid.get((gx + dx, gy + dy), [])
                if lst:
                    idx = np.array(lst)
                    idx = idx[np.abs(s[idx] - s[k]) > 3 * (hw[k] + hw[idx]) + 2]
                    if len(idx):
                        d = np.hypot(P[idx, 0] - pq[0], P[idx, 1] - pq[1])
                        idx = idx[d < hw[idx] * 1.02]
                        if len(idx):
                            cand[k][q] = idx
            grid[(int(math.floor(P[k, 0] / cell)), int(math.floor(P[k, 1] / cell)))].append(k)
        edge = hw * np.abs(np.sin(twist))                 # sul bordo durante la torsione
        z = ht.copy()
        sup = np.zeros((n, 3))
        for it in range(4):
            for k in range(n):
                for q in range(3):
                    idx = cand[k][q]
                    sup[k, q] = float((z[idx] + ht[idx]).max()) if idx is not None else 0.0
            zc = np.maximum(sup.max(1) - 0.35 * np.abs(sup[:, 2] - sup[:, 0]), 0) + np.maximum(ht, edge)
            # rampe: il nastro sale e scende con pendenza limitata
            slope = 0.32 * DS
            for k in range(1, n):
                zc[k] = max(zc[k], zc[k - 1] - slope)
            for k in range(n - 2, -1, -1):
                zc[k] = max(zc[k], zc[k + 1] - slope)
            z = zc
        roll = 0.6 * np.arctan2(sup[:, 2] - sup[:, 0], 1.6 * hw)
        # lisciatura leggera
        def smooth(a, sig):
            r = int(3 * sig / DS)
            kern = np.exp(-0.5 * (np.arange(-r, r + 1) * DS / sig) ** 2); kern /= kern.sum()
            ap = np.concatenate([np.full(r, a[0]), a, np.full(r, a[-1])])
            return np.convolve(ap, kern, 'valid')
        z = np.maximum(smooth(z, 1.5), z)
        z = smooth(z, 1.0)
        roll = smooth(roll, 2.0)
        self.pile_s = s
        self.pile_P = np.column_stack([P, z])
        self.pile_roll = roll + twist
        self.center = np.array([P[:, 0].mean(), P[:, 1].mean(), 0.0])

    # .............................................................. tratto libero (riposo)
    def _libero_riposo(self):
        """Forma a riposo del tratto anteriore: esce dal groviglio in linea morbida."""
        rng = self.rng
        n = int(round(S_FREE / DS)) + 1
        s = np.linspace(S_FREE, 0, n)            # da Q verso la testa
        # direzione verso la testa: opposta alla tangente del groviglio in Q
        psi0 = self.psiQ + np.pi
        a1, a2 = rng.uniform(0.6, 0.9), rng.uniform(0.3, 0.5)
        # curvatura dolce, nulla in Q
        u = (S_FREE - s) / S_FREE
        kap = (a1 * np.sin(2 * np.pi * u * 0.9 + 0.3) + a2 * np.sin(2 * np.pi * u * 2.1 + 1.7)) / 85.0
        kap *= smoothstep(0, 0.1, u)
        psi = psi0 + np.concatenate([[0], np.cumsum(kap[1:] * DS)])
        self.free_s = s
        self.free_psi = psi

    # .............................................................. animazione
    def libero(self, t):
        """Linea mediana e assi del tratto libero al tempo t (s, da Q alla testa)."""
        s = self.free_s
        n = len(s)
        S = S_FREE
        # piccole onde che percorrono il tratto; ampiezza crescente verso la testa
        amp = 0.10 * np.clip(1 - s / S, 0, 1) ** 1.3 * smoothstep(0, 30, S - s)
        dpsi = amp * (0.6 * np.sin(2 * np.pi * (s / 70 - t / 11.0) + 0.4)
                      + 0.4 * np.sin(2 * np.pi * (s / 33 + t / 8.0) + 2.1))
        hz = np.exp(-np.maximum(s, 0) / 4.0)
        dpsi += hz * 0.22 * np.sin(2 * np.pi * t / 6.4 + 0.5)
        psi = self.free_psi + dpsi
        # testa sollevata: beccheggio nell'ultimo tratto
        lift = 1 - smoothstep(0, 16, s)
        phi = lift * (0.36 + 0.07 * np.sin(2 * np.pi * t / 7.3 + 1.9)) + hz * 0.10 * np.sin(2 * np.pi * t / 5.1)
        D = np.stack([np.cos(phi) * np.cos(psi), np.cos(phi) * np.sin(psi), np.sin(phi)], -1)
        P = np.zeros((n, 3))
        P[0] = [self.Q2[0], self.Q2[1], 0.0]
        P[1:] = P[0] + np.cumsum(DS * 0.5 * (D[:-1] + D[1:]), axis=0)
        # a terra il centro sta a metà spessore; davanti si solleva
        hw, ht = self._semi(s)
        P[:, 2] = ht + np.maximum(P[:, 2], 0)
        # raccordo con la quota del groviglio in Q
        P[:, 2] += (self.pile_P[0, 2] - ht[0]) * (1 - smoothstep(0, 8, S - s))
        Tg = -norm(np.gradient(P, axis=0))          # tangente nel verso di s crescente
        roll = hz * 0.25 * np.sin(2 * np.pi * t / 4.7 + 0.8)
        return s, P, Tg, roll

    # .............................................................. tutto lo strobilo
    def linea(self, t):
        """Linea mediana completa ordinata per s crescente: (s, P, T, rollio)."""
        fs, fP, fT, froll = self.libero(t)
        fs, fP, fT, froll = fs[::-1], fP[::-1], fT[::-1], froll[::-1]
        ps = self.pile_s[1:]; pP = self.pile_P[1:]
        pT = np.gradient(self.pile_P, DS, axis=0)[1:]
        proll = self.pile_roll[1:]
        s = np.concatenate([fs, ps]); P = np.concatenate([fP, pP])
        Tg = norm(np.concatenate([fT, pT])); roll = np.concatenate([np.broadcast_to(froll, fs.shape), proll])
        return s, P, Tg, roll


def assi(Tg, roll):
    """Assi del nastro: B (larghezza) orizzontale, N (spessore) verso l'alto, poi rollio."""
    up = np.array([0.0, 0.0, 1.0])
    N0 = norm(up - (Tg @ up)[:, None] * Tg)
    B0 = np.cross(N0, Tg)
    c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    B = c * B0 + s * N0
    N = -s * B0 + c * N0
    return B, N


def strobilo_vertici(D, A, X, Y, t):
    """Posizioni dei vertici di tutto lo strobilo al tempo t, e posa della testa."""
    s, P, Tg, roll = D.linea(t)
    B, N = assi(Tg, roll)
    rs = np.maximum(A['s'], S_STRAIGHT)
    def interp(arr):
        return np.stack([np.interp(rs, s, arr[:, c]) for c in range(3)], -1)
    C = interp(P); Tr = norm(interp(Tg)); Br = interp(B); Nr = interp(N)
    # primo tratto rigido: prosegue in linea retta dalla testa
    head = A['s'] < S_STRAIGHT
    C[head] = C[head] + (A['s'][head] - S_STRAIGHT)[:, None] * Tr[head]
    # riortogonalizza
    Br = norm(Br - (Br * Tr).sum(1, keepdims=True) * Tr)
    Nr = np.cross(Tr, Br)
    V = (C[:, None, :] + Br[:, None, :] * (X * A['hw'][:, None])[..., None]
         + Nr[:, None, :] * (Y * A['ht'][:, None])[..., None])
    # posa della testa: origine in s = 0 sul tratto rigido, z = asse anteriore = -T
    pose = dict(pos=C[0] - A['s'][0] * Tr[0], x=Br[0], y=-Nr[0], z=-Tr[0])
    return V.reshape(-1, 3), pose
