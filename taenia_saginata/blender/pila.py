"""Groviglio per simulazione fisica: il nastro cade e si ammassa su se stesso.

Il verme è approssimato da un nastro di particelle, 3 sulla larghezza (bordo,
asse, bordo), su anelli lungo l'ascissa s. L'integrazione è XPBD a piccoli passi.
Ci sono gravità, smorzamento e vincoli di lunghezza, larghezza e taglio.
La flessione fuori dal piano e quella della sezione sono morbide, con una rigidezza
da tessuto molle (E ~ 10 kPa, scalata con lo spessore al cubo: le gravide pendono
su luci di qualche millimetro). Il nastro collide con se stesso con lo spessore
reale delle proglottidi. C'è attrito (tessuto umido) e un pavimento a z = 0.

Disposizione di partenza: un percorso casuale nell'aria, con meandri, pieghe di 180°,
avvallamenti e torsioni, sollevato con una rampa (la coda in basso, la testa in alto).
Il nastro viene lasciato cadere e si posa tratto dopo tratto sopra quelli già a terra. Le pieghe,
gli strati che si adagiano sugli altri e le parti che ricadono di taglio non sono
disegnate a mano: vengono dalla simulazione.

Unità: mm, mg, s.

T. saginata: stesso simulatore e stessi parametri fisici di T. solium. Il nastro è più
lungo (~5,8 m invece di ~3,4) e un po' più largo: l'area di partenza, il numero di pieghe,
avvallamenti e torsioni e la durata della caduta crescono di conseguenza, così il mucchio
ha la stessa densità di strati.
"""
import math
import time
from itertools import product

import numpy as np

import modello as M

G = 9810.0           # mm/s²
RHO = 1.05           # mg/mm³ (tessuto ~ acqua)
E_FLEX = 1.0e7       # modulo per la flessione, mg/(mm·s²) = 10 kPa (tessuto molle, indicativo)
E_ASSE = 4.0e6       # allungamento dei bordi: giunture fra proglottidi cedevoli (flessione nel piano)
DAMP = 30.0          # 1/s, smorzamento (caduta lenta e stabile)
MU_SELF = 1.0        # attrito fra strati: tessuto umido, a contatto non scivola
MU_FLOOR = 0.9
DT = 1.0 / 1500.0


# ------------------------------------------------------------------ geometria del nastro

def profilo(T):
    """semilarghezza e semispessore in funzione di s (lisci, dalla tabella)."""
    c = T['s0'][:-1] + 0.5 * T['l']

    def hw(s):
        s = np.asarray(s, float)
        return np.where(s < M.NECK_LEN, M.NECK_HW, 0.5 * np.interp(s, c, T['w']))

    def ht(s):
        s = np.asarray(s, float)
        return np.where(s < M.NECK_LEN, M.NECK_HT, 0.5 * np.interp(s, c, T['th']))
    return hw, ht


def anelli_sim(T, hw, f=0.7, dmin=0.5, dmax=2.5):
    S = T['S']
    s = [0.0]
    while True:
        d = float(np.clip(f * 2 * hw(s[-1]), dmin, dmax))
        if s[-1] + 1.5 * d >= S:
            break
        s.append(s[-1] + d)
    s.append(S)
    return np.array(s)


def _ruota(v, k, ang):
    """Ruota il vettore v attorno all'asse unitario k (Rodrigues)."""
    c, s = math.cos(ang), math.sin(ang)
    return v * c + np.cross(k, v) * s + k * (k @ v) * (1 - c)


def _eventi(rng, S, n, lmin, lmax, occupati, s_min=90.0, gap=35.0):
    """Posizioni (inizio, lunghezza) di n eventi che non si sovrappongono."""
    out = []
    for _ in range(n * 40):
        if len(out) == n:
            break
        L = rng.uniform(lmin, lmax)
        a = rng.uniform(s_min, S - 40 - L)
        if all(a + L + gap < b or b + Lb + gap < a for b, Lb in occupati):
            occupati.append((a, L)); out.append((a, L))
    return out


S_RIF = 3375.0       # lunghezza del nastro di T. solium per cui erano tarati i conteggi


def partenza(rng, S, hw, s_ring, AX, AY, slope, ds=0.25):
    """Disposizione di partenza (nell'aria) e disposizione di riposo (piatta).

    Il nastro è costruito dalla testa alla coda facendo avanzare un riferimento
    (B larghezza, N spessore, T tangente) con tre curvature:
      - nel piano del nastro: meandri casuali, più una spinta morbida verso il centro;
      - fuori dal piano: pieghe di 180° (il nastro si ripiega sotto se stesso) e
        avvallamenti che, cadendo, si abbattono di lato o in avanti;
      - torsione: piccole rotazioni casuali e qualche mezzo giro.
    Pieghe e avvallamenti scendono verso la coda, come la rampa: così le parti che si
    incrociano partono sempre separate in altezza.
    Il riposo ha la stessa curvatura nel piano (il verme non ha memoria elastica
    della forma diritta) ma è piatto e senza torsioni.
    """
    s = np.arange(0.0, S + ds, ds)
    n = len(s)
    w = 2 * hw(s)
    nz, nz2, nzr = M.Rumore1D(rng), M.Rumore1D(rng), M.Rumore1D(rng)
    kn = np.zeros(n)                     # curvatura fuori piano ("in giù" relativo al nastro)
    occ = []
    fS = S / S_RIF                       # stessi eventi per metro di nastro
    for a, L in _eventi(rng, S, round(30 * fS), 6.0, 11.0, occ):          # pieghe di 180°
        m = (s >= a) & (s < a + L)
        prof = np.sin(np.pi * (s[m] - a) / L) ** 2
        kn[m] += math.pi * prof / (prof.sum() * ds)
    for a, L in _eventi(rng, S, round(9 * fS), 18.0, 34.0, occ):          # avvallamenti: giù e di nuovo su
        th = rng.uniform(0.6, 1.0)
        m = (s >= a) & (s < a + L)
        u = (s[m] - a) / L
        kn[m] += 2 * np.pi * th / L * np.cos(2 * np.pi * u)    # angolo -th·sin(2πu): rotazione netta nulla
    tw = 0.5 * np.gradient(nzr(s / 45.0), ds)                 # torsione: piccole rotazioni
    for a, L in _eventi(rng, S, round(24 * fS), 10.0, 22.0, occ, gap=10.0):  # mezzi giri
        m = (s >= a) & (s < a + L)
        prof = np.sin(np.pi * (s[m] - a) / L) ** 2
        tw[m] += rng.choice([-1, 1]) * math.pi * prof / (prof.sum() * ds)

    th0 = rng.uniform(0, 2 * math.pi)
    p = np.array([AX * math.cos(th0), AY * math.sin(th0), 0.0]) * 1.06
    psi = th0 + math.pi + rng.normal(0, 0.25)
    Tv = np.array([math.cos(psi), math.sin(psi), 0.0])
    Nv = np.array([0.0, 0.0, 1.0])
    Bv = np.cross(Nv, Tv)
    P = np.zeros((n, 3)); Bs = np.zeros((n, 3)); Ts = np.zeros((n, 3))
    kg = np.zeros(n)
    sgn_ev = 1.0
    for k in range(n):
        P[k] = p; Bs[k] = Bv; Ts[k] = Tv
        rmin = 2.0 * w[k] + 3.5
        calma = 0.3 + 0.7 * M.smoothstep(20, 70, s[k])
        kap = (0.8 * nz(s[k] / 30.0) + 0.4 * nz2(s[k] / 10.0)) / rmin * calma
        r = math.hypot(p[0] / AX, p[1] / AY)
        if r > 0.45 and s[k] > 60:
            tc = np.array([-p[0], -p[1]])
            sgn = np.sign(Tv[0] * tc[1] - Tv[1] * tc[0])          # verso il centro: sinistra o destra
            kap += sgn * math.copysign(1.0, Nv[2]) * 0.065 * min(1.0, (r - 0.45) / 0.45) ** 1.5
        kg[k] = kap
        if kn[k] != 0.0 and (k == 0 or kn[k - 1] == 0.0):
            sgn_ev = 1.0 if Nv[2] >= 0 else -1.0                  # all'inizio dell'evento: "giù"
        # rotazioni del riferimento: nel piano (attorno a N), fuori piano (attorno a B), torsione (attorno a T)
        if kap:
            Tv = _ruota(Tv, Nv, kap * ds); Bv = _ruota(Bv, Nv, kap * ds)
        if kn[k]:
            ang = sgn_ev * kn[k] * ds
            Tv = _ruota(Tv, Bv, ang); Nv = _ruota(Nv, Bv, ang)
        if tw[k]:
            Bv = _ruota(Bv, Tv, tw[k] * ds); Nv = _ruota(Nv, Tv, tw[k] * ds)
        if kn[k] == 0.0 and abs(Tv[2]) > 1e-4:
            # fuori dagli eventi la tangente torna orizzontale (niente salite o discese lunghe)
            ax = np.cross(Tv, [0.0, 0.0, 1.0]); ax /= np.linalg.norm(ax)
            a = -0.25 * math.asin(max(-1.0, min(1.0, Tv[2]))) * ds
            Tv = _ruota(Tv, ax, a); Bv = _ruota(Bv, ax, a); Nv = _ruota(Nv, ax, a)
        if k % 64 == 0:                                           # riortonormalizza
            Tv /= np.linalg.norm(Tv); Bv -= (Bv @ Tv) * Tv; Bv /= np.linalg.norm(Bv)
            Nv = np.cross(Tv, Bv)
        p = p + Tv * ds
    # riposo: stessa curvatura nel piano, piatto
    psi_r = np.concatenate([[0.0], np.cumsum(kg[:-1] * ds)])
    Pr = np.zeros((n, 2))
    Pr[1:] = np.cumsum(ds * np.column_stack([np.cos(psi_r[:-1]), np.sin(psi_r[:-1])]), 0)
    Br = np.column_stack([-np.sin(psi_r), np.cos(psi_r)])

    def at(arr):
        return np.stack([np.interp(s_ring, s, arr[:, c]) for c in range(arr.shape[1])], -1)
    C = at(P); B = at(Bs); Tt = at(Ts)
    B = B - (B * Tt).sum(1, keepdims=True) * Tt
    B /= np.linalg.norm(B, axis=1, keepdims=True)
    h = hw(s_ring)[:, None]
    C[:, 2] += slope * (S - s_ring)
    X = np.stack([C - B * h, C, C + B * h], 1)
    X[..., 2] += 1.5 - X[..., 2].min()
    Cr = np.column_stack([at(Pr), np.zeros(len(s_ring))]); Brr = np.column_stack([at(Br), np.zeros(len(s_ring))])
    Brr /= np.linalg.norm(Brr, axis=1, keepdims=True)
    Xr = np.stack([Cr - Brr * h, Cr, Cr + Brr * h], 1)
    return X, Xr


# ------------------------------------------------------------------ simulatore

class Nastro:
    # area di partenza: in solium 46 × 36 mm per 3,4 m; qui scalata con √(lunghezza × larghezza)
    def __init__(self, T, seed=3, AX=63.0, AY=49.0, slope=0.055):
        rng = np.random.default_rng(seed)
        self.T = T
        hwf, htf = profilo(T)
        s = anelli_sim(T, hwf)
        n = len(s)
        self.s, self.n = s, n
        hw, ht = hwf(s), htf(s)
        self.hw, self.ht = hw, ht
        S = T['S']

        # ---- disposizione di partenza (nell'aria) e di riposo
        X, Xr = partenza(rng, S, hwf, s, AX, AY, slope)
        self.X = X.reshape(-1, 3).copy()
        self.Xr = Xr.reshape(-1, 3)
        self.V = np.zeros_like(self.X)

        # ---- masse (anello diviso fra le 3 particelle: 1/4, 1/2, 1/4)
        dsk = np.gradient(s)
        mr = RHO * (2 * hw) * (2 * ht) * dsk
        m = (mr[:, None] * np.array([0.25, 0.5, 0.25])[None]).reshape(-1)
        self.w = 1.0 / m
        self.hp = np.repeat(ht, 3)                       # semispessore per particella
        self.sp = np.repeat(s, 3)
        self.dsp = np.repeat(dsk, 3)

        # ---- vincoli di distanza (gruppi senza particelle in comune)
        I = lambda k, a: 3 * k + a                       # noqa: E731
        K = np.arange(n - 1)
        Xr_ = self.Xr
        groups = []

        def dist(i, j, alpha):
            L0 = np.linalg.norm(Xr_[j] - Xr_[i], axis=1)
            groups.append((i, j, L0, alpha / DT ** 2))

        area = (2 * ht) * (2 * hw)
        for par in (0, 1):
            k = K[K % 2 == par]
            i = np.concatenate([I(k, 0), I(k, 1), I(k, 2)])
            j = i + 3
            # asse inestensibile, bordi appena cedevoli (le giunture fra proglottidi)
            a_e = dsk[k] / (E_ASSE * area[k] / 4)
            dist(i, j, np.concatenate([a_e, np.zeros(len(k)), a_e]))
        kk = np.arange(n)
        dist(I(kk, 0), I(kk, 1), np.zeros(n))
        dist(I(kk, 1), I(kk, 2), np.zeros(n))
        a_d = 3 * dsk[K] / (E_ASSE * area[K] / 4)
        for (a0, a1) in ((0, 1), (1, 0), (1, 2), (2, 1)):
            dist(I(K, a0), I(K + 1, a1), a_d)
        self.dgroups = groups

        # ---- flessione fuori dal piano lungo le tre file: C = (x_k - media pesata)·n
        bend = []
        EI = E_FLEX * (2 * hw) * (2 * ht) ** 3 / 12
        for mod in range(3):
            k = np.arange(1, n - 1); k = k[k % 3 == mod]
            d1 = s[k] - s[k - 1]; d2 = s[k + 1] - s[k]
            beta = d2 / (d1 + d2); gam = d1 / (d1 + d2)
            h = 0.5 * (d1 + d2)
            alpha = h ** 3 / (4 * EI[k])
            # le tre file insieme: un terzo della rigidezza ciascuna (bordi metà, asse metà)
            ks = np.concatenate([k, k, k]); rows = np.repeat([0, 1, 2], len(k))
            frac = np.repeat([0.25, 0.5, 0.25], len(k))
            bend.append((ks, rows, np.tile(beta, 3), np.tile(gam, 3), np.tile(alpha, 3) / frac / DT ** 2))
        self.bend = bend
        # flessione della sezione (attraverso la larghezza)
        EIx = E_FLEX * dsk * (2 * ht) ** 3 / 12
        self.alpha_x = hw ** 3 / (4 * EIx) / DT ** 2

        # ---- triangoli per le collisioni
        tri = []
        for a in (0, 1):
            tri.append(np.stack([I(K, a), I(K, a + 1), I(K + 1, a + 1)], 1))
            tri.append(np.stack([I(K, a), I(K + 1, a + 1), I(K + 1, a)], 1))
        self.tri = np.concatenate(tri)
        self.st = self.sp[self.tri].mean(1)
        self.htri = self.hp[self.tri].mean(1)
        self.dst = self.dsp[self.tri].max(1)
        self.t = 0.0

    # ................................................................ vincoli
    def _ring_normals(self):
        X = self.X.reshape(self.n, 3, 3)
        C = X[:, 1]
        t = np.empty_like(C)
        t[1:-1] = C[2:] - C[:-2]; t[0] = C[1] - C[0]; t[-1] = C[-1] - C[-2]
        b = X[:, 2] - X[:, 0]
        nrm = np.cross(t, b)
        return nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)

    def _vincoli(self):
        X, w = self.X, self.w
        for i, j, L0, at in self.dgroups:
            d = X[j] - X[i]
            l = np.linalg.norm(d, axis=1) + 1e-12
            C = l - L0
            dl = -C / (w[i] + w[j] + at)
            nd = d / l[:, None]
            X[i] -= (w[i] * dl)[:, None] * nd
            X[j] += (w[j] * dl)[:, None] * nd
        nr = self._ring_normals()
        for ks, rows, beta, gam, at in self.bend:
            i0 = 3 * (ks - 1) + rows; i1 = 3 * ks + rows; i2 = 3 * (ks + 1) + rows
            nk = nr[ks]
            C = ((X[i1] - beta[:, None] * X[i0] - gam[:, None] * X[i2]) * nk).sum(1)
            den = w[i1] + beta ** 2 * w[i0] + gam ** 2 * w[i2] + at
            dl = -C / den
            X[i1] += (w[i1] * dl)[:, None] * nk
            X[i0] -= (w[i0] * beta * dl)[:, None] * nk
            X[i2] -= (w[i2] * gam * dl)[:, None] * nk
        k = np.arange(self.n)
        i0, i1, i2 = 3 * k, 3 * k + 1, 3 * k + 2
        C = ((X[i1] - 0.5 * (X[i0] + X[i2])) * nr).sum(1)
        den = w[i1] + 0.25 * (w[i0] + w[i2]) + self.alpha_x
        dl = -C / den
        X[i1] += (w[i1] * dl)[:, None] * nr
        X[i0] -= (0.5 * w[i0] * dl)[:, None] * nr
        X[i2] -= (0.5 * w[i2] * dl)[:, None] * nr

    # ................................................................ collisioni
    CELL = 7.8
    MARGIN = 0.6

    def _candidati(self):
        X = self.X
        tp = X[self.tri]
        R = self.htri + self.hp.max() + self.MARGIN
        lo = tp.min(1) - R[:, None]; hi = tp.max(1) + R[:, None]
        ilo = np.floor(lo / self.CELL).astype(np.int64); ihi = np.floor(hi / self.CELL).astype(np.int64)
        keys, ids = [], []
        tid = np.arange(len(self.tri))
        for o in product((0, 1), repeat=3):
            c = ilo + np.array(o)
            m = (c <= ihi).all(1)
            keys.append(_hash(c[m])); ids.append(tid[m])
        keys = np.concatenate(keys); ids = np.concatenate(ids)
        order = np.argsort(keys, kind='stable')
        keys = keys[order]; ids = ids[order]
        pk = _hash(np.floor(X / self.CELL).astype(np.int64))
        lft = np.searchsorted(keys, pk, 'left'); rgt = np.searchsorted(keys, pk, 'right')
        cnt = rgt - lft
        tot = int(cnt.sum())
        if tot == 0:
            return np.zeros(0, int), np.zeros(0, int)
        Pp = np.repeat(np.arange(len(X)), cnt)
        start = np.repeat(lft, cnt)
        off = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        Tt = ids[start + off]
        # niente contatti fra parti vicine lungo il nastro (sono già legate dai vincoli)
        excl = 2.2 * np.maximum(self.dsp[Pp], self.dst[Tt]) + 1.5 * (self.hp[Pp] + self.htri[Tt])
        keep = np.abs(self.sp[Pp] - self.st[Tt]) > excl
        return Pp[keep], Tt[keep]

    def _collisioni(self, Xold, Pp, Tt):
        X, w = self.X, self.w
        if len(Pp) == 0:
            return 0
        tri = self.tri[Tt]
        a, b, c = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]
        p = X[Pp]
        nrm = np.cross(b - a, c - a)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        d = ((p - a) * nrm).sum(1)
        hh = self.hp[Pp] + self.htri[Tt]
        near = np.abs(d) < hh + 0.3
        if not near.any():
            return 0
        sel = np.nonzero(near)[0]
        a, b, c, p, nrm, d, hh = a[sel], b[sel], c[sel], p[sel], nrm[sel], d[sel], hh[sel]
        Pp, tri = Pp[sel], tri[sel]
        q = p - d[:, None] * nrm
        v0 = b - a; v1 = c - a; v2 = q - a
        d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
        d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01 + 1e-18
        bv = (d11 * d20 - d01 * d21) / den
        bw = (d00 * d21 - d01 * d20) / den
        bu = 1 - bv - bw
        tol = -0.02
        inside = (bu >= tol) & (bv >= tol) & (bw >= tol)
        # lato: quello del passo precedente
        ao, bo, co = Xold[tri[:, 0]], Xold[tri[:, 1]], Xold[tri[:, 2]]
        no = np.cross(bo - ao, co - ao)
        no /= np.linalg.norm(no, axis=1, keepdims=True) + 1e-12
        dold = ((Xold[Pp] - ao) * no).sum(1)
        sig = np.where(dold >= 0, 1.0, -1.0)
        Cc = sig * d - hh
        act = inside & (Cc < 0)
        if not act.any():
            return 0
        k = np.nonzero(act)[0]
        Pp, tri, nrm, Cc, sig = Pp[k], tri[k], nrm[k], Cc[k], sig[k]
        bb = np.stack([bu[k], bv[k], bw[k]], 1)
        bb = np.clip(bb, 0, 1); bb /= bb.sum(1, keepdims=True)
        wp = w[Pp]; wt = w[tri]
        ws = wp + (bb ** 2 * wt).sum(1)
        lam = -Cc / ws
        sn = (sig * lam)[:, None] * nrm
        # attrito: annulla buona parte dello scorrimento relativo tangente
        rel = (X[Pp] - Xold[Pp]) - (bb[:, :, None] * (X[tri] - Xold[tri])).sum(1)
        rel_t = rel - (rel * nrm).sum(1, keepdims=True) * nrm
        g = sn - MU_SELF * rel_t / ws[:, None]
        idx = np.concatenate([Pp, tri[:, 0], tri[:, 1], tri[:, 2]])
        val = np.concatenate([wp[:, None] * g] + [-(wt[:, m] * bb[:, m])[:, None] * g for m in range(3)])
        nX = len(X)
        DX = np.stack([np.bincount(idx, val[:, c], minlength=nX) for c in range(3)], 1)
        CNT = np.bincount(idx, minlength=nX)
        X += DX / np.maximum(CNT, 1)[:, None]
        return len(k)

    def _pavimento(self, Xold):
        X = self.X
        under = X[:, 2] < self.hp
        if under.any():
            X[under, 2] = self.hp[under]
            X[under, :2] = Xold[under, :2] + (X[under, :2] - Xold[under, :2]) * (1 - MU_FLOOR)

    # ................................................................ passo
    def passo(self, cand_every=2):
        self.V[:, 2] -= G * DT
        self.V *= math.exp(-DAMP * DT)
        sp = np.linalg.norm(self.V, axis=1)
        vmax = 350.0
        big = sp > vmax
        if big.any():
            self.V[big] *= (vmax / sp[big])[:, None]
        Xold = self.X.copy()
        self.X += self.V * DT
        self._vincoli()
        if self._k % cand_every == 0:
            self._cand = self._candidati()
        nc = self._collisioni(Xold, *self._cand)
        self._pavimento(Xold)
        self.V = (self.X - Xold) / DT
        self._k += 1
        self.t += DT
        return nc

    def simula(self, durata, log=None, snap_every=None):
        self._k = 0
        steps = int(round(durata / DT))
        t0 = time.time()
        snaps = []
        for k in range(steps):
            nc = self.passo()
            if log and k % log == 0:
                v = np.linalg.norm(self.V, axis=1)
                print(f'  t={self.t:.3f} s  contatti {nc:5d}  v media {v.mean():7.2f}  max {v.max():7.2f} mm/s'
                      f'  z max {self.X[:, 2].max():6.1f}  ({time.time() - t0:.0f} s)', flush=True)
            if snap_every and k % snap_every == 0:
                snaps.append(self.X.copy())
        return snaps

    def penetrazioni(self):
        """Numero di coppie particella-triangolo in compenetrazione (controllo)."""
        Pp, Tt = self._candidati()
        X = self.X
        tri = self.tri[Tt]
        a, b, c = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]
        nrm = np.cross(b - a, c - a); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        d = ((X[Pp] - a) * nrm).sum(1)
        q = X[Pp] - d[:, None] * nrm
        v0 = b - a; v1 = c - a; v2 = q - a
        d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
        d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01 + 1e-18
        bv = (d11 * d20 - d01 * d21) / den; bw = (d00 * d21 - d01 * d20) / den; bu = 1 - bv - bw
        inside = (bu >= 0) & (bv >= 0) & (bw >= 0)
        hh = self.hp[Pp] + self.htri[Tt]
        return int((inside & (np.abs(d) < 0.5 * hh)).sum())


def _hash(c):
    return (c[:, 0] * 73856093) ^ (c[:, 1] * 19349663) ^ (c[:, 2] * 83492791)


def simula_pila(T, seed=3, durata=2.1, log=300, salva=None):
    """Simula la caduta e restituisce la forma a riposo.

    La forma restituita è la media degli ultimi 0,1 s: toglie il tremolio residuo
    dei punti a contatto (frazioni di decimo di millimetro).
    Durata: 1,5 s in solium; qui 2,1 s perché la testa parte più in alto (rampa più lunga,
    ~0,3 m invece di ~0,19) e la caduta frenata dura ~0,5 s in più.
    """
    nas = Nastro(T, seed=seed)
    print(f'  nastro: {nas.n} anelli, {len(nas.X)} particelle, {len(nas.tri)} triangoli; '
          f'compenetrazioni iniziali {nas.penetrazioni()}', flush=True)
    nas._k = 0
    steps = int(round(durata / DT)); media_da = steps - int(round(0.1 / DT))
    acc = np.zeros_like(nas.X); na = 0
    t0 = time.time()
    for k in range(steps):
        nc = nas.passo()
        if k >= media_da:
            acc += nas.X; na += 1
        if log and k % log == 0:
            v = np.linalg.norm(nas.V, axis=1)
            print(f'  t={nas.t:.3f} s  contatti {nc:5d}  v mediana {np.median(v):6.2f}  max {v.max():7.1f} mm/s'
                  f'  z max {nas.X[:, 2].max():6.1f}  ({time.time() - t0:.0f} s)', flush=True)
            if salva:
                np.savez(salva, s=nas.s, hw=nas.hw, ht=nas.ht, X=nas.X.reshape(nas.n, 3, 3), t=nas.t)
    nas.X = acc / na
    print(f'  compenetrazioni finali {nas.penetrazioni()}', flush=True)
    return dict(s=nas.s, hw=nas.hw, ht=nas.ht, X=nas.X.reshape(nas.n, 3, 3))
