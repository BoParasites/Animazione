"""Regia del ciclo in 3D: un solo organismo al centro, sfondo nero, la camera gli gira attorno; ogni stadio
si trasforma nel successivo o ne esce come in natura.

frame(t) restituisce gli oggetti da disegnare, la camera e i dati per le scritte. Tutte le misure reali sono
in µm; k(t) è il numero di µm per unità del mondo, così l'organismo resta di dimensioni simili sullo schermo
mentre la barra di scala cambia.
"""
import math

import numpy as np

from . import cache
from . import cercaria as CE
from . import miracidio as M
from . import percorso as PC
from . import platelminta as PL
from . import redia as RD
from . import sporocisti as SP
from . import uovo as U
from .vr import Camera, Obj, crossfade, rotation

FPS = 30
T_TOTAL = 72.0
D_CAM = 330.0
FOV = 24.0
TURNS = 2

R0 = rotation((0, 1, 0), math.pi / 2)          # asse locale z (testa) -> x del mondo
R_EGG = rotation((0, 0, 1), 0.10) @ R0

BA = (np.array([-56.0, -26.0, -78.0]), np.array([56.0, 24.0, 78.0]), 0.6)
BB = (np.array([-50.0, -13.0, -78.0]), np.array([50.0, 13.0, 78.0]), 0.4)
# griglie che si incrociano devono avere la stessa forma: cercaria, giovane e J1 (BC); J1, J2 e adulto (BJ)
BC = (np.array([-56.0, -32.0, -78.0]), np.array([56.0, 24.0, 78.0]), 0.6)     # ventosa ventrale sporgente
BJ = (np.array([-50.0, -28.0, -78.0]), np.array([50.0, 26.0, 78.0]), 0.4)     # J1 più spessa di J2 e adulto

# chiavi dello sviluppo dell'uovo: (tau, embrione, vacuoli)
EGG_KEYS = [(0.0, 1, 0), (0.075, 1, 0), (0.15, 1, 0), (0.225, 1, 0), (0.30, 1, 0), (0.375, 1, 0), (0.45, 1, 0),
            (0.525, 1, 0), (0.60, 1, 0), (0.70, 1, 0), (0.80, 1, 0), (0.90, 1, 0.35), (1.0, 0, 1.0)]

# tempi (s)
# (la bozza da 144 s è stata dimezzata: tutti i tempi e le durate relative x 0,5)
TL = dict(
    egg_hold=0.6, egg_dev=5.2,             # sviluppo dell'embrione
    mir_in0=4.9, mir_in1=6.0,              # il miracidio compare, l'embrione sparisce
    cap0=6.15, cap1=6.375,                 # l'opercolo salta
    exit0=6.3, exit1=8.2,                  # il miracidio esce (exit1 ricalcolato dal moto)
    swim1=13.8,                            # fine del nuoto libero
    shed0=14.65, shed1=16.6,               # perde le placche
    spor0=16.3, spor1=17.9,                # diventa sporocisti
    sg1=19.8, sg2=21.8,                    # sporocisti: giovane -> media -> matura
    rx0=21.9, rx1=24.3,                    # una redia esce dalla parete
    rc1=25.6,                              # la redia arriva al centro
    rg1=28.3,                              # la redia è matura
    cx0=28.4, cx1=30.7,                    # una cercaria esce dal poro di nascita
    cc1=31.9,                              # la cercaria arriva al centro
    sw1=37.3,                              # nuoto
    td0=37.65, td1=39.75,                  # la coda si stacca e si allontana
    ct0=37.9, ct1=40.1,                    # il corpo si contrae
    cy0=38.8, cy1=41.5,                    # la cisti si forma
    ex0=45.8, ex1=48.8,                    # la giovane esce dal tappo
    jc1=50.2,                              # la giovane arriva al centro
    gr0=52.7, gr1=54.9, gr2=57.7, gr3=60.7,       # crescita: giovane -> J1 -> J2 -> adulto
    eg0=63.1, eg1=66.8,                    # uova dal poro genitale
    lp0=67.0,                              # zoom su un uovo e ritorno all'inizio
)

# µm per unità del mondo (lo zoom), chiavi interpolate in scala logaritmica
K_KEYS = [(0.0, 1.0), (TL['spor1'], 1.0), (TL['sg1'], 1.55), (TL['sg2'], 2.3), (TL['rx0'], 2.3), (TL['rx1'], 2.0),
          (TL['rc1'], 1.25), (TL['rg1'], 8.6), (TL['cx1'], 8.6), (TL['cc1'], 4.4), (TL['sw1'], 4.4), (TL['ct1'], 2.3),
          (TL['cy1'], 1.95), (TL['ex0'], 1.95), (TL['ex1'], 2.05), (TL['jc1'], 2.0), (TL['gr0'], 2.0),
          (TL['gr1'], 7.0), (TL['gr2'], 36.0), (TL['gr3'], 190.0), (TL['lp0'], 190.0), (T_TOTAL, 1.0)]

# µm per unità dei modelli
UM_SPOR = (1.0, 1.6, 2.46)            # sporocisti giovane, media, matura (~330 µm, stima)
UM_RED = (SP.EXIT_SCALE * 2.46, 1250.0 / 151.0)   # redia appena nata e matura (~1,25 mm, stima)
UM_CER = CE.UM                        # cercaria: corpo 280 µm (stima)
UM_FL = (CE.UM, 1000.0 / 150, 5000.0 / 150, 27000.0 / 150)   # giovane, J1 (~1 mm), J2 (~5 mm), adulto 27 mm


def sstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ramp(t, a, b):
    return sstep((t - a) / (b - a))


def lerp(a, b, w):
    return a + (b - a) * w


def rlerp(Ra, Rb, w):
    """Interpolazione sferica fra due rotazioni."""
    Rr = Ra.T @ Rb
    c = (np.trace(Rr) - 1) / 2
    ang = math.acos(min(1.0, max(-1.0, c)))
    if ang < 1e-6:
        return Ra.copy()
    ax = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])
    nrm = np.linalg.norm(ax)
    if nrm < 1e-9:
        # 180 gradi: asse dall'autovettore
        w_, v_ = np.linalg.eigh(Rr + Rr.T)
        ax = v_[:, -1]
    else:
        ax = ax / nrm
    return Ra @ rotation(ax, ang * w)


def mat_mix(m1, m2, w):
    out = {}
    for k in set(m1) | set(m2):
        a = m1.get(k, m2.get(k))
        b = m2.get(k, m1.get(k))
        if isinstance(a, tuple) or isinstance(b, tuple):
            out[k] = tuple(float(x) for x in (np.asarray(a, float) * (1 - w) + np.asarray(b, float) * w))
        else:
            out[k] = float(a) * (1 - w) + float(b) * w
    return out


def integrate(ts, v):
    """Integrale cumulativo (trapezi) di v campionata sui tempi ts."""
    return np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(ts))])


# ----------------------------------------------------------------------------- risorse
class Assets:
    def __init__(self):
        self._g = {}

    def _get(self, name, fn, kind='grid'):
        if name not in self._g:
            self._g[name] = (cache.grid if kind == 'grid' else cache.obj)(name, fn)
        return self._g[name]

    def drop(self, keep):
        for k in list(self._g):
            if k not in keep:
                del self._g[k]

    def egg(self, i):
        tau, emb, vac = EGG_KEYS[i]
        return self._get('egg%02d' % i, lambda: U.EggContent().build(tau, embryo_fade=emb, vacuoles=vac))

    def cap(self):
        return self._get('egg_cap', U.EggContent.cap)

    def mir(self):
        return self._get('mir', M.Miracidium, 'obj')

    def spor(self, k):
        return self._get('spor%d' % k, lambda: SP.build(self.mir(), k))

    def redia(self):
        return self._get('redia', RD.Redia, 'obj')

    def fluke(self, name):
        p, bb = dict(cerc=(PL.CERC, BC), juv=(PL.JUV, BC), contr=(PL.CONTR, BA), j1a=(PL.J1, BC),
                     j1b=(PL.J1, BJ), j2=(PL.J2, BJ), adult=(PL.ADULT, BJ))[name]
        return self._get('fl_' + name, lambda: PL.build(p, *bb))

    def tail(self):
        return self._get('tail', CE.tail_grid)

    def cyst(self):
        return self._get('cyst', CE.cyst_grid)


# ----------------------------------------------------------------------------- regia
class Scene:
    def __init__(self, assets=None):
        self.A = assets or Assets()
        self._mir_track()

    # --------------------------------------------------------------- camera
    @staticmethod
    def camera(t, target=(0, 0, 0)):
        th = 0.55 + 2 * math.pi * TURNS * t / T_TOTAL
        el = 0.30 + 0.08 * math.sin(2 * math.pi * t / (T_TOTAL / 2) + 0.4)
        tg = np.asarray(target, float)
        pos = tg + D_CAM * np.array([math.sin(th) * math.cos(el), math.sin(el), math.cos(th) * math.cos(el)])
        return Camera(pos, tg, fov=FOV)

    # --------------------------------------------------------------- miracidio: percorso e velocità
    def _mir_track(self):
        """Ascissa della testa lungo l'asse dell'uovo durante la schiusa, poi nuoto libero (spazio dell'acqua)."""
        ts = np.arange(0, 40.0, 0.005)
        v = np.zeros_like(ts)
        for i, t in enumerate(ts):
            if t < TL['exit0']:
                v[i] = 0
            else:
                # parte piano (la parte larga passa l'opercolo), poi scivola fuori e nuota
                x = t - TL['exit0']
                ve = 144.0 * sstep(x / 0.8) * (1 - 0.3 * math.exp(-((x - 0.45) / 0.2) ** 2))
                v[i] = lerp(ve, 68.0, ramp(t, TL['exit0'] + 1.6, TL['exit0'] + 2.6)) * (1 - ramp(t, TL['swim1'] - 0.75, TL['swim1'] + 0.3))
        self.mt = ts
        self.mv = v
        self.ms = 60.0 + integrate(ts, v)      # ascissa della testa (uovo: s = z)
        # fuori del tutto quando la coda ha superato l'opercolo e la strozzatura
        i1 = int(np.argmax(self.ms - (M.L / 2 + 14 + M.L / 2) >= U.Z_OP + 26.0))
        TL['exit1'] = float(ts[i1])
        # dopo l'uscita: orientamento e posizione nell'acqua
        t_out = TL['exit1']
        i_out = int(round(t_out / 0.005))
        s_out = self.ms[i_out]
        self.m_out = (t_out, s_out)
        R_t = [self._mir_dir(t) for t in ts]
        ez = np.array([R[:, 2] for R in R_t])
        p0 = R_EGG @ np.array([0, 0, s_out - M.L / 2])
        cum = np.zeros((len(ts), 3))
        cum[1:] = np.cumsum(0.5 * (v[1:, None] * ez[1:] + v[:-1, None] * ez[:-1]) * np.diff(ts)[:, None], axis=0)
        pos = p0 + cum - cum[i_out]
        self.mpos = pos

    @staticmethod
    def _mir_dir(t):
        return rlerp(R_EGG, R0, ramp(t, TL['exit1'], TL['exit1'] + 1.5))

    def _mi(self, t):
        return int(np.clip(round(t / 0.005), 0, len(self.mt) - 1))

    def mir_spin(self, t):
        """Rotazione attorno all'asse lungo (rad): ~1,5 giri/s in acqua (stima)."""
        ts = self.mt
        w = 2 * math.pi * 1.5 * np.array([ramp(x, TL['exit1'], TL['exit1'] + 0.75) * (1 - ramp(x, TL['swim1'] - 0.5, TL['shed0']))
                                         for x in ts[::20]])
        if not hasattr(self, '_spin'):
            self._spin = (ts[::20], integrate(ts[::20], w))
        return float(np.interp(t, *self._spin))

    @staticmethod
    def cil_phase(t):
        return 2 * math.pi * 2.2 * t

    # --------------------------------------------------------------- uovo
    def egg_index(self, t):
        """Coppia di chiavi e peso dello sviluppo."""
        if t < TL['mir_in0']:
            tau = 0.9 * min(1.0, max(0.0, (t - TL['egg_hold']) / (TL['egg_dev'] - TL['egg_hold'])))
            taus = [k[0] for k in EGG_KEYS[:-1]]
            i = int(np.clip(np.searchsorted(taus, tau, side='right') - 1, 0, len(taus) - 2))
            w = (tau - taus[i]) / (taus[i + 1] - taus[i])
            return i, min(max(w, 0.0), 1.0)
        n = len(EGG_KEYS)
        return n - 2, ramp(t, TL['mir_in0'], TL['mir_in1'])

    def egg_objs(self, t, Rw, Tw, S, fade=1.0, cap_ang=0.0):
        i, w = self.egg_index(t)
        m = dict(U.EGG_MAT, fade=fade)
        if w < 0.002:
            objs = [Obj(self.A.egg(i), m, R=Rw, T=Tw, S=S)]
        elif w > 0.998:
            objs = [Obj(self.A.egg(i + 1), m, R=Rw, T=Tw, S=S)]
        else:
            objs = crossfade(self.A.egg(i), self.A.egg(i + 1), w, m, R=Rw, T=Tw, S=S)
        Rc, Tc = U.cap_pose(cap_ang, Rw, Tw, S)
        objs.append(Obj(self.A.cap(), dict(U.CAP_MAT, fade=fade), R=Rc, T=Tc, S=S))
        return objs

    # --------------------------------------------------------------- miracidio nell'uovo e schiusa
    EGG_PATH = PC.Path([(0, 0, -400.0), (0, 0, 600.0)])

    def mir_hatch_spine(self, t):
        s_head = float(self.ms[self._mi(t)]) + 400.0      # il percorso parte da z = -400
        zop = U.Z_OP + 400.0

        def comp(s):
            return PC.soft_step(s, zop - 14, zop + 2, 0.88, 1.0)

        def squeeze(s):
            base = PC.soft_step(s, zop - 14, zop + 2, 0.94, 1.0)
            p = PC.pinch(s, zop + 1.0, 0.26, 8.0)
            return base * p, base * p
        sp, s = PC.follow(self.EGG_PATH, np.linspace(-M.L / 2 - 14, M.L / 2 + 14, 90), M.L / 2, s_head,
                          comp=comp, squeeze=squeeze)
        return sp, s

    # --------------------------------------------------------------- fotogramma
    def frame(self, t):
        if t < TL['exit1']:
            return self._seg_egg(t)
        if t < TL['shed0'] - 0.05:
            return self._seg_mir(t)
        if t < TL['spor1']:
            return self._seg_shed(t)
        if t < TL['rc1']:
            return self._seg_spor(t)
        if t < TL['cc1']:
            return self._seg_redia(t)
        if t < TL['ex0']:
            return self._seg_cerc(t)
        if t < TL['jc1']:
            return self._seg_excyst(t)
        if t < TL['lp0']:
            return self._seg_fluke(t)
        return self._seg_loop(t)

    @staticmethod
    def k_of(t):
        ts = [a for a, _ in K_KEYS]
        i = int(np.clip(np.searchsorted(ts, t, side='right') - 1, 0, len(ts) - 2))
        (t0, k0), (t1, k1) = K_KEYS[i], K_KEYS[i + 1]
        w = sstep((t - t0) / (t1 - t0)) if t1 > t0 else 1.0
        return math.exp(lerp(math.log(k0), math.log(k1), w))

    # 0: uovo, sviluppo e schiusa (spazio dell'acqua: uovo nell'origine)
    def _seg_egg(self, t):
        cap_ang = 1.95 * (1 - (1 - min(1.0, max(0.0, (t - TL['cap0']) / (TL['cap1'] - TL['cap0'])))) ** 3)
        focus = self._focus(t)
        Tw = -focus
        objs = self.egg_objs(t, R_EGG, Tw, 1.0, 1.0, cap_ang)
        if t >= TL['mir_in0']:
            fade = ramp(t, TL['mir_in0'], TL['mir_in1'])
            sp, _ = self.mir_hatch_spine(t)
            # nell'uovo le ciglia battono piano; fuori a pieno ritmo
            cw = self.cil_phase(t) * (0.35 + 0.65 * ramp(t, TL['exit0'], TL['exit1']))
            objs += self.A.mir().objects(sp, R_EGG, Tw, 1.0, cilw=cw, fade=fade)
        return dict(objs=objs, cam=self.camera(t), k=1.0, water=1.0, focus=focus, stage='uovo')

    def _focus(self, t):
        """Punto dell'acqua al centro dell'inquadratura: l'uovo, poi il miracidio."""
        w = ramp(t, TL['exit0'] + 0.3, TL['exit1'] + 0.7)
        if w <= 0:
            return np.zeros(3)
        return w * self.mpos[self._mi(t)] if t >= TL['exit1'] else w * (R_EGG @ np.array([0, 0, float(self.ms[self._mi(t)]) - M.L / 2]))

    # 1: miracidio libero
    def _seg_mir(self, t):
        focus = self._focus(t)
        mp = self.mpos[self._mi(t)]
        Rm = self._mir_dir(t) @ rotation((0, 0, 1), self.mir_spin(t))
        bw = ramp(t, TL['exit1'], TL['exit1'] + 0.5) * (1 - ramp(t, TL['swim1'] - 0.5, TL['swim1']))
        sp = M.straight(bend=2.5 * bw * math.sin(2 * math.pi * 0.7 * t), ph=0.3)
        objs = self.A.mir().objects(sp, Rm, mp - focus, 1.0, cilw=self.cil_phase(t))
        # l'uovo vuoto resta indietro
        fe = 1 - ramp(t, TL['exit1'] + 1.0, TL['exit1'] + 2.5)
        if fe > 0.01:
            objs += self.egg_objs(t, R_EGG, -focus, 1.0, fe, 1.95)
        return dict(objs=objs, cam=self.camera(t), k=1.0, water=1.0, focus=focus, stage='miracidio')

    # 2: nella lumaca perde le placche e diventa sporocisti
    def _seg_shed(self, t):
        focus = self._focus(t)
        mp = self.mpos[self._mi(t)]
        Rm = self._mir_dir(t) @ rotation((0, 0, 1), self.mir_spin(t))
        mir = self.A.mir()
        sp = M.straight()
        T = mp - focus
        water = 1 - ramp(t, TL['swim1'] - 0.5, TL['shed0'])
        if t < TL['shed0']:
            return dict(objs=mir.objects(sp, Rm, T, 1.0, cilw=self.cil_phase(t)), cam=self.camera(t), k=1.0,
                        water=water, focus=focus, stage='miracidio')
        rng = np.random.default_rng(12)
        plates = []
        for i, p in enumerate(mir.plates):
            # prima le placche anteriori (l'apice è attaccato al tessuto della lumaca)
            td = TL['shed0'] + 0.075 + (TL['shed1'] - TL['shed0'] - 0.8) * (p['tier'] / 4.0) + rng.uniform(0, 0.225)
            tau = max(0.0, t - td)
            if tau <= 0:
                plates.append(1.0)
                continue
            amp = 1 - sstep(tau / 1.5)
            dist = 26.0 * tau ** 1.5
            ax = rng.normal(size=3)
            dR = rotation(ax, 1.2 * tau * (0.6 + 0.4 * rng.uniform()))
            dT = p['normal'] * dist + np.array([0, 0, -8.0 * tau])
            plates.append((amp, dR, dT))
        ws = ramp(t, TL['spor0'], TL['spor1'])
        if ws <= 0.0:
            objs = mir.objects(sp, Rm, T, 1.0, cilw=self.cil_phase(t), plates=plates)
        else:
            objs = mir.objects(sp, Rm, T, 1.0, cilw=self.cil_phase(t), plates=plates)[1:]
            mm = mat_mix(M.MIR_BODY, SP.SPOR_MAT, ws)
            objs = crossfade(mir.body, self.A.spor(0), ws, mm, spine=sp, R=Rm, T=T, S=1.0) + objs
        return dict(objs=objs, cam=self.camera(t), k=1.0, water=water, focus=focus,
                    stage='sporocisti' if ws > 0.5 else 'miracidio')


# ----------------------------------------------------------------------------- utilità di posa
def pivot_move(R, T, S, c, Q, d=(0, 0, 0)):
    """Rotazione locale Q attorno al punto locale c e spostamento locale d per un oggetto (R, T, S)."""
    c = np.asarray(c, float)
    return R @ Q, T + R @ (S * (c - Q @ c + np.asarray(d, float)))


def path_crossing(path, grid, scale, s_from, s_to, n=2000):
    """Prima ascissa (nelle unità del percorso) dove il percorso esce dalla superficie della griglia;
    scale: unità della griglia per unità del percorso."""
    ss = np.linspace(s_from, s_to, n)
    P = path.at(ss) * scale
    o, h = grid.origin, grid.h
    idx = np.round((P - o) / h).astype(int)
    lim = np.array([grid.nx, grid.ny, grid.nz]) - 1
    ok = np.all((idx >= 0) & (idx <= lim), axis=1)
    d = np.full(n, 1e3)
    d[ok] = grid.data[idx[ok, 2], idx[ok, 1], idx[ok, 0], 0]
    inside = d < 0
    i0 = int(np.argmax(inside)) if inside.any() else 0
    out = np.nonzero(~inside[i0:])[0]
    return float(ss[i0 + out[0]]) if len(out) else float(ss[-1])


def theta_cam(t):
    return 0.55 + 2 * math.pi * TURNS * t / T_TOTAL


def axis_yaw(R):
    """Imbardata (attorno a y del mondo) dell'asse lungo (z locale) di R."""
    a = R[:, 2]
    return math.atan2(-a[2], a[0])


def side_yaw(t, near, off=0.0):
    """Imbardata che al tempo t mette l'asse lungo di traverso alla camera (più off), la più vicina a near."""
    y = theta_cam(t) + off
    return y + round((near - y) / math.pi) * math.pi


def face_roll(Rbase, n_local, cam, tilt=0.0):
    """Rotazione attorno a z locale che volta n_local verso la camera, meno tilt."""
    c = cam.pos / np.linalg.norm(cam.pos)
    best, ang = -1e9, 0.0
    for a in np.linspace(0, 2 * math.pi, 360, endpoint=False):
        v = float((Rbase @ rotation((0, 0, 1), a) @ np.asarray(n_local, float)) @ c)
        if v > best:
            best, ang = v, a
    return ang - tilt


def closest_roll(Rbase, Rref):
    """Rotazione attorno a z locale che avvicina di più Rbase a Rref."""
    a = np.linspace(0, 2 * math.pi, 720, endpoint=False)
    tr = [np.trace(Rref.T @ Rbase @ rotation((0, 0, 1), x)) for x in a]
    return float(a[int(np.argmax(tr))])


def rot_deg(Ra, Rb):
    return math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(Ra.T @ Rb) - 1) / 2))))


def best_roll(Rbase, vec_local, cam, prefer_up=0.35):
    """Rotazione attorno all'asse z locale che porta vec_local il più possibile di lato alla camera."""
    best, ang = -1e9, 0.0
    for a in np.linspace(0, 2 * math.pi, 144, endpoint=False):
        v = Rbase @ rotation((0, 0, 1), a) @ vec_local
        sc = (1 - abs(float(v @ cam.fwd))) + prefer_up * float(v @ cam.up)
        if sc > best:
            best, ang = sc, a
    return ang


def fluke_spine(t, amp=1.0, bend=1.0, n=91):
    """Spina dei distomi: onda di accorciamento-allungamento (andatura da sanguisuga) e un lieve ondeggiare."""
    zr = np.linspace(-80.0, 80.0, n)
    st = 1 + 0.09 * amp * np.sin(2 * math.pi * 0.45 * t - 0.045 * zr)
    zz = np.concatenate([[0.0], np.cumsum(np.diff(zr) * 0.5 * (st[1:] + st[:-1]))])
    zz -= zz[n // 2]
    lat = bend * amp * 4.5 * np.sin(2 * math.pi * 0.22 * t + 0.035 * zr) * (zr / 80.0)
    up = bend * amp * 2.0 * np.sin(2 * math.pi * 0.17 * t + 1.3) * (zr / 80.0) ** 2
    sx = 1 / np.sqrt(st)
    return make_spine(np.stack([lat, up, zz], 1), zr, sx=sx, sy=sx)


from .vr import make_spine  # noqa: E402


def _seg_methods():
    """Segmenti dalla sporocisti in poi (aggiunti alla classe Scene)."""

    # ------------------------------------------------------------- sporocisti e uscita della redia
    def _spor_setup(self):
        if hasattr(self, '_sp'):
            return self._sp
        R_S = self._mir_dir(TL['shed0']) @ rotation((0, 0, 1), self.mir_spin(TL['shed0']))
        ax = SP.EXIT_DIR / np.linalg.norm(SP.EXIT_DIR)
        tm = 0.5 * (TL['rx0'] + TL['rx1'])
        roll = best_roll(R_S, ax, self.camera(tm))
        q = SP.EXIT_SCALE
        ctrl = np.array([(3, 1, -90), (3, 1, -30), (4, 1, 8), SP.EXIT_C + ax * 14, SP.EXIT_C + ax * 22,
                         SP.EXIT_C + ax * 32, SP.EXIT_C + ax * 60]) / q
        path = PC.Path(ctrl)
        # testa della redia all'inizio: vicino al terzo punto
        s0 = float(path.s[np.argmin(np.linalg.norm(path.P - ctrl[2], axis=1))])
        s_wall = path_crossing(path, self.A.spor(2), q, s0 - 60, s0 + 200)
        L = 151.0
        self._sp = dict(R_S=R_S, roll=roll, path=path, s0=s0, s_wall=s_wall, s_out=s_wall + L + 9 + 30, L=L)
        return self._sp

    def _spor_R(self, t):
        sp = self._spor_setup()
        return sp['R_S'] @ rotation((0, 0, 1), sp['roll'] * ramp(t, TL['spor1'], TL['rx0'] - 0.25))

    def _spor_um(self, t):
        if t < TL['sg1']:
            i, w = 0, ramp(t, TL['spor1'], TL['sg1'])
        else:
            i, w = 1, ramp(t, TL['sg1'], TL['sg2'])
        return i, w, math.exp(lerp(math.log(UM_SPOR[i]), math.log(UM_SPOR[i + 1]), w))

    def _redia_exit_spine(self, t):
        sp = self._spor_setup()
        u = ramp(t, TL['rx0'], TL['rx1'])
        # lento finché la parte larga passa la parete, poi scivola fuori
        u = 0.5 * u + 0.5 * u ** 2
        s_head = lerp(sp['s0'], sp['s_out'], u)
        sw = sp['s_wall']

        def squeeze(s):
            pz = PC.pinch(s, sw, 0.30, 9.0)
            return pz, pz
        zr = np.linspace(-80.0, 80.0, 91)
        per = 1 + 0.05 * np.sin(0.075 * zr - 2.4 * t)
        spn, ss = PC.follow(sp['path'], zr, 75.5, s_head, squeeze=squeeze, n0=(0.0, 1.0, 0.0), sx_extra=per)
        return spn, s_head

    def _seg_spor(self, t):
        sp = self._spor_setup()
        k = self.k_of(t)
        Rs = self._spor_R(t)
        i, w, um = self._spor_um(t)
        if t >= TL['sg2']:
            i, w = 1, 1.0
        straight = M.straight()
        objs = []
        # la redia: compare nella sporocisti matura, poi esce
        q = SP.EXIT_SCALE
        um_r = um * q
        focus = np.zeros(3)
        fade_s = 1.0
        R_red = None
        if t > TL['sg1'] + 0.3:
            rd = self.A.redia()
            if t < TL['rx1']:
                spn, s_head = self._redia_exit_spine(t)
                fr = ramp(t, TL['sg1'] + 0.3, TL['sg2'])
                objs.append(Obj(rd.young, dict(RD.REDIA_MAT, fade=fr), spine=spn, R=Rs, T=np.zeros(3), S=um_r / k))
                c_r = Rs @ (um_r * spn[45, 0:3].astype(float))
                wf = ramp(t, TL['rx0'] + 0.75, TL['rc1'])
                focus = wf * c_r
                R_red = Rs
            else:
                R1, O = self._red_R1()
                c1 = um_r * O
                tt = t - TL['rx1']
                drift = um_r * 36.0 * (tt - 0.5 * tt * tt / (TL['rc1'] - TL['rx1']))
                c_r = c1 + R1[:, 2] * drift
                R_red = self._red_R(t)
                crawl = 0.6 * ramp(t, TL['rx1'], TL['rc1'])
                spn = RD.spine(t, crawl=crawl, n=91)
                wf = ramp(t, TL['rx0'] + 0.75, TL['rc1'])
                focus = lerp(np.zeros(3), c_r, wf)
                objs.append(Obj(rd.young, RD.REDIA_MAT, spine=spn, R=R_red, T=(c_r - focus) / k, S=um_r / k))
                fade_s = 1 - ramp(t, TL['rx1'] + 0.15, TL['rc1'])
        # carve: il foro nella parete mentre passa la redia
        carve = None
        if TL['rx0'] <= t <= TL['rx1'] + 0.25:
            s_head = self._redia_exit_spine(min(t, TL['rx1']))[1]
            sw = sp['s_wall']
            op = ramp(s_head - sw, -10, 4) * (1 - ramp(s_head - sp['L'] - sw, 4, 16))
            if op > 0.01:
                c = sp['path'].at(np.array([sw]))[0] * q
                carve = (float(c[0]), float(c[1]), float(c[2]), 7.5 * op)
        ms = dict(SP.SPOR_MAT, fade=fade_s)
        Ts = (np.zeros(3) - focus) / k
        if fade_s > 0.005:
            if w < 0.002:
                objs.append(Obj(self.A.spor(i), ms, spine=straight, R=Rs, T=Ts, S=um / k, carve=carve))
            elif w > 0.998:
                objs.append(Obj(self.A.spor(i + 1), ms, spine=straight, R=Rs, T=Ts, S=um / k, carve=carve))
            else:
                objs += crossfade(self.A.spor(i), self.A.spor(i + 1), w, ms, spine=straight, R=Rs, T=Ts, S=um / k)
        return dict(objs=objs, cam=self.camera(t), k=k, water=0.0, focus=focus, stage='sporocisti' if t < TL['rx1'] else 'redia')

    # ------------------------------------------------------------- redia, uscita della cercaria
    def _red_R1(self):
        """Posa della redia appena uscita dalla sporocisti: (rotazione, centro in unità della redia)."""
        if not hasattr(self, '_rr1'):
            spn1, _ = self._redia_exit_spine(TL['rx1'])
            Re, O = PC.straight_pose(spn1)
            Rs = self._spor_R(TL['rx1'])
            self._rr1 = (Rs @ Re, Rs @ O)
        return self._rr1

    def _red_R0(self):
        """Orientamento della redia al centro: di traverso alla camera e col poro di nascita di lato
        mentre esce la cercaria."""
        if not hasattr(self, '_rr0'):
            tm = 0.5 * (TL['cx0'] + TL['cx1'])
            R1, _ = self._red_R1()
            Rb = rotation((0, 1, 0), side_yaw(tm, axis_yaw(R1), -0.2)) @ R0
            # poro di lato alla camera, in alto o in basso: quello che richiede meno rotazione
            cands = [Rb @ rotation((0, 0, 1), best_roll(Rb, RD.PORE_DIR, self.camera(tm), pu)) for pu in (0.35, -0.35)]
            self._rr0 = min(cands, key=lambda Rc: rot_deg(R1, Rc))
        return self._rr0

    def _red_R(self, t):
        R1, _ = self._red_R1()
        return rlerp(R1, self._red_R0(), ramp(t, TL['rx1'], TL['cx0'] - 0.4))

    def _red_um(self, t):
        w = ramp(t, TL['rc1'], TL['rg1'])
        return w, math.exp(lerp(math.log(UM_RED[0]), math.log(UM_RED[1]), w))

    def _cerc_setup(self):
        if hasattr(self, '_cs'):
            return self._cs
        rd = self.A.redia()
        q = UM_CER / UM_RED[1]
        pore = np.asarray(rd.pore, float)
        dirv = np.array([1.0, 0.0, 0.45])
        dirv /= np.linalg.norm(dirv)
        q4 = np.array([pore[0] + 1.5, 0, pore[2] + 1.5])
        ctrl = np.array([(-1, 0, -95), (-1, 0, -40), (1.5, 0, 10), (6, 0, 36), q4, q4 + dirv * 3,
                         q4 + dirv * 40, q4 + dirv * 80]) / q
        path = PC.Path(ctrl)
        s0 = float(path.s[np.argmin(np.linalg.norm(path.P - ctrl[3], axis=1))])
        s_pore = path_crossing(path, rd.mature, q, s0 - 100, s0 + 300)
        L = 75.0 + 379.0
        self._cs = dict(q=q, path=path, s0=s0, s_pore=s_pore, s_out=s_pore + L + 30, L=L)
        return self._cs

    def _cerc_exit_spine(self, t):
        cs = self._cerc_setup()
        u = ramp(t, TL['cx0'], TL['cx1'])
        u = 0.45 * u + 0.55 * u ** 2
        s_head = lerp(cs['s0'], cs['s_out'], u)
        sp_ = cs['s_pore']

        def squeeze(s):
            pz = PC.pinch(s, sp_, 0.38, 14.0)
            return pz, pz
        zr = np.linspace(CE.Z0 - CE.TAIL_L - 4, 80.0, 150)
        spn, _ = PC.follow(cs['path'], zr, 75.0, s_head, squeeze=squeeze, n0=(0.0, 1.0, 0.0))
        return spn, s_head

    def _seg_redia(self, t):
        k = self.k_of(t)
        rd = self.A.redia()
        w, um = self._red_um(t)
        Rr = self._red_R(t)
        objs = []
        focus = np.zeros(3)
        fade_r = 1.0
        cs = None
        # durante l'uscita della cercaria la redia sta dritta (il poro non si sposta)
        crawl = 0.6 * (1 - ramp(t, TL['cx0'] - 0.6, TL['cx0']))
        spr = RD.spine(t, crawl=crawl, n=91)
        if t > TL['rg1'] - 2.0:
            cs = self._cerc_setup()
            body, tail = self.A.fluke('cerc'), self.A.tail()
            # la cercaria si sviluppa dentro la redia: cresce con lei fino a quando la redia è matura
            g = um / UM_RED[1]
            sc = UM_CER * g / k
            fc = ramp(t, TL['rg1'] - 2.0, TL['rg1'] - 0.25)
            if t < TL['cx1']:
                spn, s_head = self._cerc_exit_spine(t)
                Rc, Tc = Rr, np.zeros(3)
                c_c = Rr @ (UM_CER * g * spn[np.argmin(np.abs(spn[:, 12] + 110)), 0:3].astype(float))
                focus = ramp(t, TL['cx0'] + 0.75, TL['cc1']) * c_c
                objs.append(Obj(body, dict(PL.FLUKE_MAT, fade=fc), spine=spn, R=Rc, T=(Tc - focus) / k, S=sc))
                objs.append(Obj(tail, dict(CE.TAIL_MAT, fade=fc), spine=spn, R=Rc, T=(Tc - focus) / k, S=sc))
            else:
                R1, c1 = self._cer_R1()
                Rc = self._cer_R(t)
                amp = ramp(t, TL['cx1'] - 0.15, TL['cc1'])
                spn = CE.swim_spine(t - TL['cx1'], amp=amp)
                # punto di inquadratura: fra corpo e coda
                fz = np.array([0.0, 0.0, -110.0])
                c_f = c1 + Rc @ (UM_CER * fz)
                focus = lerp(np.zeros(3), c_f, ramp(t, TL['cx0'] + 0.75, TL['cc1']))
                objs.append(Obj(body, PL.FLUKE_MAT, spine=spn, R=Rc, T=(c1 - focus) / k, S=sc))
                objs.append(Obj(tail, CE.TAIL_MAT, spine=spn, R=Rc, T=(c1 - focus) / k, S=sc))
                fade_r = 1 - ramp(t, TL['cx1'] + 0.1, TL['cc1'])
        carve = None
        if cs is not None and TL['cx0'] <= t <= TL['cx1'] + 0.25:
            s_head = self._cerc_exit_spine(min(t, TL['cx1']))[1]
            op = ramp(s_head - cs['s_pore'], -20, 6) * (1 - ramp(s_head - cs['L'] - cs['s_pore'], 4, 30))
            if op > 0.01:
                c = cs['path'].at(np.array([cs['s_pore']]))[0] * cs['q']
                carve = (float(c[0]), float(c[1]), float(c[2]), 5.0 * op)
        if fade_r > 0.005:
            mr = dict(RD.REDIA_MAT, fade=fade_r)
            Tr = (np.zeros(3) - focus) / k
            if w < 0.002:
                objs.append(Obj(rd.young, mr, spine=spr, R=Rr, T=Tr, S=um / k, carve=carve))
            elif w > 0.998:
                objs.append(Obj(rd.mature, mr, spine=spr, R=Rr, T=Tr, S=um / k, carve=carve))
            else:
                objs += crossfade(rd.young, rd.mature, w, mr, spine=spr, R=Rr, T=Tr, S=um / k)
        return dict(objs=objs, cam=self.camera(t), k=k, water=0.0, focus=focus,
                    stage='cercaria' if t > TL['cx1'] else 'redia')

    # ------------------------------------------------------------- cercaria: nuoto, incistamento, metacercaria
    def _cer_R1(self):
        """Posa della cercaria appena uscita dalla redia: (rotazione, centro in µm)."""
        if not hasattr(self, '_cr1'):
            spn1, _ = self._cerc_exit_spine(TL['cx1'])
            Re, O = PC.straight_pose(spn1)
            Rr = self._red_R(TL['cx1'])
            self._cr1 = (Rr @ Re, Rr @ (UM_CER * O))
        return self._cr1

    def _cer_R0(self):
        """Di traverso alla camera quando perde la coda."""
        if not hasattr(self, '_cr0'):
            R1, _ = self._cer_R1()
            Rb = rotation((0, 1, 0), side_yaw(TL['td0'] + 0.85, axis_yaw(R1), 0.25)) @ R0
            self._cr0 = Rb @ rotation((0, 0, 1), closest_roll(Rb, R1))
        return self._cr0

    def _cer_R(self, t):
        R1, _ = self._cer_R1()
        wob = 0.25 * math.sin(2 * math.pi * t / 23.0) * ramp(t, TL['cx1'], TL['cc1']) * (1 - ramp(t, TL['sw1'] - 1.0, TL['ct1']))
        return rlerp(R1, self._cer_R0(), ramp(t, TL['cx1'], TL['cx1'] + 3.0)) @ rotation((0, 0, 1), wob)

    def _seg_cerc(self, t):
        k = self.k_of(t)
        sc = UM_CER / k
        body, tail = self.A.fluke('cerc'), self.A.tail()
        R = self._cer_R(t)
        # inquadratura: da fra corpo e coda (nuoto) al centro del corpo (cisti)
        fz = lerp(-110.0, 0.0, ramp(t, TL['td0'], TL['ct1']))
        amp = ramp(t, TL['cx1'] - 0.15, TL['cc1']) * (1 - ramp(t, TL['sw1'] - 0.4, TL['td0']))
        objs = []
        if t < TL['td0']:
            spn = CE.swim_spine(t - TL['cx1'], amp=amp)
            T = R @ np.array([0, 0, -fz * sc])
            objs.append(Obj(body, PL.FLUKE_MAT, spine=spn, R=R, T=T, S=sc))
            objs.append(Obj(tail, CE.TAIL_MAT, spine=spn, R=R, T=T, S=sc))
            return dict(objs=objs, cam=self.camera(t), k=k, water=ramp(t, TL['cx1'], TL['cc1']), focus=np.zeros(3),
                        stage='cercaria')
        # contrazione del corpo, che perde le cellule cistogene (la cisti si forma col loro secreto)
        wc = ramp(t, TL['ct0'], TL['ct1'])
        con = (1.0, 1.0 + 0.9 * wc, 1.0 - 0.45 * wc)
        spb = CE.swim_spine(0.0, amp=0.0, contract=con)
        T = R @ np.array([0, 0, -fz * sc])
        mat = PL.FLUKE_MAT
        if wc < 0.002:
            objs.append(Obj(body, mat, spine=spb, R=R, T=T, S=sc))
        else:
            objs += crossfade(body, self.A.fluke('juv'), wc, mat, spine=spb, R=R, T=T, S=sc)
        # la coda staccata si allontana dimenandosi e sparisce
        tau = t - TL['td0']
        ft = 1 - ramp(t, TL['td0'] + 0.75, TL['td1'])
        if ft > 0.005:
            spt = CE.swim_spine(t - TL['cx1'], amp=0.8 * math.exp(-tau / 0.8) * min(1.0, tau / 0.2), freq=4.0)
            ax = np.array([0.3, 1.0, 0.2])
            Rt, Tt = pivot_move(R, T, sc, (0, 0, CE.Z0 - CE.TAIL_L / 2), rotation(ax, 0.7 * tau),
                                (0, -28.0 * tau, -120.0 * tau - 100.0 * tau * tau))
            objs.append(Obj(tail, dict(CE.TAIL_MAT, fade=ft), spine=spt, R=Rt, T=Tt, S=sc))
        # cisti
        fcy = ramp(t, TL['cy0'], TL['cy1'])
        if fcy > 0.003:
            Rcy = R @ rotation((1, 0, 0), -math.pi / 2)
            g = 0.88 + 0.12 * fcy
            objs.append(Obj(self.A.cyst(), dict(CE.CYST_MAT, fade=fcy), R=Rcy, T=T, S=sc * g))
        stage = 'metacercaria' if t > TL['cy1'] - 0.5 else 'cercaria'
        return dict(objs=objs, cam=self.camera(t), k=k, water=1.0, focus=np.zeros(3), stage=stage)

    # ------------------------------------------------------------- excistamento
    EX_PATH = PC.Path([(0, 0, -600.0), (0, 0, 800.0)])

    def _juv_exit_spine(self, t):
        z_plug = 48.0
        u = ramp(t, TL['ex0'] + 0.45, TL['ex1'])
        u = 0.4 * u + 0.6 * u ** 2
        s0 = 0.55 * 75.0 + 600.0
        s1 = z_plug + 600.0 + 75.0 + 75.0 + 25.0
        s_head = lerp(s0, s1, u)
        zp = z_plug + 600.0

        def comp(s):
            return PC.soft_step(s, zp - 8, zp + 8, 0.55, 1.0)

        def squeeze(s):
            pz = PC.pinch(s, zp + 2, 0.42, 9.0)
            return PC.soft_step(s, zp - 8, zp + 8, 1.0, 1.0) * pz, PC.soft_step(s, zp - 8, zp + 8, 1.9, 1.0) * pz
        zr = np.linspace(CE.Z0 - CE.TAIL_L - 4, 80.0, 150)
        spn, _ = PC.follow(self.EX_PATH, zr, 75.0, s_head, comp=comp, squeeze=squeeze, n0=(1.0, 0.0, 0.0))
        return spn, s_head - 600.0

    def _seg_excyst(self, t):
        k = self.k_of(t)
        sc = UM_CER / k
        R = self._cer_R(t)
        juv = self.A.fluke('juv')
        objs = []
        Rcy = R @ rotation((1, 0, 0), -math.pi / 2)
        op = ramp(t, TL['ex0'], TL['ex0'] + 0.65)
        carve = (0.0, -49.0, 0.0, 15.0 * op) if op > 0.01 else None
        if t < TL['ex1']:
            spn, zh = self._juv_exit_spine(t)
            # la giovane si vede meglio a metà uscita: l'inquadratura la segue un poco
            c_j = R @ (UM_CER * spn[np.argmin(np.abs(spn[:, 12])), 0:3].astype(float))
            focus = 0.45 * ramp(t, TL['ex0'] + 1.0, TL['ex1']) * c_j
            Tj = (np.zeros(3) - focus) / k
            objs.append(Obj(juv, PL.FLUKE_MAT, spine=spn, R=R, T=Tj, S=sc))
            fade_c = 1.0
        else:
            R1, c1 = self._juv_R1()
            tt = t - TL['ex1']
            c_j = c1 + R1[:, 2] * UM_CER * 44.0 * (tt - 0.5 * tt * tt / (TL['jc1'] - TL['ex1']))
            Rj = self._juv_R(t)
            focus = lerp(0.45 * c1, c_j, ramp(t, TL['ex1'], TL['jc1']))
            amp = ramp(t, TL['ex1'], TL['jc1'])
            objs.append(Obj(juv, PL.FLUKE_MAT, spine=fluke_spine(t - TL['jc1'], amp=amp), R=Rj, T=(c_j - focus) / k, S=sc))
            fade_c = 1 - ramp(t, TL['ex1'] + 0.15, TL['jc1'])
        if fade_c > 0.005:
            objs.append(Obj(self.A.cyst(), dict(CE.CYST_MAT, fade=fade_c), R=Rcy, T=(np.zeros(3) - focus) / k, S=sc,
                            carve=carve))
        return dict(objs=objs, cam=self.camera(t), k=k, water=0.0, focus=focus,
                    stage='giovane' if t > TL['ex0'] + 1.25 else 'metacercaria')

    # ------------------------------------------------------------- giovane, crescita, adulto, uova
    def _juv_R1(self):
        if not hasattr(self, '_jr1'):
            spn1, _ = self._juv_exit_spine(TL['ex1'])
            Re, O = PC.straight_pose(spn1)
            R = self._cer_R(TL['ex1'])
            self._jr1 = (R @ Re, R @ (UM_CER * O))
        return self._jr1

    def _juv_R0(self):
        """La giovane al centro: di tre quarti."""
        if not hasattr(self, '_jr0'):
            R1, _ = self._juv_R1()
            Rb = rotation((0, 1, 0), side_yaw(TL['jc1'] + 1.3, axis_yaw(R1), 0.35)) @ R0
            self._jr0 = Rb @ rotation((0, 0, 1), closest_roll(Rb, R1))
        return self._jr0

    def _juv_R(self, t):
        R1, _ = self._juv_R1()
        return rlerp(R1, self._juv_R0(), ramp(t, TL['ex1'], TL['ex1'] + 2.5))

    def _lay_R(self):
        """L'adulto mentre depone: di traverso alla camera, col ventre (poro genitale) verso di essa."""
        if not hasattr(self, '_lr'):
            tm = 0.5 * (TL['eg0'] + TL['eg1'])
            Rb = rotation((0, 1, 0), side_yaw(tm, axis_yaw(self._juv_R0()), 0.15)) @ R0
            self._lr = Rb @ rotation((0, 0, 1), face_roll(Rb, (0, -1, 0), self.camera(tm), 0.5))
        return self._lr

    def _fluke_state(self, t):
        """(griglia a, griglia b, peso, µm per unità, materiale)."""
        A = self.A
        if t < TL['gr1']:
            w = ramp(t, TL['gr0'], TL['gr1'])
            return A.fluke('juv'), A.fluke('j1a'), w, math.exp(lerp(math.log(UM_FL[0]), math.log(UM_FL[1]), w)), PL.FLUKE_MAT
        if t < TL['gr2']:
            w = ramp(t, TL['gr1'], TL['gr2'])
            return A.fluke('j1b'), A.fluke('j2'), w, math.exp(lerp(math.log(UM_FL[1]), math.log(UM_FL[2]), w)), PL.FLUKE_MAT
        w = ramp(t, TL['gr2'], TL['gr3'])
        m = mat_mix(PL.FLUKE_MAT, PL.ADULT_MAT, w)
        return A.fluke('j2'), A.fluke('adult'), w, math.exp(lerp(math.log(UM_FL[2]), math.log(UM_FL[3]), w)), m

    def _fluke_pose(self, t):
        wob = 0.3 * math.sin(2 * math.pi * (t - TL['jc1']) / 31.0) * (1 - 0.6 * ramp(t, TL['gr2'], TL['gr3']))
        # l'adulto gira piano nello stesso verso della camera (la vista cambia a metà velocità)
        tm = 0.5 * (TL['eg0'] + TL['eg1'])
        R_lay = rotation((0, 1, 0), 0.5 * 2 * math.pi * TURNS / T_TOTAL * (t - tm)) @ self._lay_R()
        R = rlerp(self._juv_R(t), R_lay, ramp(t, TL['gr0'] - 0.5, TL['gr3'])) @ rotation((0, 0, 1), wob)
        amp = 1.0 - 0.5 * ramp(t, TL['gr2'], TL['gr3'])
        sp = fluke_spine(t - TL['jc1'], amp=amp, bend=1.0 + 0.6 * ramp(t, TL['gr2'], TL['gr3']))
        return R, sp

    EGG_V0, EGG_T1, EGG_V1, EGG_SPIN = 1600.0, 1.5, 250.0, 0.6

    def _egg_setup(self):
        if hasattr(self, '_eggs'):
            return self._eggs
        rng = np.random.default_rng(31)
        n = 30
        te = TL['eg0'] + (TL['eg1'] - TL['eg0']) * np.arange(n) / n
        pore = self.A.fluke('adult').anat['pore']
        from .vr import spine_forward
        p0, dw = [], []
        for i in range(n):
            R, sp = self._fluke_pose(te[i])
            p0.append(R @ (UM_FL[3] * spine_forward(sp, pore[None, :])[0]))
            side = 1.0 if i % 2 == 0 else -1.0
            d = np.array([side * 0.55 + rng.normal(0, 0.15), -0.75 + rng.normal(0, 0.1), 0.35 + rng.normal(0, 0.25)])
            dw.append(R @ (d / np.linalg.norm(d)))
        rots = [rotation(rng.normal(size=3), rng.uniform(0, math.pi)) for _ in range(n)]
        self._eggs = dict(te=te, p0=p0, d=dw, rots=rots, n=n)
        return self._eggs

    def _egg_state(self, i, tau):
        """Posizione (µm), velocità (µm/s) e angolo di rotolamento dell'uovo i, tau secondi dopo l'uscita."""
        E = self._egg_setup()
        s_ = self.EGG_V0 * self.EGG_T1 * (1 - math.exp(-tau / self.EGG_T1)) + self.EGG_V1 * tau
        v_ = self.EGG_V0 * math.exp(-tau / self.EGG_T1) + self.EGG_V1
        return E['p0'][i] + E['d'][i] * s_, E['d'][i] * v_, self.EGG_SPIN * tau

    def eggs_laid(self, t):
        """Uova emesse dal poro genitale (moto accelerato, illustrativo): lista di (i, posizione µm, rotazione)."""
        E = self._egg_setup()
        out = []
        for i in range(E['n']):
            if t < E['te'][i]:
                continue
            p, _, a = self._egg_state(i, t - E['te'][i])
            out.append((i, p, E['rots'][i] @ rotation((1, 0, 0), a)))
        return out

    def _loop_egg(self):
        """L'uovo da seguire: fuori dalla sagoma dell'adulto e non troppo lontano dal centro dello schermo."""
        if hasattr(self, '_le'):
            return self._le
        E = self._egg_setup()
        t = TL['lp0']
        cam = self.camera(t)
        k = self.k_of(t)
        R, sp = self._fluke_pose(t)
        ends = [R @ (UM_FL[3] * np.array([0, 0, z])) / k for z in (-75.0, 75.0)]

        def scr(p):
            v = p - cam.pos
            return np.array([v @ cam.right, v @ cam.up]) / (v @ cam.fwd)
        a, b = scr(ends[0]), scr(ends[1])
        half = math.tan(math.radians(FOV / 2))
        best, j = -1e9, 0
        for i in range(E['n']):
            if E['te'][i] > TL['eg0'] + 0.45 * (TL['eg1'] - TL['eg0']):
                continue
            p, _, _ = self._egg_state(i, t - E['te'][i])
            q = scr(p / k)
            if abs(q[0]) > 1.3 * half or abs(q[1]) > 0.75 * half:
                continue
            u = np.clip((q - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            dist = np.linalg.norm(q - (a + u * (b - a)))
            if dist > best:
                best, j = dist, i
        self._le = j
        return j

    def _seg_fluke(self, t):
        k = self.k_of(t)
        ga, gb, w, um, mat = self._fluke_state(t)
        R, sp = self._fluke_pose(t)
        S = um / k
        if w < 0.002:
            objs = [Obj(ga, mat, spine=sp, R=R, T=np.zeros(3), S=S)]
        elif w > 0.998:
            objs = [Obj(gb, mat, spine=sp, R=R, T=np.zeros(3), S=S)]
        else:
            objs = crossfade(ga, gb, w, mat, spine=sp, R=R, T=np.zeros(3), S=S)
        sprites = []
        for _, pos, Re in self.eggs_laid(t):
            objs.append(Obj(self.A.egg(0), U.EGG_MAT, R=Re, T=pos / k, S=1.0 / k))
            Rc, Tc = U.cap_pose(0.0, Re, pos / k, 1.0 / k)
            objs.append(Obj(self.A.cap(), U.CAP_MAT, R=Rc, T=Tc, S=1.0 / k))
            sprites.append((pos / k, 70.0 / k, 1.0))
        stage = 'giovane' if t < TL['gr1'] else ('adulto' if t > TL['gr3'] - 1.0 else 'crescita')
        return dict(objs=objs, cam=self.camera(t), k=k, water=0.0, focus=np.zeros(3), stage=stage, sprites=sprites)

    # ------------------------------------------------------------- zoom su un uovo e ritorno all'inizio
    def _seg_loop(self, t):
        """L'uovo scelto rallenta fino a fermarsi; sullo schermo scivola al centro mentre lo zoom (k: 190 -> 1)
        porta alla scala del primo fotogramma, con la stessa posa: il video ricomincia senza stacco."""
        k = self.k_of(t)
        k0 = self.k_of(TL['lp0'])
        E = self._egg_setup()
        j = self._loop_egg()
        T_left = T_TOTAL - TL['lp0']
        x = t - TL['lp0']
        tau0 = TL['lp0'] - E['te'][j]
        pj0, vj0, a0 = self._egg_state(j, tau0)
        xe = x - 0.5 * x * x / T_left               # tempo "frenato": velocità -> 0 a fine video
        p_now = pj0 + vj0 * xe
        a_now = a0 + self.EGG_SPIN * xe
        R_roll = E['rots'][j] @ rotation((1, 0, 0), a_now)
        R_now = rlerp(R_roll, R_EGG, ramp(t, TL['lp0'] + 0.5, T_TOTAL))
        # posizione sullo schermo (unità del mondo) dell'uovo: da dov'è a lp0 fino al centro
        e = (p_now / k0) * (1 - sstep(x / (0.5 * T_left)))
        focus = p_now - k * e
        objs = [Obj(self.A.egg(0), U.EGG_MAT, R=R_now, T=e, S=1.0 / k)]
        Rc, Tc = U.cap_pose(0.0, R_now, e, 1.0 / k)
        objs.append(Obj(self.A.cap(), U.CAP_MAT, R=Rc, T=Tc, S=1.0 / k))
        sprites = [(e, 70.0 / k, 1.0)]
        fa = 1 - ramp(t, TL['lp0'] + 0.25, TL['lp0'] + 2.0)
        if fa > 0.005:
            ga, gb, w, um, mat = self._fluke_state(t)
            R, sp = self._fluke_pose(t)
            objs.append(Obj(gb, dict(mat, fade=fa), spine=sp, R=R, T=-focus / k, S=um / k))
            for i, pos, Re in self.eggs_laid(t):
                if i != j:
                    objs.append(Obj(self.A.egg(0), dict(U.EGG_MAT, fade=fa), R=Re, T=(pos - focus) / k, S=1.0 / k))
                    Rc, Tc = U.cap_pose(0.0, Re, (pos - focus) / k, 1.0 / k)
                    objs.append(Obj(self.A.cap(), dict(U.CAP_MAT, fade=fa), R=Rc, T=Tc, S=1.0 / k))
                    sprites.append(((pos - focus) / k, 70.0 / k, fa))
        water = ramp(t, TL['lp0'] + 2.0, T_TOTAL - 0.5)
        return dict(objs=objs, cam=self.camera(t), k=k, water=water, focus=focus, sprites=sprites,
                    stage='uovo' if x > 0.5 * T_left else 'adulto')

    import types
    for name, fn in list(locals().items()):
        if isinstance(fn, types.FunctionType):
            setattr(Scene, name, fn)
    Scene.EX_PATH = EX_PATH
    Scene.EGG_V0, Scene.EGG_T1, Scene.EGG_V1, Scene.EGG_SPIN = EGG_V0, EGG_T1, EGG_V1, EGG_SPIN


_seg_methods()
