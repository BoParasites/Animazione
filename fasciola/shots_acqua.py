"""
Inquadrature in acqua dolce: uova, embrionamento (time-lapse), schiusa (×5), miracidio che nuota.
"""
import math

import numpy as np

from .core import Cam, Field, smooth, smoother, lerp, rotz
from .scena import Shot, kf, Track, follow
from .uovo import Egg
from .miracidio import MirStatic, render_mir, straight_axis, Swimmer, MIR_L
from .ambiente import Particles, Dust
from .testi import fade_in_out

# uovo protagonista: stessa posa in embrionamento e schiusa
MAIN_EGG = dict(seed=11, pos=(0.0, 0.0, 0.0), ang=0.12, tilt=0.0)
S_EGG = 4.0              # px/µm nelle inquadrature ravvicinate
EGG_CAM = (36.0, -8.0)   # centro camera: uovo un po' a destra, spazio a sinistra per l'uscita


def egg_days(dev):
    return 14.0 * dev


class ShotUova(Shot):
    """Uova appena emesse (tempo reale), poi avvicinamento all'uovo protagonista e time-lapse dello
    sviluppo (circa due settimane)."""
    name = 'uova'
    dur = 14.0
    T_TL = 4.2            # inizio del time-lapse
    T_ZOOM = (2.2, 5.2)

    def setup(self):
        self.field = Field(101)
        self.dust_od = Dust(7).od_map(self.field.vig.shape)
        e = MAIN_EGG
        self.main = Egg(e['seed'], e['pos'], e['ang'], e['tilt'])
        self.others = [Egg(21, (-238.0, -128.0, 9.0), 2.55, 0.10), Egg(22, (262.0, 132.0, -11.0), -0.62, 0.08),
                       Egg(23, (286.0, -150.0, 4.0), 1.18, 0.05), Egg(24, (-300.0, 160.0, -6.0), 0.43, 0.12),
                       Egg(25, (-60.0, 236.0, 14.0), 2.9, 0.0)]
        self.dev_off = [0.0, -0.02, 0.015, -0.03, 0.01]
        self.mst = MirStatic(5)
        self.parts = Particles(3, dens=0.55, kinds=dict(fine=240, bact=70, floc=12, alga=2, diatom=2),
                               drift=(1.5, 0.8), zr=(-160, 160))

    def dev(self, t):
        return float(np.clip((t - self.T_TL) / (self.dur - 0.35 - self.T_TL), 0, 1))

    def sample_time(self, t):
        if t < self.T_TL:
            return t
        f = int(round(t * 30))
        return (f - f % 3) / 30.0

    def cam(self, t):
        z0, z1 = self.T_ZOOM
        s = kf(t, [(0, 2.35), (z0, 2.42), (z1, S_EGG)])
        cx = kf(t, [(0, 10.0), (z0, 4.0), (z1, EGG_CAM[0])])
        cy = kf(t, [(0, 30.0), (z0, 22.0), (z1, EGG_CAM[1])])
        zf = 1.5 * math.sin(2 * math.pi * 0.23 * t) if t < self.T_TL else 0.0
        illum = 1.0
        if t >= self.T_TL:
            # time-lapse: piccoli scarti di posizione, fuoco e luce fra un passo e l'altro
            k = int(t * 10)
            rng = np.random.default_rng(1000 + k)
            cx += rng.normal(0, 0.35)
            cy += rng.normal(0, 0.35)
            zf += rng.normal(0, 0.5)
            illum = 1.0 + rng.normal(0, 0.012)
        return Cam(cx=cx, cy=cy, s=s, zf=zf, kdof=0.12, illum=illum)

    def draw(self, cv, t):
        d = self.dev(t)
        self.main.render(cv, t, d, mst=self.mst, twitch=0.25 * smooth((d - 0.9) / 0.1))
        for k, e in enumerate(self.others):
            if cv.cam.visible(e.pos[0], e.pos[1], 90):
                dd = float(np.clip(d + self.dev_off[k], 0, 1))
                e.render(cv, t + 3 * k, dd, mst=self.mst)
        if t < self.T_TL:
            self.parts.render(cv, t)
        else:
            # nel time-lapse il particolato cambia posto a ogni passo
            self.parts.render(cv, 37.0 * int(t * 10) % 997)

    def hud(self, t):
        d = self.dev(t)
        h = dict(kicker='1 · uovo', title='Uovo',
                 text=['Esce non embrionato con le feci dell\'ospite (pecora, bovino, uomo)',
                       'In acqua dolce il miracidio si forma in 13–15 giorni a 26 °C'],
                 alpha_title=fade_in_out(t, self.dur, 0.8, 0.8, 0.6, self.dur - 0.2),
                 place='acqua dolce · DIC', scale=self.cam(t).s)
        if t < self.T_TL - 0.2:
            h['speed'] = 'tempo reale'
        else:
            h['speed'] = 'time-lapse · giorno %d' % int(round(egg_days(d)))
            h['speed2'] = 'sequenza dei giorni indicativa'
        return h


class ShotSchiusa(Shot):
    """Schiusa a ×5: il miracidio si agita, l'opercolo si apre, il miracidio esce e parte."""
    name = 'schiusa'
    dur = 9.0
    T_OP = 2.6
    T_EM = (2.85, 6.6)

    def setup(self):
        self.field = Field(101)
        self.dust_od = Dust(7).od_map(self.field.vig.shape)
        e = MAIN_EGG
        self.egg = Egg(e['seed'], e['pos'], e['ang'], e['tilt'])
        self.mst = MirStatic(5)
        self.parts = Particles(3, dens=0.55, kinds=dict(fine=240, bact=70, floc=12, alga=2, diatom=2),
                               drift=(1.5, 0.8), zr=(-160, 160))
        # posa del miracidio all'uscita completa -> partenza del nuoto libero
        ax, sig, sO = self._mir_axis_em(1.0)
        head = ax.P[0].copy()
        d = ax.P[0] - ax.P[6]
        d /= np.linalg.norm(d)
        rng = np.random.default_rng(77)
        sw = Swimmer(rng, head, d, speed=0.0, spin_hz=1.5, prec=0.10, turn=0.35, zlim=30)
        dt = 1 / 240
        n = int((self.dur - self.T_EM[1]) / dt) + 4
        P, E, S = [], [], []
        for i in range(n):
            tr = i * dt                               # tempo reale dopo l'uscita
            sw.speed = 1600.0 * smooth((tr - 0.15) / 1.1) + 60.0
            p, e_, sp = sw.step(dt)
            P.append(p)
            E.append(e_)
            S.append(sp)
        self.free = Track(dt, dict(p=P, e=E, spin=S))

    def _mir_axis_em(self, em):
        from .miracidio import MIR_L as L
        egg = self.egg
        if not hasattr(egg, '_path'):
            egg._path = egg.path()
        P, d, sO = egg._path
        Lx = lerp(114, L, smooth(em))
        head = sO - 9 + em * (Lx + 14)
        return egg.mir_axis(head, Lx)

    def em(self, t):
        a, b = self.T_EM
        if t < a:
            return None
        u = min(1.0, (t - a) / (b - a))
        # avanzamento a spinte (monotono)
        return float(np.clip(u - 0.75 * math.sin(2 * math.pi * 3 * u) / (2 * math.pi * 3), 0, 1))

    def cam(self, t):
        cx = kf(t, [(0, EGG_CAM[0]), (self.T_EM[0], EGG_CAM[0]), (self.T_EM[1], EGG_CAM[0] - 45)])
        cy = kf(t, [(0, EGG_CAM[1]), (self.T_EM[1], EGG_CAM[1] - 8)])
        return Cam(cx=cx, cy=cy, s=S_EGG, zf=0.6 * math.sin(2 * math.pi * 0.2 * t), kdof=0.12)

    def draw(self, cv, t):
        op = 0.0 if t < self.T_OP else smooth((t - self.T_OP) / 0.22)
        em = self.em(t)
        twitch = lerp(0.35, 1.0, smooth(t / self.T_OP))
        out = t >= self.T_EM[1]
        after = (t - self.T_EM[1]) if out else 0.0
        self.egg.render(cv, t, 1.0, op=op, em=em if em is not None else None, after=after, twitch=twitch,
                        mst=self.mst, draw_mir=not out)
        if out:
            tr = after        # dopo l'uscita: tempo reale
            p = self.free('p', tr)
            e = self.free('e', tr)
            sp = self.free('spin', tr)
            ax = straight_axis(p, e, L=MIR_L)
            render_mir(cv, ax, t, self.mst, spin=0.6 + sp, beat=18.0)
        self.parts.render(cv, self.tau(t))

    def tau(self, t):
        """Tempo reale: ×5 fino all'uscita, poi 1:1."""
        b = self.T_EM[1]
        return 5.0 * t if t < b else 5.0 * b + (t - b)

    def hud(self, t):
        out = t >= self.T_EM[1]
        return dict(kicker='2 · schiusa', title='Schiusa',
                    text=['Luce e calore gonfiano due vacuoli fra embrione e guscio:',
                          'la pressione apre l\'opercolo e il miracidio esce'],
                    alpha_title=fade_in_out(t, self.dur, 0.8, 0.8, 0.4, self.dur - 0.3),
                    speed='×5' if not out else 'tempo reale', place='acqua dolce · DIC',
                    scale=self.cam(t).s)


class ShotMiracidio(Shot):
    """Miracidio libero, ripreso con la camera che lo insegue (tempo reale)."""
    name = 'miracidio'
    dur = 7.0
    S = 2.3

    def setup(self):
        self.field = Field(303)
        self.dust_od = Dust(9).od_map(self.field.vig.shape)
        self.mst = MirStatic(5)
        self.mst2 = MirStatic(8)
        rng = np.random.default_rng(5)
        dt = 1 / 240
        n = int(self.dur / dt) + 4
        sw = Swimmer(rng, (0.0, 0.0, 0.0), (-1.0, 0.25, 0.0), speed=1600.0, spin_hz=1.5, prec=0.14, turn=0.5,
                     zlim=8.0)
        P, E, S = [], [], []
        for i in range(n):
            p, e, s = sw.step(dt)
            P.append(p)
            E.append(e)
            S.append(s)
        P = np.array(P)
        E = np.array(E)
        # camera: insegue con un poco di anticipo e di ritardo (molla critica)
        omega = 3.2
        # direzione media (senza l'oscillazione dell'elica): media mobile su un periodo
        k = int(0.67 / dt)
        ker = np.ones(k) / k
        Ps = np.column_stack([np.convolve(np.pad(P[:, j], (k // 2, k - 1 - k // 2), mode='edge'), ker, 'valid')
                              for j in range(2)])
        Vs = np.gradient(Ps, dt, axis=0)
        # ritardo a regime di una molla critica: 2v/omega -> anticipo appena maggiore (spazio davanti)
        C = follow(Ps + Vs * (2.0 / omega) * 1.06, dt, omega, x0=Ps[0] + Vs[0] * (2.0 / omega) * 0.06, v0=Vs[0])
        Zf = follow(P[:, 2:3], dt, 6.0)
        V = np.gradient(C, dt, axis=0)
        self.tr = Track(dt, dict(p=P, e=E, spin=S, c=C, zf=Zf[:, 0], v=V))
        # secondo miracidio che attraversa il campo
        sw2 = Swimmer(np.random.default_rng(9), (0, 0, 0), (1.0, -0.4, 0.0), speed=1500.0, spin_hz=1.3, turn=0.3)
        P2, E2, S2 = [], [], []
        for i in range(n):
            p, e, s = sw2.step(dt)
            P2.append(p)
            E2.append(e)
            S2.append(s)
        P2 = np.array(P2)
        # sistemato in modo da incrociare il campo verso t = 4,6 s
        i0 = int(4.6 / dt)
        off = C[i0] - P2[i0, :2] + np.array([60.0, 90.0])
        P2[:, :2] += off
        P2[:, 2] += 18.0
        self.tr2 = Track(dt, dict(p=P2, e=E2, spin=S2))
        self.parts = Particles(31, dens=0.9, kinds=dict(fine=300, bact=90, floc=10, alga=4, diatom=3),
                               drift=(3.0, 1.0), zr=(-200, 200))

    def cam(self, t):
        c = self.tr('c', t)
        return Cam(cx=c[0], cy=c[1], s=self.S, zf=self.tr('zf', t), kdof=0.12)

    def draw(self, cv, t):
        p = self.tr('p', t)
        e = self.tr('e', t)
        ax = straight_axis(p, e, L=MIR_L, bend=0.015 * math.sin(2 * math.pi * 1.1 * t), bend_ph=0.3)
        render_mir(cv, ax, t, self.mst, spin=self.tr('spin', t), beat=18.0)
        p2 = self.tr2('p', t)
        if cv.cam.visible(p2[0], p2[1], 160):
            ax2 = straight_axis(p2, self.tr2('e', t), L=MIR_L * 0.97)
            render_mir(cv, ax2, t, self.mst2, spin=self.tr2('spin', t), beat=17.0)
        v = self.tr('v', t)
        self.parts.render(cv, t, cam_vel=(v[0], v[1]), exposure=1 / 60)

    def hud(self, t):
        return dict(kicker='3 · miracidio', title='Miracidio',
                    text=['Nuota a circa 1,6 mm/s ruotando sul proprio asse',
                          'Vive al massimo una decina di ore: deve trovare la lumaca ospite'],
                    alpha_title=fade_in_out(t, self.dur, 0.8, 0.8, 0.4, self.dur - 0.3),
                    speed='tempo reale', speed2='camera che lo insegue', place='acqua dolce · DIC',
                    scale=self.S)
