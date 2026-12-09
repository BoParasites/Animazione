"""
Inquadrature dell'adulto in macrofotografia (fondo nero): apertura con il titolo e chiusura con il rilascio
delle uova; ripresa finale delle uova in acqua (DIC), con cui il ciclo ricomincia.
"""
import math

import cv2
import numpy as np

from .core import W, H, RS, smooth, gblur
from .scena import Shot, kf
from .testi import fade_in_out
from .adulto import (Anatomy, Body, MacroCam, render_adult, body_point, L0, WH, U_PORE, prof)
from .shots_acqua import ShotUova

_ANAT = {}


def anatomy():
    # una sola anatomia per processo (stessa fasciola nelle due inquadrature)
    if 'a' not in _ANAT:
        _ANAT['a'] = Anatomy(3)
    return _ANAT['a']


def background(cam, t, seed=0):
    """Fondo nero del piatto: quasi nero, con qualche granello fuori fuoco appena visibile."""
    bg = np.zeros((H, W, 3), np.float32)
    bg += np.float32(0.0012)
    return bg


def glow(rgb, k=0.045, sig=38.0):
    """Alone diffuso attorno alle parti luminose (diffusione nell'ottica e nel liquido)."""
    small = cv2.resize(rgb, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sig * RS / 4)
    return rgb + k * cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)


def vignette():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (W * 0.62)) ** 2
    return np.clip(1.0 - 0.30 * r2, 0.5, 1.0)[..., None]


class MacroShot(Shot):
    grain = 0.15

    def macro_image(self, t):
        raise NotImplementedError

    def image(self, t, fi, defocus=0.0):
        rgb = self.macro_image(t)
        if defocus:
            rgb = gblur(rgb, 0.16 * defocus * RS)
        return rgb


# ------------------------------------------------------------------------------------------ apertura
class ShotAdulto(MacroShot):
    """L'adulto vivo, intero, su fondo nero: titolo del video e prima didascalia."""
    name = 'adulto'
    dur = 10.0

    def setup(self):
        self.anat = anatomy()
        # asse dalla testa alla coda: la testa in alto a destra
        self.body = Body(center=(0.0, 0.0), heading=2.62, seed=4, amp=1.0, cone_amp=1.0)
        self.vig = vignette()

    def cam(self, t):
        s = kf(t, [(0.0, 0.0480), (self.dur, 0.0520)])
        return MacroCam(cx=-5400.0 + 280.0 * t / self.dur, cy=900.0, s=s)

    def macro_image(self, t):
        cam = self.cam(t)
        st = self.body.state(t)
        rgb, a, info = render_adult(cam, self.anat, st, t)
        rgb = glow(rgb) + background(cam, t) * (1 - a[..., None])
        rgb *= self.vig
        # apertura dal nero
        return rgb * np.float32(smooth(t / 1.3))

    def hud(self, t):
        h = dict(cover=[('Il ciclo vitale di', 'cov_a'), ('Fasciola hepatica', 'cov_b')],
                 cover_x=0.075, cover_y=0.47,
                 alpha_cover=fade_in_out(t, self.dur, 1.0, 0.8, 0.7, 4.7),
                 kicker='adulto · dotti biliari', title='Fasciola hepatica', title_italic=True,
                 text=['Verme piatto lungo fino a circa 3 cm: vive nei dotti biliari di pecore e bovini',
                       "(più di rado dell'uomo), dove si nutre soprattutto di sangue e produce uova"],
                 alpha_title=fade_in_out(t, self.dur, 0.8, 0.6, 4.9, 8.9),
                 place='adulto vivo · macro', scale=self.cam(t).s,
                 alpha_hud=fade_in_out(t, self.dur, 0.8, 0.6, 4.9, 8.9))
        h['speed'] = 'tempo reale'
        return h


# ------------------------------------------------------------------------------------------ uova rilasciate
class EggStream:
    """Uova espulse dal poro genitale a piccole raffiche: si allontanano frenando, poi derivano lente
    (moto indicativo). Più qualche decina di uova già deposte sul fondo del piatto."""

    def __init__(self, body, seed=5, t0=1.0, t1=10.2, side=-1.0, n_old=28):
        rng = np.random.default_rng(seed)
        self.body = body
        ev = []
        t = t0
        while t < t1:
            k = int(rng.integers(5, 12))
            for j in range(k):
                ev.append(t + j * rng.uniform(0.04, 0.11))
            t += rng.uniform(0.55, 0.95)
        self.tr = np.array(ev)
        n = len(ev)
        self.n = n
        # punto di uscita e direzione (nel riferimento del corpo al momento dell'uscita)
        self.p0 = np.zeros((n, 2))
        self.dir = np.zeros((n, 2))
        for i, tr in enumerate(self.tr):
            st = body.state(tr)
            p = body_point(st, U_PORE, 0.0)
            q = body_point(st, U_PORE, side * 1.0)
            a = body_point(st, U_PORE - 0.02, 0.0)
            lat = (q - p) / np.linalg.norm(q - p)
            fwd = (a - p) / np.linalg.norm(a - p)
            ang = rng.normal(0, 0.38)
            d = lat * math.cos(ang) + fwd * math.sin(ang) * 1.0 + 0.35 * fwd
            self.dir[i] = d / np.linalg.norm(d)
            self.p0[i] = p + rng.normal(0, 40, 2)
        self.v0 = rng.uniform(900, 1700, n)          # µm/s all'uscita
        self.tau = rng.uniform(0.8, 1.4, n)
        self.vd = rng.uniform(70, 160, n)            # deriva
        self.wd = rng.normal(0, 0.35, n)
        self.ang0 = rng.uniform(0, math.pi, n)
        self.om = rng.normal(0, 1.2, n)
        self.size = rng.uniform(0.92, 1.08, n)
        self.ph = rng.uniform(0, 2 * math.pi, n)
        # uova già sul fondo
        st = body.state(0.0)
        p = body_point(st, U_PORE, 0.0)
        q = body_point(st, U_PORE, side)
        a = body_point(st, U_PORE - 0.02, 0.0)
        lat = (q - p) / np.linalg.norm(q - p)
        fwd = (a - p) / np.linalg.norm(a - p)
        r = np.sqrt(rng.uniform(0, 1, n_old)) * 1500 + 1500
        th = rng.normal(0, 0.45, n_old)
        self.old = p[None, :] + (lat[None, :] * np.cos(th)[:, None] + fwd[None, :] * np.sin(th)[:, None]) * r[:, None]
        self.old_ang = rng.uniform(0, math.pi, n_old)
        self.old_size = rng.uniform(0.92, 1.08, n_old)

    def state(self, t):
        """-> posizioni (m,2), angoli, scale, 'età' (s) delle uova visibili."""
        m = self.tr <= t
        dt = t - self.tr[m]
        tau = self.tau[m]
        d = self.dir[m]
        # frenata esponenziale + deriva che ruota lentamente
        s1 = self.v0[m] * tau * (1 - np.exp(-dt / tau))
        wa = self.wd[m] * dt
        dd = np.stack([d[:, 0] * np.cos(wa) - d[:, 1] * np.sin(wa), d[:, 0] * np.sin(wa) + d[:, 1] * np.cos(wa)], 1)
        s2 = self.vd[m] * np.maximum(dt - 0.6, 0)
        pos = self.p0[m] + d * s1[:, None] + dd * s2[:, None]
        pos += 25.0 * np.stack([np.sin(1.3 * dt + self.ph[m]), np.cos(1.1 * dt + 2 * self.ph[m])], 1) * np.minimum(dt, 1)[:, None]
        ang = self.ang0[m] + self.om[m] * (1 - np.exp(-dt / 1.5)) * 1.5
        pos = np.concatenate([self.old, pos])
        ang = np.concatenate([self.old_ang, ang])
        size = np.concatenate([self.old_size, self.size[m]])
        age = np.concatenate([np.full(len(self.old), 99.0), dt])
        return pos, ang, size, age


EGG_GLOW = np.array([0.40, 0.235, 0.075], np.float32)     # luce diffusa nel guscio (ambra)
EGG_TR = np.array([0.52, 0.36, 0.14], np.float32)         # trasmissione del guscio


def draw_eggs(rgb, cam, pos, ang, size, age, light):
    """Uova di F. hepatica (≈140 × 75 µm), opercolate, bruno-dorate."""
    s = cam.s
    a0, b0 = 70.0 * s, 37.5 * s
    px, py = cam.px(pos[:, 0], pos[:, 1])
    lx, ly = light[0], light[1]
    for i in range(len(px)):
        a, b = a0 * size[i], b0 * size[i]
        k = int(math.ceil(a + 3))
        x0, y0 = int(math.floor(px[i])) - k, int(math.floor(py[i])) - k
        if x0 + 2 * k + 1 < 0 or y0 + 2 * k + 1 < 0 or x0 >= W or y0 >= H:
            continue
        gy, gx = np.mgrid[y0:y0 + 2 * k + 1, x0:x0 + 2 * k + 1].astype(np.float32)
        dx, dy = gx + 0.5 - px[i], gy + 0.5 - py[i]
        c, sn = math.cos(ang[i]), math.sin(ang[i])
        p = dx * c + dy * sn
        q = -dx * sn + dy * c
        r = np.sqrt((p / a) ** 2 + (q / b) ** 2)
        alpha = np.clip((1.0 - r) * b + 0.5, 0, 1)
        # appare uscendo dal poro
        alpha *= np.float32(smooth(age[i] / 0.25))
        thick = np.sqrt(np.clip(1 - r * r, 0, 1))
        # guscio più scuro al bordo, interno granuloso (cellule vitelline)
        shade = 0.55 + 0.45 * thick
        spec = np.exp(-(((p / a) + 0.35 * (lx * c + ly * sn)) ** 2 + ((q / b) + 0.35 * (-lx * sn + ly * c)) ** 2) / 0.05)
        oper = np.exp(-(((p / a) - 0.86) / 0.05) ** 2) * (np.abs(q / b) < 0.75)
        glowc = EGG_GLOW[None, None, :] * shade[..., None] * (1 + 0.5 * oper[..., None])
        ys, xs = slice(max(0, y0), min(H, y0 + 2 * k + 1)), slice(max(0, x0), min(W, x0 + 2 * k + 1))
        sy, sx = slice(ys.start - y0, ys.stop - y0), slice(xs.start - x0, xs.stop - x0)
        al = alpha[sy, sx, None]
        trn = 1.0 - al * (1.0 - EGG_TR[None, None, :] * (0.65 + 0.35 * (1 - thick[sy, sx, None])))
        rgb[ys, xs] = rgb[ys, xs] * trn + al * (glowc[sy, sx] + 0.55 * spec[sy, sx, None])
    return rgb


# ------------------------------------------------------------------------------------------ chiusura
class ShotAdultoUova(MacroShot):
    """La parte anteriore dell'adulto: dal poro genitale escono le uova, che si spargono nel campo scuro."""
    name = 'adultouova'
    dur = 12.0

    def setup(self):
        self.anat = anatomy()
        self.body = Body(center=(0.0, 0.0), heading=0.50, seed=9, amp=0.8, cone_amp=0.9)
        self.eggs = EggStream(self.body, seed=5, t0=1.2, t1=10.6, side=-1.0)
        self.vig = vignette()
        st = self.body.state(0.0)
        self.c0 = body_point(st, 0.17, -0.05)
        self.pore0 = body_point(st, U_PORE, -1.4)

    def cam(self, t):
        s = kf(t, [(0.0, 0.095), (self.dur - 2.2, 0.112), (self.dur, 0.150)])
        c = self.c0 + (self.pore0 - self.c0) * kf(t, [(0.0, 0.0), (self.dur - 2.2, 0.25), (self.dur, 0.85)])
        return MacroCam(cx=float(c[0]), cy=float(c[1]), s=s)

    def macro_image(self, t):
        cam = self.cam(t)
        st = self.body.state(t)
        rgb, a, info = render_adult(cam, self.anat, st, t)
        rgb = glow(rgb) + background(cam, t) * (1 - a[..., None])
        pos, ang, size, age = self.eggs.state(t)
        rgb = draw_eggs(rgb, cam, pos, ang, size, age, cam.light)
        rgb *= self.vig
        return rgb

    def hud(self, t):
        return dict(kicker='12 · dotti biliari', title='Adulto',
                    text=['Matura in 2–3 mesi nei ruminanti (3–4 nell\'uomo) e depone fino a decine di migliaia',
                          'di uova al giorno: con la bile arrivano all\'intestino ed escono con le feci'],
                    alpha_title=fade_in_out(t, self.dur, 0.8, 0.7, 0.9, self.dur - 1.3),
                    speed='tempo compresso', speed2='rilascio delle uova accelerato',
                    place='adulto vivo · macro', scale=self.cam(t).s)


# ------------------------------------------------------------------------------------------ il ciclo ricomincia
class ShotRipresa(ShotUova):
    """Di nuovo uova appena emesse in acqua (DIC, tempo reale): il ciclo ricomincia. Titoli di coda."""
    name = 'ripresa'
    dur = 9.0
    T_TL = 99.0          # niente time-lapse

    def sample_time(self, t):
        return t

    def dev(self, t):
        return 0.0          # uova appena emesse: non ancora embrionate

    def cam(self, t):
        from .core import Cam
        s = kf(t, [(0.0, 2.42), (self.dur, 2.28)])
        zf = 1.5 * math.sin(2 * math.pi * 0.23 * (t + 3.0))
        return Cam(cx=4.0 + 3.0 * t, cy=22.0 - 1.0 * t, s=s, zf=zf, kdof=0.12)

    def image(self, t, fi, defocus=0.0):
        rgb = ShotUova.image(self, t + 0.4, fi, defocus)
        return rgb * np.float32(1.0 - smooth((t - 3.7) / 1.6))

    def draw(self, cv, t):
        ShotUova.draw(self, cv, t)

    def hud(self, t):
        h = dict(kicker='1 · uovo', title='Il ciclo ricomincia',
                 text=["Nell'acqua dolce, in circa due settimane, in ogni uovo si forma un nuovo miracidio"],
                 alpha_title=fade_in_out(t, self.dur, 0.7, 0.6, 1.0, 3.9),
                 place='acqua dolce · DIC', scale=self.cam(t).s, speed='tempo reale',
                 alpha_hud=fade_in_out(t, self.dur, 0.7, 0.6, 1.0, 3.9),
                 cover=[('Riferimento visivo: «The Life Cycle of _Fasciola hepatica_», C. Bennett e D. Barlow, 2021',
                         'cov_c'),
                        ('Animazione procedurale: forme, tempi e misure dalla letteratura; alcune scelte sono indicative',
                         'cov_c')],
                 cover_align='center', cover_y=0.50, cover_gap=16,
                 alpha_cover=fade_in_out(t, self.dur, 0.8, 0.7, 4.3, self.dur - 0.3))
        return h
