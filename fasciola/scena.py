"""
Inquadrature, transizioni e sovrimpressioni.

Ogni inquadratura (Shot) produce un'immagine lineare RGB in funzione del proprio tempo locale.
La Timeline le dispone una dopo l'altra con transizioni:
  * 'dissolve': dissolvenza incrociata;
  * 'focus': la messa a fuoco si perde alla fine della prima inquadratura e si ritrova all'inizio
    della seconda (passaggio tipico dei video al microscopio), con dissolvenza nel punto più sfocato;
  * 'cut': stacco netto.
"""
import math

import numpy as np

from .core import W, H, FPS, Canvas, Cam, Field, develop_dic, finish, smooth, smoother


class Shot:
    name = ''
    dur = 5.0
    hold = 1                 # time-lapse: fotogrammi uguali consecutivi
    grain = 1.0

    def __init__(self):
        self.field = None
        self.dust_od = None

    def setup(self):
        pass

    def cam(self, t):
        return Cam()

    def draw(self, cv, t):
        pass

    def image(self, t, fi, defocus=0.0):
        cam = self.cam(t)
        if defocus:
            cam = cam.copy(defocus=math.sqrt(cam.defocus ** 2 + defocus ** 2))
        cv = Canvas(cam)
        self.draw(cv, t)
        return develop_dic(cv, self.field, extra_od=self.dust_od)

    def hud(self, t):
        """Sovrimpressioni: dict(kicker, title, text, speed, speed2, place, scale, note, alpha_*)."""
        return {}

    def sample_time(self, t):
        """Istante effettivamente campionato (time-lapse: fotogrammi ripetuti)."""
        if self.hold > 1:
            f_loc = int(round(t * FPS))
            return (f_loc - f_loc % self.hold) / FPS
        return t

    def ensure(self):
        if not getattr(self, '_ready', False):
            self.setup()
            self._ready = True


class Timeline:
    def __init__(self, items):
        """items: lista di (shot, transizione_verso_il_successivo, durata_transizione)."""
        self.shots = [it[0] for it in items]
        self.trans = [(it[1], it[2]) for it in items]
        self.start = []
        t = 0.0
        for i, sh in enumerate(self.shots):
            self.start.append(t)
            td = self.trans[i][1] if i < len(self.shots) - 1 else 0.0
            if self.trans[i][0] == 'cut':
                td = 0.0
            t += sh.dur - td
        self.total = self.start[-1] + self.shots[-1].dur

    def active(self, T):
        """[(indice, tempo locale, peso, defocus extra)]"""
        out = []
        for i, sh in enumerate(self.shots):
            t = T - self.start[i]
            if t < 0 or t >= sh.dur:
                continue
            out.append([i, t, 1.0, 0.0])
        if len(out) == 2:
            (i, ta, _, _), (j, tb, _, _) = out
            kind, td = self.trans[i]
            u = tb / td              # 0..1 nella sovrapposizione
            if kind == 'dissolve':
                w = smoother(u)
                out[0][2], out[1][2] = 1 - w, w
            elif kind == 'focus':
                w = smoother((u - 0.35) / 0.30)
                out[0][2], out[1][2] = 1 - w, w
                D = 70.0
                out[0][3] = D * smooth(u / 0.5)
                out[1][3] = D * (1 - smooth((u - 0.5) / 0.5))
        elif len(out) == 1:
            i, t = out[0][0], out[0][1]
            # coda/inizio di una transizione 'focus' già finita: nessun effetto
        return out

    def frame(self, fi, overlay=None):
        T = fi / FPS
        act = self.active(T)
        rgb = None
        huds = []
        for i, t, w, dfc in act:
            sh = self.shots[i]
            sh.ensure()
            t = sh.sample_time(t)
            img = sh.image(t, fi, defocus=dfc)
            rgb = img * np.float32(w) if rgb is None else rgb + img * np.float32(w)
            huds.append((sh.hud(t), w, sh, t))
        clean = finish(rgb, fi, grain=self.shots[act[0][0]].grain)
        if overlay is None:
            return clean, None
        return clean, overlay.compose(clean, huds)


def kf(t, keys, ease=True):
    """Interpolazione fra chiavi [(t, valore), ...] (valori scalari o array), con smoothstep."""
    if t <= keys[0][0]:
        return np.asarray(keys[0][1], float) if np.ndim(keys[0][1]) else float(keys[0][1])
    for (ta, va), (tb, vb) in zip(keys[:-1], keys[1:]):
        if t <= tb:
            u = (t - ta) / max(tb - ta, 1e-9)
            if ease:
                u = u * u * (3 - 2 * u)
            return np.asarray(va, float) + (np.asarray(vb, float) - np.asarray(va, float)) * u
    return np.asarray(keys[-1][1], float) if np.ndim(keys[-1][1]) else float(keys[-1][1])


class Track:
    """Traiettoria pre-calcolata campionata a passo fisso: interpolazione lineare nel tempo."""

    def __init__(self, dt, arrays):
        self.dt = dt
        self.a = {k: np.asarray(v, float) for k, v in arrays.items()}
        self.n = len(next(iter(self.a.values())))

    def __call__(self, key, t):
        x = t / self.dt
        i = int(np.clip(math.floor(x), 0, self.n - 2))
        f = min(max(x - i, 0.0), 1.0)
        A = self.a[key]
        return A[i] * (1 - f) + A[i + 1] * f


def follow(target, dt, omega=4.0, x0=None, v0=None):
    """Inseguimento a molla critica (camera che segue un soggetto). target: (n, d)."""
    target = np.asarray(target, float)
    x = target[0].copy() if x0 is None else np.asarray(x0, float).copy()
    v = (target[1] - target[0]) / dt if v0 is None else np.asarray(v0, float).copy()
    out = np.zeros_like(target)
    for i in range(len(target)):
        a = omega * omega * (target[i] - x) - 2 * omega * v
        v += a * dt
        x += v * dt
        out[i] = x
    return out
