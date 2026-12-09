"""
Miracidio di Fasciola hepatica.

Morfologia (valori usati):
  * lunghezza ~135 µm (Hussein et al. 2010 misurano 136 µm), conico-allungato, più largo
    anteriormente, con papilla apicale (terebratorium) priva di ciglia;
  * 21 placche epidermiche ciliate in 5 ordini (6, 6, 3, 4, 2); le creste intercellulari tra le
    placche sono prive di ciglia. Verificato solo in parte: 21 placche in 5 ordini, il primo di 6, da
    una fonte secondaria; la ripartizione degli ordini successivi non l'ho confermata;
  * due macchie oculari pigmentate accostate (a forma di X) nel terzo anteriore, dorsali;
  * ghiandola apicale a fiasco e ghiandole laterali che sboccano sulla papilla; massa cerebrale;
    cellule germinali nella metà posteriore; due paia di cellule a fiamma.
Le proporzioni dei singoli ordini di placche sono stimate.

Nuoto: ~1,6 mm/s (Villa-Mancera et al. 2015, 1553-1673 µm/s), con rotazione attorno all'asse
lungo e traiettoria elicoidale (frequenza di rotazione stimata, ~1,5 giri/s).
"""
import math

import numpy as np

from .core import ellipsoid, add_shape, granules, rotz, rotx, smooth
from .corpo import Axis, render_body, splat_groups, cilia_fringe, resample

MIR_L = 135.0
MIR_R = 19.0
TIER_S = [0.052, 0.23, 0.45, 0.62, 0.80, 1.0]
TIER_N = [6, 6, 3, 4, 2]
NAX = 46


def mir_profile(s):
    """Raggio relativo lungo l'asse: papilla apicale, spalla anteriore larga, coda che si assottiglia."""
    s = np.asarray(s, float)
    pap = 0.30 * np.sqrt(np.clip(1 - ((0.045 - s) / 0.045) ** 2, 0, 1))
    k = np.clip((s - 0.045) / 0.17, 0, 1)
    shoulder = 0.30 + 0.70 * np.sqrt(np.clip(1 - (1 - k) ** 2, 0, 1)) ** 0.8
    u = np.clip((s - 0.215) / 0.785, 0, 1)
    tail = (1 - 0.66 * u ** 1.25) * np.sqrt(np.clip(1 - ((s - 0.90) / 0.10) ** 2, 0, 1) * (s > 0.90) + (s <= 0.90))
    body = np.where(s < 0.215, shoulder, tail)
    return np.where(s < 0.045, pap, np.maximum(body, pap))


class MirStatic:
    """Dettagli interni fissi di un individuo, in coordinate di corpo (s, φ, ρ)."""

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        n = 520
        self.gs = rng.uniform(0.07, 0.97, n)
        self.gphi = rng.uniform(0, 2 * math.pi, n)
        self.grho = np.sqrt(rng.uniform(0, 1, n)) * 0.92
        self.gr = rng.uniform(0.35, 0.85, n)
        # ghiandola apicale (granuli fini e densi)
        m = 170
        self.as_ = rng.uniform(0.07, 0.31, m)
        self.aphi = rng.uniform(0, 2 * math.pi, m)
        self.arho = np.sqrt(rng.uniform(0, 1, m)) * 0.40 * (1 - 0.6 * ((self.as_ - 0.19) / 0.12) ** 2).clip(0.2, 1)
        self.ar = rng.uniform(0.3, 0.55, m)
        # massa cerebrale
        b = 110
        self.bs = rng.normal(0.31, 0.025, b)
        self.bphi = rng.uniform(0, 2 * math.pi, b)
        self.brho = np.sqrt(rng.uniform(0, 1, b)) * 0.55
        # cellule germinali (metà posteriore)
        k = 12
        self.cs = rng.uniform(0.50, 0.88, k)
        self.cphi = rng.uniform(0, 2 * math.pi, k)
        self.crho = rng.uniform(0.0, 0.5, k)
        self.cr = rng.uniform(3.3, 4.4, k)
        # macchie oculari (dorsali, accostate)
        self.eye_s = 0.285
        self.eye_phi = math.pi / 2 + rng.normal(0, 0.05)
        # creste tra le placche: sfasamento di ciascun ordine
        self.tier_off = rng.uniform(0, 2 * math.pi, 5)
        # superficie delle placche: punti fini
        q = 2600
        self.ss = rng.uniform(0.055, 0.99, q)
        self.sphi = rng.uniform(0, 2 * math.pi, q)
        self.sr = rng.uniform(0.25, 0.5, q)
        # cellule a fiamma
        self.flame = [(0.43, 0.0), (0.43, math.pi), (0.69, 0.2), (0.69, math.pi + 0.2)]
        self.flame_ph = rng.uniform(0, 6.28, 4)
        self.seed = seed


def mir_radius(ax, rscale=1.0):
    r = MIR_R * mir_profile(ax.u) * rscale
    # lieve solco in corrispondenza delle creste fra gli ordini di placche
    for sb in TIER_S[1:5]:
        r = r * (1 - 0.045 * np.exp(-((ax.u - sb) / 0.012) ** 2))
    return r


def tier_of(s):
    return np.clip(np.searchsorted(TIER_S, s, side='right') - 1, 0, 4)


def render_mir(cv, ax, t, st, spin=0.0, rscale=1.0, form=1.0, cil=1.0, eye=1.0, beat=18.0,
               inner=1.0, body_dn=0.028, exposure=1 / 60, fringe_gaps=True, cil_side=(0.055, 0.995), R=None,
               plates=None):
    """Disegna il miracidio lungo l'asse ax (s=0 papilla, s=1 posteriore).
    form: 0 = primordio indifferenziato (embrione), 1 = larva completa.
    plates: 5 valori (uno per ordine di placche) 1 = attaccate, 0 = già perse."""
    if R is None:
        R = mir_radius(ax, rscale)
    pl = np.ones(5) if plates is None else np.asarray(plates, float)
    z0 = float(np.mean(ax.P[:, 2]))
    render_body(cv, ax, R, dn=body_dn, z=z0, od=0.0013, odc=(0.55, 0.85, 1.25))
    Rf = R

    def M(s, phi, rho):
        return ax.map(s, phi, rho, Rf, spin)

    # granulazione del citoplasma
    X = M(st.gs, st.gphi, st.grho)
    splat_groups(cv, X, st.gr, dn=0.12 * inner, ngroups=5)
    if form > 0.05:
        f = form
        # ghiandola apicale: corpo a fiasco + granuli
        Xa = M(st.as_, st.aphi, st.arho)
        splat_groups(cv, Xa, st.ar, dn=0.14 * f * inner, od=0.012 * f, odc=(0.6, 0.8, 1.2), ngroups=3)
        Xb = M(st.bs, st.bphi, st.brho)
        splat_groups(cv, Xb, 0.45, dn=0.09 * f * inner, ngroups=3)
        # creste fra le placche epidermiche: anelli fra gli ordini e linee longitudinali
        pts_s, pts_p = [], []
        for k, sb in enumerate(TIER_S[1:5]):
            ph = np.linspace(0, 2 * math.pi, 64, endpoint=False)
            pts_s.append(np.full(ph.size, sb))
            pts_p.append(ph)
        for k in range(5):
            sa, sb = TIER_S[k], TIER_S[k + 1]
            for j in range(TIER_N[k]):
                ph = st.tier_off[k] + 2 * math.pi * j / TIER_N[k]
                ss = np.linspace(sa, min(sb, 0.985), 10)
                pts_s.append(ss)
                pts_p.append(np.full(ss.size, ph))
        ss = np.concatenate(pts_s)
        pp = np.concatenate(pts_p)
        keep = pl[tier_of(ss)] > 0.5
        if keep.any():
            Xr = M(ss[keep], pp[keep], np.full(int(keep.sum()), 0.96))
            splat_groups(cv, Xr, 0.5, dn=0.12 * f, ngroups=6)
        keep = pl[tier_of(st.ss)] > 0.5
        if keep.any():
            Xs = M(st.ss[keep], st.sphi[keep], np.full(int(keep.sum()), 0.975))
            splat_groups(cv, Xs, st.sr[keep], dn=0.20 * f, ngroups=6)
    # cellule germinali con nucleo e nucleolo
    for k in range(len(st.cs)):
        c = M(st.cs[k], st.cphi[k], st.crho[k])
        r = st.cr[k] * (0.55 + 0.45 * max(form, 0.3))
        p = ellipsoid(cv.cam, c, np.eye(3), (r, r, r * 0.9))
        add_shape(cv, c[2], p, dn=-0.010 * inner)
        p = ellipsoid(cv.cam, c, np.eye(3), (r * 0.45, r * 0.45, r * 0.4))
        add_shape(cv, c[2], p, dn=0.012 * inner)
        granules(cv, c[2], np.array([c[0]]), np.array([c[1]]), np.array([0.55]), dn=0.25 * inner)
    # macchie oculari: due coppe pigmentate accostate a X
    if eye > 0.01:
        for sgn in (-1, 1):
            c = M(st.eye_s, st.eye_phi + sgn * 0.30, 0.42)
            P_, T_, N1_, N2_ = ax.at(np.array([st.eye_s]))
            tx = T_[0]
            ang = math.atan2(tx[1], tx[0]) + sgn * 0.55
            Re = rotz(ang)
            p = ellipsoid(cv.cam, c, Re, (3.2, 1.7, 1.8))
            if p is not None:
                x0, y0, T = p
                cv.add(c[2], x0, y0, opd=T * np.float32(60.0 * eye), od=T * np.float32(0.55 * eye),
                       odc=(1.0, 1.08, 1.12))
    # cellule a fiamma (ciuffo ciliare tremolante)
    if form > 0.3 and inner > 0.3:
        for k, (fs, fp) in enumerate(st.flame):
            q = np.linspace(0, 1, 9)
            wig = 0.10 * np.sin(2 * math.pi * 9.0 * t + st.flame_ph[k] + q * 3)
            Xf = M(fs + 0.035 * q, np.full(q.size, fp) + wig, np.full(q.size, 0.62))
            splat_groups(cv, Xf, 0.35, dn=0.10 * form, ngroups=1)
    # ciglia sul contorno
    if cil > 0.01:
        gaps = [(sb - 0.012, sb + 0.012) for sb in TIER_S[1:5]] if fringe_gaps else ()
        gaps = list(gaps) + [(TIER_S[k] - 0.01, TIER_S[k + 1] + 0.01) for k in range(5) if pl[k] < 0.5]
        cilia_fringe(cv, ax, R, cil_side[0], cil_side[1], t, z0, density=0.95, length=9.5 * min(1.0, 0.4 + cil),
                     freq=beat, amp=min(1.0, cil), weight=0.75 * min(1.0, cil), gaps=gaps, seed=st.seed,
                     exposure=exposure, nsamp=2)


def straight_axis(head, direction, L=MIR_L, bend=0.0, bend_ph=0.0, n=NAX):
    """Asse dritto (o lievemente flesso) dalla papilla (head) verso la parte posteriore."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    ref = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    side = np.cross(ref, d)
    side /= np.linalg.norm(side)
    s = np.linspace(0, 1, n)
    off = bend * L * (np.sin(math.pi * s + bend_ph) - math.sin(bend_ph) * (1 - s) - math.sin(math.pi + bend_ph) * s)
    P = np.asarray(head, float)[None, :] + np.outer(s * L, -d) + np.outer(off, side)
    return Axis(resample(P, n))


class Swimmer:
    """Cinematica del miracidio libero: elica attorno a una direzione media che gira lentamente."""

    def __init__(self, rng, pos, direction, speed=1600.0, spin_hz=1.5, prec=0.16, turn=0.6, zlim=25.0):
        self.rng = rng
        self.pos = np.array(pos, float)
        d = np.array(direction, float)
        self.d = d / np.linalg.norm(d)
        self.speed = speed
        self.spin = 0.0
        self.spin_w = 2 * math.pi * spin_hz
        self.prec = prec
        self.turn = turn
        self.zlim = zlim
        self.omega_turn = np.zeros(3)
        self.ph = rng.uniform(0, 6.28)

    def step(self, dt, steer=None):
        rng = self.rng
        # direzione media: passeggiata aleatoria lenta, tenuta vicino al piano focale
        self.omega_turn += (rng.normal(0, 1, 3) * self.turn - self.omega_turn) * min(1.0, dt * 1.5)
        w = self.omega_turn.copy()
        if steer is not None:
            w += np.cross(self.d, steer)
        d = self.d + np.cross(w, self.d) * dt
        # resta vicino al piano focale (vetrino sottile): componente z smorzata e richiamo verso z = 0
        d[2] = d[2] * math.exp(-6.0 * dt) - (self.pos[2] / self.zlim) * 2.0 * dt
        self.d = d / np.linalg.norm(d)
        self.spin += self.spin_w * dt
        self.ph += self.spin_w * dt
        ref = np.array([0, 0, 1.0])
        a = np.cross(ref, self.d)
        a /= max(np.linalg.norm(a), 1e-9)
        b = np.cross(self.d, a)
        e = math.cos(self.prec) * self.d + math.sin(self.prec) * (math.cos(self.ph) * a + 0.35 * math.sin(self.ph) * b)
        self.e = e / np.linalg.norm(e)
        self.pos = self.pos + self.e * self.speed * dt
        return self.pos.copy(), self.e.copy(), self.spin
