"""
Ambiente: particolato in sospensione (detriti fini, batteri, fiocchi organici, alghe, diatomee) con
moto browniano e deriva, ripetuto attorno alla camera; sfocatura di movimento quando la camera insegue.
"""
import math

import numpy as np

from .core import ellipsoid, add_shape, granules, rotz, rotx, Cam


ODC_ORG = (0.30, 0.55, 1.10)
ODC_MIN = (0.9, 1.0, 1.1)
ODC_ALGA = (1.15, 0.55, 1.35)
ODC_DIAT = (0.35, 0.75, 1.55)


class Particles:
    def __init__(self, seed, box=(2400.0, 1400.0), zr=(-220.0, 220.0), dens=1.0, kinds=None, drift=(0.0, 4.0),
                 fine_r=(0.4, 1.4)):
        rng = np.random.default_rng(seed)
        self.box = np.array(box, float)
        A = box[0] * box[1] / 1e6        # mm²
        self.items = []
        kinds = kinds or dict(fine=260, bact=90, floc=10, alga=5, diatom=4)
        for kind, n_ in kinds.items():
            n = int(round(n_ * A * dens))
            for _ in range(n):
                it = dict(kind=kind, p=np.array([rng.uniform(0, box[0]), rng.uniform(0, box[1]),
                                                 rng.uniform(*zr)]),
                          v=np.array([rng.normal(drift[0], 3), rng.normal(drift[1], 3), rng.normal(0, 1)]),
                          bf=rng.uniform(0.4, 2.2, 3), bp=rng.uniform(0, 6.28, 3), ba=rng.uniform(0.3, 1.6),
                          ang=rng.uniform(0, 6.28), spin=rng.normal(0, 0.3), tilt=rng.uniform(0, 1.3))
                if kind == 'fine':
                    it['r'] = float(np.exp(rng.uniform(math.log(fine_r[0]), math.log(fine_r[1]))))
                    it['dn'] = rng.uniform(0.05, 0.14)
                    it['od'] = rng.uniform(0.0, 0.25)
                elif kind == 'bact':
                    it['r'] = rng.uniform(0.35, 0.5)
                    it['len'] = rng.uniform(1.5, 3.5)
                    it['ba'] = rng.uniform(1.0, 3.0)
                    it['v'] += rng.normal(0, 6, 3) * (rng.random() < 0.3)
                elif kind == 'floc':
                    m = int(rng.integers(4, 12))
                    it['parts'] = [(rng.normal(0, 7, 3), rng.uniform(2.0, 6.0)) for _ in range(m)]
                    it['grains'] = rng.normal(0, 7, (int(rng.integers(15, 45)), 3))
                    it['ba'] = 0.3
                elif kind == 'alga':
                    it['r'] = rng.uniform(3.5, 7.5)
                    it['ba'] = 0.2
                elif kind == 'diatom':
                    it['L'] = rng.uniform(25, 60)
                    it['ba'] = 0.1
                self.items.append(it)

    def pos(self, it, t, cam):
        p = it['p'] + it['v'] * t
        b = it['ba']
        p = p + b * np.array([math.sin(it['bf'][0] * t + it['bp'][0]) + 0.5 * math.sin(2.9 * it['bf'][1] * t),
                              math.sin(it['bf'][1] * t + it['bp'][1]) + 0.5 * math.sin(3.3 * it['bf'][2] * t),
                              0.5 * math.sin(it['bf'][2] * t + it['bp'][2])])
        # ripetizione periodica attorno alla camera
        bw, bh = self.box
        p[0] = cam.cx + ((p[0] - cam.cx + bw / 2) % bw) - bw / 2
        p[1] = cam.cy + ((p[1] - cam.cy + bh / 2) % bh) - bh / 2
        return p

    def render(self, cv, t, cam_vel=(0.0, 0.0), exposure=1 / 60, nblur=1, gain=1.0, alga=True, keep=None):
        """keep(p) -> bool: facoltativo, esclude le particelle (es. dentro un tessuto)."""
        cam = cv.cam
        x0, y0, x1, y1 = cam.view(margin_px=120)
        # sfocatura di movimento: campioni lungo lo spostamento durante l'esposizione
        vx, vy = cam_vel
        sh = math.hypot(vx, vy) * exposure * cam.s
        nb = max(nblur, min(12, int(sh / 2.0) + 1))
        offs = [(-(k / max(nb - 1, 1) - 0.5) * vx * exposure, -(k / max(nb - 1, 1) - 0.5) * vy * exposure)
                for k in range(nb)] if nb > 1 else [(0.0, 0.0)]
        fx, fy, fz, fr, fd, fo = [], [], [], [], [], []
        for it in self.items:
            p = self.pos(it, t, cam)
            if p[0] < x0 - 60 or p[0] > x1 + 60 or p[1] < y0 - 60 or p[1] > y1 + 60:
                continue
            if keep is not None and not keep(p):
                continue
            k = it['kind']
            if k == 'fine':
                for ox, oy in offs:
                    fx.append(p[0] + ox)
                    fy.append(p[1] + oy)
                    fz.append(p[2])
                    fr.append(it['r'])
                    fd.append(it['dn'] * gain / nb)
                    fo.append(it['od'] * gain / nb)
            elif k == 'bact':
                ang = it['ang'] + it['spin'] * t
                d = np.array([math.cos(ang), math.sin(ang)]) * it['len'] / 2
                for ox, oy in offs:
                    for q in (-1, -0.33, 0.33, 1):
                        fx.append(p[0] + ox + q * d[0])
                        fy.append(p[1] + oy + q * d[1])
                        fz.append(p[2])
                        fr.append(it['r'])
                        fd.append(0.08 * gain / nb)
                        fo.append(0.0)
            elif k == 'floc':
                R = rotz(it['ang'] + it['spin'] * 0.3 * t) @ rotx(it['tilt'])
                for off, r in it['parts']:
                    c = p + R @ off
                    for ox, oy in offs[::max(1, len(offs) // 3)]:
                        e = ellipsoid(cam, c + np.array([ox, oy, 0]), R, (r * 1.3, r, r * 0.8))
                        add_shape(cv, c[2], e, dn=0.010 * gain / min(nb, 3), od=0.0025 * gain / min(nb, 3), odc=ODC_ORG)
                G = p + it['grains'] @ R.T
                for ox, oy in offs:
                    fx.extend(G[:, 0] + ox)
                    fy.extend(G[:, 1] + oy)
                    fz.extend(G[:, 2])
                    fr.extend([0.6] * len(G))
                    fd.extend([0.08 * gain / nb] * len(G))
                    fo.extend([0.15 * gain / nb] * len(G))
            elif k == 'alga' and alga:
                r = it['r']
                for ox, oy in offs[::max(1, len(offs) // 3)]:
                    c = p + np.array([ox, oy, 0])
                    e = ellipsoid(cam, c, rotz(it['ang']), (r * 1.1, r, r))
                    add_shape(cv, p[2], e, dn=0.018 * gain / min(nb, 3), od=0.020 * gain / min(nb, 3), odc=ODC_ALGA)
            elif k == 'diatom':
                L = it['L']
                R = rotz(it['ang'] + it['spin'] * 0.1 * t) @ rotx(0.2)
                for ox, oy in offs[::max(1, len(offs) // 3)]:
                    c = p + np.array([ox, oy, 0])
                    e = ellipsoid(cam, c, R, (L / 2, L * 0.11, L * 0.08))
                    add_shape(cv, p[2], e, dn=0.05 * gain / min(nb, 3), od=0.012 * gain / min(nb, 3), odc=ODC_DIAT)
                # strie trasversali
                q = np.linspace(-0.85, 0.85, int(L / 1.2))
                X = p[None, :] + np.outer(q * L / 2, R[:, 0])
                for ox, oy in offs[::max(1, len(offs) // 3)]:
                    fx.extend(X[:, 0] + ox)
                    fy.extend(X[:, 1] + oy)
                    fz.extend(X[:, 2])
                    fr.extend([0.45] * len(X))
                    fd.extend([0.12 * gain] * len(X))
                    fo.extend([0.0] * len(X))
        if not fx:
            return
        fx, fy, fz = np.array(fx), np.array(fy), np.array(fz)
        fr, fd, fo = np.array(fr), np.array(fd), np.array(fo)
        # raggruppa per profondità
        zq = np.round((fz - cam.zf) / 12.0)
        for zk in np.unique(zq):
            m = zq == zk
            zz = float(np.mean(fz[m]))
            # dn e od variano per particella: si usa la media pesata del gruppo con pesi individuali
            granules_weighted(cv, zz, fx[m], fy[m], fr[m], fd[m], fo[m])


def granules_weighted(cv, z, X, Y, r, dn, od):
    """Come granules(), ma con Δn e densità ottica per singolo granulo."""
    from .core import splat_patch, blur_patch
    cam = cv.cam
    px, py = cam.px(X, Y)
    s = cam.s
    vol = (4.0 / 3.0) * math.pi * r ** 3
    sig = max(0.45, 0.55 * float(np.mean(r)) * s)
    p = blur_patch(splat_patch(px, py, vol * dn * 1000.0 * s * s), sig)
    if p is None:
        return
    q = blur_patch(splat_patch(px, py, vol * od * s * s), sig) if np.any(od > 0) else None
    if q is not None:
        cv.add(z, p[0], p[1], opd=p[2], od=q[2], odc=ODC_ORG)
    else:
        cv.add(z, p[0], p[1], opd=p[2])


class Dust:
    """Polvere sull'ottica: ferma rispetto all'inquadratura (non segue il preparato), molto sfocata."""

    def __init__(self, seed, n=9):
        rng = np.random.default_rng(seed)
        self.spots = [(rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(6, 22), rng.uniform(0.5, 1.0)) for _ in range(n)]
        self.specks = [(rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.8, 1.6)) for _ in range(6)]

    def od_map(self, shape):
        import cv2
        Hh, Ww = shape
        m = np.zeros((Hh // 4, Ww // 4), np.float32)
        for (u, v, r, a) in self.spots:
            cv2.circle(m, (int(u * Ww / 4), int(v * Hh / 4)), int(r), a * 0.05, -1, lineType=cv2.LINE_AA)
            cv2.circle(m, (int(u * Ww / 4), int(v * Hh / 4)), int(r * 0.6), -a * 0.02, -1, lineType=cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), 4)
        m = cv2.resize(m, (Ww, Hh), interpolation=cv2.INTER_LINEAR)
        for (u, v, r) in self.specks:
            cv2.circle(m, (int(u * Ww), int(v * Hh)), int(r * 2), 0.06, -1, lineType=cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), 1.2)
        return np.repeat(m[..., None], 3, axis=2) * np.array([1.0, 1.05, 1.1], np.float32)
