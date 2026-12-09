"""
Fasciola hepatica adulta in macrofotografia su fondo nero, come nell'apertura e nella chiusura del video
di riferimento (Bennett & Barlow 2021): corpo fogliforme color crema-rosato, traslucido ai margini, ciechi
intestinali ramificati scuri, cono cefalico con ventosa orale, ventosa ventrale, utero con uova bruno-dorate.

Qui non c'è DIC. Ogni pixel riceve coordinate corporee (u lungo l'asse, v laterale, -1..1) proiettandolo
sull'asse deformato; da quelle si ricavano lo spessore, le mappe anatomiche (disegnate una volta in uno
spazio 'a riposo') e le normali della superficie. Illuminazione:
  * luce diffusa dentro il tessuto (campo scuro): il centro spesso è luminoso, i margini sottili restano
    traslucidi; ciechi pieni di ematina, utero e uova assorbono;
  * luce dall'alto a sinistra: diffusa e speculare 'bagnata' (muco);
  * spine del tegumento come minuscole faccette inclinate: scintillano quando il corpo si muove.
Misure (a riposo): lunghezza 27 mm, larghezza massima 12 mm (adulti: fino a circa 30 × 13-15 mm).
"""
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .core import W, H, RS, MG, smooth, gblur
from .scena import Shot, kf
from .testi import fade_in_out

L0 = 27000.0          # µm, lunghezza a riposo
WH = 6000.0           # µm, semilarghezza massima a riposo
RT = 0.10             # px/µm della tessitura a riposo (100 px/mm)
PAD = 24
NXT = int(L0 * RT) + 2 * PAD
NYT = int(2 * WH * RT) + 2 * PAD

U_OS, R_OS = 0.024, 480.0      # ventosa orale (u, raggio µm)
U_VS, R_VS = 0.145, 780.0      # ventosa ventrale
U_PORE = 0.104                 # poro genitale, appena davanti alla ventosa ventrale
U_PH = 0.056                   # faringe

C_TISSUE = np.array([0.84, 0.58, 0.39], np.float32)     # crema-rosato (lineare)
OD_GUT = np.array([1.00, 1.22, 1.42], np.float32)       # contenuto dei ciechi (ematina): bruno-grigio scuro
OD_UT = np.array([0.75, 1.10, 1.55], np.float32)        # uova nell'utero: bruno-dorato
OD_PINK = np.array([0.0, 0.32, 0.22], np.float32)       # regione anteriore rosata (sangue)
OD_AP = np.array([0.25, 0.95, 0.85], np.float32)        # apertura delle ventose: rosso scuro


def sm(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def prof(u):
    """Semilarghezza relativa a riposo (0..1): cono cefalico, spalle, corpo a foglia, coda smussata."""
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    cone = 0.118 + 0.150 * np.clip(u / 0.12, 0, 1.6) ** 0.85
    sh = sm((u - 0.112) / 0.088)
    front = 0.84 + 0.16 * sm((u - 0.18) / 0.20)
    q = np.clip(1.0 - np.abs((u - 0.38) / 0.62) ** 2.0, 0.0, 1.0)
    body = np.where(u < 0.38, front, q ** 0.78)
    w = cone * (1 - sh) + body * sh
    xa = np.clip(u * L0 / 640.0, 0.0, 1.0)            # punta anteriore arrotondata (r ~ 0,65 mm)
    xp = np.clip((1.0 - u) * L0 / 700.0, 0.0, 1.0)    # coda appuntita ma smussata
    return w * np.sqrt(np.clip(xa * (2 - xa), 0.0, 1.0)) * np.clip(xp * (2 - xp), 0.0, 1.0) ** 0.35


def half_thick(u):
    """Semispessore (µm) al centro della sezione."""
    return np.interp(u, [0.0, 0.03, 0.08, 0.16, 0.30, 0.55, 0.80, 1.0],
                     [300.0, 420.0, 460.0, 640.0, 600.0, 520.0, 420.0, 240.0])


def thick_rest(u, v):
    """Spessore (µm) a riposo: sezione appiattita con margini sottili."""
    av = np.minimum(np.abs(v), 1.0)
    return 2.0 * half_thick(u) * np.clip(1.0 - av ** 1.8, 0.0, 1.0) ** 0.85


# ------------------------------------------------------------------------------------------ anatomia
def _to_tex(x, y):
    return x * RT + PAD, (y + WH) * RT + PAD


class Anatomy:
    """Mappe anatomiche nello spazio a riposo (x lungo l'asse, y laterale, µm), con piramide di livelli."""

    def __init__(self, seed=3):
        self.rng = np.random.default_rng(seed)
        self.uu = np.linspace(0, 1, 2001)
        self.wr = WH * prof(self.uu)
        maps = {}
        maps['gut'] = self._gut()
        maps['ut'], self.ut_eggs = self._uterus()
        maps['vit'] = self._vitellaria()
        maps['tes'] = self._gonads()
        maps['mus'], maps['ap'], maps['rel'] = self._suckers()
        maps['pink'] = self._pink()
        maps['bump'], maps['mot'] = self._relief()
        for k, sg in (('gut', 5.0), ('ut', 2.5), ('vit', 1.5), ('tes', 4.0), ('pink', 6.0)):
            maps[k] = gblur(maps[k].astype(np.float32), sg)
        self.names = list(maps)
        # gruppi di al più 4 canali (limite delle funzioni di OpenCV), piramide di 4 livelli
        self.groups = [self.names[i:i + 4] for i in range(0, len(self.names), 4)]
        self.levels = []
        lv = [np.ascontiguousarray(np.stack([maps[k] for k in gr], -1).astype(np.float32)) for gr in self.groups]
        for _ in range(4):
            self.levels.append(lv)
            lv = [cv2.pyrDown(a) for a in lv]

    # -------------------------------------------------------------- utilità
    def w_at(self, x):
        return np.interp(x / L0, self.uu, self.wr)

    def v_of(self, x, y):
        return y / np.maximum(self.w_at(x), 1.0)

    def _canvas(self):
        return np.zeros((NYT, NXT), np.uint8)

    @staticmethod
    def _poly(img, pts, width_um, val=255):
        """Segmenti con larghezza variabile (µm) su un'immagine uint8 (antialias)."""
        pts = np.asarray(pts, float)
        wd = np.broadcast_to(np.asarray(width_um, float), (len(pts),))
        cx, cy = _to_tex(pts[:, 0], pts[:, 1])
        sh = 4
        for i in range(len(pts) - 1):
            t = max(1, int(round(0.5 * (wd[i] + wd[i + 1]) * RT)))
            cv2.line(img, (int(cx[i] * 16), int(cy[i] * 16)), (int(cx[i + 1] * 16), int(cy[i + 1] * 16)),
                     val, t, cv2.LINE_AA, sh)
            cv2.circle(img, (int(cx[i + 1] * 16), int(cy[i + 1] * 16)), int(t * 8), val, -1, cv2.LINE_AA, sh)

    def _noise(self, sig_px, shape=None, aniso=None):
        shape = shape or (NYT, NXT)
        n = self.rng.standard_normal(shape).astype(np.float32)
        if aniso:
            n = cv2.GaussianBlur(n, (0, 0), sigmaX=aniso[0], sigmaY=aniso[1])
        else:
            n = gblur(n, sig_px)
        return n / (n.std() + 1e-6)

    def _grid(self):
        xs = (np.arange(NXT, dtype=np.float32) + 0.5 - PAD) / RT
        ys = (np.arange(NYT, dtype=np.float32) + 0.5 - PAD) / RT - WH
        return np.meshgrid(xs, ys)

    # -------------------------------------------------------------- ciechi intestinali
    def trunk_y(self, x, side):
        u = x / L0
        f = 0.37 * sm((u - 0.104) / 0.085) - 0.10 * sm((u - 0.86) / 0.10)
        # attorno alla ventosa ventrale i tronchi passano lateralmente
        y = side * np.maximum(f * self.w_at(x), (R_VS + 380.0) * np.exp(-((u - U_VS) / 0.04) ** 2) * sm((u - 0.104) / 0.03))
        return y

    def _gut(self):
        img = self._canvas()
        rng = self.rng
        self.gut_paths = []
        for side in (-1, 1):
            xs = np.linspace(0.104 * L0, 0.955 * L0, 260)
            ys = self.trunk_y(xs, side) + 70.0 * np.sin(xs / 900.0 + 2 * side) * sm((xs / L0 - 0.15) / 0.1)
            trunk = np.column_stack([xs, ys])
            self._poly(img, trunk, np.interp(xs / L0, [0.10, 0.2, 0.9, 0.955], [260, 380, 300, 180]))
            self.gut_paths.append(trunk)
            # diverticoli laterali (molti, ramificati) e mediali (corti)
            u = 0.128
            while u < 0.94:
                x0 = u * L0
                y0 = float(self.trunk_y(np.array([x0]), side)[0])
                self._branch(img, x0, y0, side, outward=True, depth=0,
                             ang=side * (math.pi / 2) - side * rng.uniform(0.25, 0.50) * (1 if u > 0.2 else -0.6),
                             width=rng.uniform(165, 205))
                if 0.30 < u < 0.92 and rng.random() < 0.45:
                    self._branch(img, x0, y0, side, outward=False, depth=0,
                                 ang=-side * (math.pi / 2) + side * rng.uniform(0.3, 0.6), width=rng.uniform(120, 150))
                u += rng.uniform(0.019, 0.026)
        g = img.astype(np.float32) / 255.0
        g = gblur(g, 0.8)
        patch = np.clip(0.78 + 0.22 * self._noise(10), 0.45, 1.0)
        return g * patch

    def _branch(self, img, x, y, side, outward, depth, ang, width, maxL=None):
        """Diverticolo dei ciechi: cresce verso il margine (o verso il centro) piegando verso la coda,
        con biforcazioni soprattutto nella metà esterna (aspetto dendritico, rami che non si incrociano)."""
        rng = self.rng
        pts = [(x, y)]
        wd = [width]
        step = 110.0
        L = 0.0
        lim = rng.uniform(0.91, 0.95) if outward else rng.uniform(0.10, 0.20)
        if maxL is None:
            maxL = 7000.0 if outward else rng.uniform(350, 900)
        nsplit = 0
        while L < maxL:
            ang += rng.normal(0, 0.045)
            # piega verso la coda
            tx, ty = math.cos(ang) + 0.035, math.sin(ang)
            ang = math.atan2(ty, tx)
            x += step * math.cos(ang)
            y += step * math.sin(ang)
            L += step
            v = y / max(float(self.w_at(np.array([x]))[0]), 1.0)
            if x > 0.975 * L0 or x < 0.11 * L0:
                break
            if outward and abs(v) > lim:
                break
            if (not outward) and abs(v) < lim:
                break
            width = max(65.0, width * 0.982)
            pts.append((x, y))
            wd.append(width)
            pr = 0.0
            if outward and depth < 2 and L > 350 and nsplit < 3:
                pr = (0.05 + 0.10 * sm((abs(v) - 0.5) / 0.3)) * (1.0 if depth == 0 else 0.6)
            if rng.random() < pr:
                nsplit += 1
                d = rng.choice([-1, 1]) * rng.uniform(0.22, 0.36)
                self._branch(img, x, y, side, outward, depth + 1, ang + d, width * 0.78,
                             maxL=rng.uniform(500, 1500))
                ang -= 0.45 * d
        if len(pts) > 1:
            self._poly(img, pts, wd)

    # -------------------------------------------------------------- utero con uova
    def _uterus(self):
        rng = self.rng
        # rosetta di anse tra la ventosa ventrale e l'ovario
        n = 1400
        tau = np.linspace(0, 1, n)
        xa, xb = 0.300 * L0, 0.178 * L0
        x = xa + (xb - xa) * tau + 520 * np.sin(2 * math.pi * 6.0 * tau + 0.4) * (0.6 + 0.4 * np.sin(2 * math.pi * 1.3 * tau))
        env = np.clip(np.sin(math.pi * np.clip(tau * 1.08, 0, 1)), 0, 1) ** 0.6
        y = (1150 * np.sin(2 * math.pi * 3.5 * tau + 1.0) * (0.75 + 0.25 * np.cos(2 * math.pi * 2.2 * tau))
             + 260 * np.sin(2 * math.pi * 11 * tau)) * (0.35 + 0.65 * env)
        # metraterm: dal bordo anteriore della rosetta al poro genitale, accanto alla ventosa ventrale
        m = 160
        from scipy.interpolate import CubicSpline
        cp = np.array([(xb, y[-1]), (0.165 * L0, 1000.0), (U_VS * L0, R_VS + 230.0),
                       (0.124 * L0, 640.0), (U_PORE * L0 + 140.0, 140.0), (U_PORE * L0, 20.0)])
        ch = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(cp, axis=0), axis=1))])
        cs = CubicSpline(ch, cp, bc_type='natural')
        tm = np.linspace(0, ch[-1], m)
        xm, ym = cs(tm)[:, 0], cs(tm)[:, 1]
        path = np.concatenate([np.column_stack([x, y]), np.column_stack([xm, ym])])
        rad = np.concatenate([np.full(n, 300.0), np.linspace(170, 45, m)])
        # uova distribuite nel tubo (più strati: si sovrappongono in proiezione)
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        ne = int(cum[-1] / 11.0)
        sp = rng.uniform(0, cum[-1], ne)
        px = np.interp(sp, cum, path[:, 0])
        py = np.interp(sp, cum, path[:, 1])
        rr = np.interp(sp, cum, rad)
        a = rng.uniform(0, 2 * math.pi, ne)
        rho = np.sqrt(rng.uniform(0, 1, ne)) * rr
        ex, ey = px + rho * np.cos(a), py + rho * np.sin(a)
        eang = rng.uniform(0, math.pi, ne)
        img = np.zeros((NYT, NXT), np.float32)
        ea, eb = 70.0 * RT, 38.0 * RT
        k = int(math.ceil(ea + 2))
        gy, gx = np.mgrid[-k:k + 1, -k:k + 1].astype(np.float32)
        cx, cy = _to_tex(ex, ey)
        for i in range(ne):
            fx, fy = cx[i] - math.floor(cx[i]), cy[i] - math.floor(cy[i])
            c, s = math.cos(eang[i]), math.sin(eang[i])
            dx, dy = gx - fx, gy - fy
            q = ((dx * c + dy * s) / ea) ** 2 + ((-dx * s + dy * c) / eb) ** 2
            blob = np.clip(1.25 - q, 0, 1) ** 0.8 * 0.55
            X0, Y0 = int(math.floor(cx[i])) - k, int(math.floor(cy[i])) - k
            if 0 <= X0 and X0 + 2 * k + 1 < NXT and 0 <= Y0 and Y0 + 2 * k + 1 < NYT:
                img[Y0:Y0 + 2 * k + 1, X0:X0 + 2 * k + 1] += blob
        self.ut_path = path
        return np.clip(img, 0, 2.5), (ex, ey)

    # -------------------------------------------------------------- vitellaria
    def _vitellaria(self):
        rng = self.rng
        nc = 1300
        xs = rng.uniform(0.165 * L0, 0.985 * L0, nc * 3)
        vs = rng.uniform(-0.97, 0.97, nc * 3)
        u = xs / L0
        tr = np.abs(self.trunk_y(xs, 1)) / np.maximum(self.w_at(xs), 1.0)
        lateral = np.abs(vs) > tr + 0.02
        post = u > 0.835
        keep = (lateral | post) & (np.abs(vs) < 0.97 - 0.05 * (u < 0.2))
        xs, vs = xs[keep][:nc], vs[keep][:nc]
        ys = vs * self.w_at(xs)
        img = np.zeros((NYT, NXT), np.float32)
        fx, fy = [], []
        for x0, y0 in zip(xs, ys):
            k = rng.integers(6, 14)
            fx.append(x0 + rng.normal(0, 130, k))
            fy.append(y0 + rng.normal(0, 130, k))
        fx, fy = np.concatenate(fx), np.concatenate(fy)
        ok = np.abs(fy) < 0.975 * self.w_at(fx)
        cx, cy = _to_tex(fx[ok], fy[ok])
        xi = np.clip(cx.astype(int), 0, NXT - 1)
        yi = np.clip(cy.astype(int), 0, NYT - 1)
        np.add.at(img, (yi, xi), 1.0)
        img = gblur(img, 3.2) * 28.0
        # dotti vitellini trasversali verso la ghiandola di Mehlis
        duct = self._canvas()
        for side in (-1, 1):
            tt = np.linspace(0, 1, 40)
            xd = 0.335 * L0 - 0.022 * L0 * np.sin(math.pi * tt) - 0.01 * L0 * tt
            yd = side * tt * 0.80 * self.w_at(xd)
            self._poly(duct, np.column_stack([xd, yd]), 70)
        img = np.clip(img, 0, 1.6) + duct.astype(np.float32) / 255.0 * 0.45
        return img

    # -------------------------------------------------------------- testicoli, ovario, ghiandola di Mehlis
    def _dendrite(self, img, x, y, ang, width, vlim, maxL, depth=0):
        rng = self.rng
        pts = [(x, y)]
        wd = [width]
        L = 0.0
        while L < maxL:
            ang += rng.normal(0, 0.16)
            x += 70.0 * math.cos(ang)
            y += 70.0 * math.sin(ang)
            L += 70.0
            if abs(y) > vlim * float(self.w_at(np.array([x]))[0]):
                break
            pts.append((x, y))
            wd.append(width)
            width = max(55.0, width * 0.985)
            if depth < 2 and L > 200 and rng.random() < 0.10:
                d = rng.choice([-1, 1]) * rng.uniform(0.35, 0.7)
                self._dendrite(img, x, y, ang + d, width * 0.85, vlim, rng.uniform(250, 700), depth + 1)
                ang -= 0.4 * d
        if len(pts) > 1:
            self._poly(img, pts, wd)

    def _testis(self, img, xa, xb, vlim):
        rng = self.rng
        xs = np.linspace(xa, xb, 50)
        ys = 160.0 * np.sin(xs / 700.0 + rng.uniform(0, 6))
        self._poly(img, np.column_stack([xs, ys]), 120)
        x0 = xa + 120
        while x0 < xb - 100:
            y0 = float(np.interp(x0, xs, ys))
            for side in (-1, 1):
                if rng.random() < 0.85:
                    a = side * math.pi / 2 + rng.normal(0, 0.35) + 0.25 * side * (1 if x0 > 0.5 * (xa + xb) else -1)
                    self._dendrite(img, x0, y0, a, 100.0, vlim, rng.uniform(900, 2600))
            x0 += rng.uniform(180, 300)

    def _gonads(self):
        img = self._canvas()
        self._testis(img, 0.385 * L0, 0.575 * L0, 0.42)
        self._testis(img, 0.600 * L0, 0.815 * L0, 0.40)
        # ovario ramificato (da un lato), davanti ai testicoli
        rng = self.rng
        for k in range(6):
            self._dendrite(img, 0.322 * L0, 0.10 * WH, rng.uniform(0.6, 2.5) * (1 if k % 2 else -1) * 0.5 + 1.2,
                           90.0, 0.42, rng.uniform(500, 1100))
        t = img.astype(np.float32) / 255.0
        X, Y = self._grid()
        meh = np.exp(-(((X - 0.335 * L0) / 300.0) ** 2 + (Y / 280.0) ** 2))
        return gblur(t, 1.0) * 0.6 + 0.5 * meh

    # -------------------------------------------------------------- ventose, faringe, sacco del cirro
    def _suckers(self):
        X, Y = self._grid()
        mus = np.zeros_like(X)
        ap = np.zeros_like(X)
        rel = np.zeros_like(X)
        for uc, R, hr in ((U_OS, R_OS, 150.0), (U_VS, R_VS, 230.0)):
            r = np.hypot(X - uc * L0, Y)
            ring = np.exp(-((r - 0.66 * R) / (0.30 * R)) ** 2)
            mus += ring * (1.0 if uc == U_VS else 0.8)
            ap += 1.0 - sm((r - 0.20 * R) / (0.16 * R))
            rel += hr * ring - 0.9 * hr * (1.0 - sm((r - 0.12 * R) / (0.30 * R)))
            # cuscinetto attorno
            rel += 0.35 * hr * np.exp(-(r / (1.25 * R)) ** 2)
        # faringe
        q = ((X - U_PH * L0) / 360.0) ** 2 + (Y / 250.0) ** 2
        mus += 0.75 * np.exp(-q * 1.6)
        rel += 70.0 * np.exp(-q)
        # sacco del cirro e poro genitale
        q = ((X - 0.122 * L0) / 520.0) ** 2 + ((Y - 40.0) / 200.0) ** 2
        mus += 0.55 * np.exp(-q * 1.5)
        rp = np.hypot(X - U_PORE * L0, Y - 20.0)
        ap += 0.55 * np.exp(-(rp / 75.0) ** 2)
        rel -= 40.0 * np.exp(-(rp / 90.0) ** 2)
        return mus, np.clip(ap, 0, 1), rel

    def _pink(self):
        X, Y = self._grid()
        p = np.exp(-((X - 0.16 * L0) / (0.075 * L0)) ** 2) * np.exp(-(Y / 1900.0) ** 2)
        return p * (0.8 + 0.2 * self._noise(14))

    def _relief(self):
        # pieghe trasversali fini (muscolatura), raggrinzimenti ampi, macchiettatura
        wr = self._noise(0, aniso=(3.5, 16.0))
        big = self._noise(24)
        bump = 2.2 * wr + 16.0 * big
        mot = 0.6 * self._noise(6) + 0.4 * self._noise(30)
        return bump, mot


# ------------------------------------------------------------------------------------------ corpo in moto
class Body:
    """Asse del corpo nel mondo (µm) e sua deformazione nel tempo."""

    def __init__(self, center, heading, seed=0, amp=1.0, cone_amp=1.0, N=700):
        self.center = np.asarray(center, float)
        self.heading = heading
        self.N = N
        self.u = np.linspace(0.0, 1.0, N)
        self.amp, self.cone_amp = amp, cone_amp
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0, 2 * math.pi, 12)

    def state(self, t):
        u, ph, a = self.u, self.ph, self.amp
        # contrazioni peristaltiche lente (allungamento locale) che scorrono lungo il corpo
        lam = 1.0 + a * (0.055 * np.sin(2 * math.pi * (1.1 * u - 0.13 * t) + ph[0])
                         + 0.030 * np.sin(2 * math.pi * (2.3 * u + 0.09 * t) + ph[1]))
        # il cono si allunga e si accorcia
        cone = sm((0.13 - u) / 0.05)
        lam *= 1.0 + self.cone_amp * cone * (0.10 * math.sin(2 * math.pi * 0.21 * t + ph[2])
                                             + 0.05 * math.sin(2 * math.pi * 0.47 * t + ph[3]))
        g = 1.0 + 0.018 * a * math.sin(2 * math.pi * 0.06 * t + ph[4])
        du = np.diff(u)
        seg = 0.5 * (lam[1:] + lam[:-1]) * du * L0 * g
        s = np.concatenate([[0.0], np.cumsum(seg)])
        # curvatura: flessione lenta del corpo + oscillazioni del cono
        kap = a * (0.55 * math.sin(2 * math.pi * 0.045 * t + ph[5]) * np.sin(math.pi * u)
                   + 0.35 * np.sin(2 * math.pi * (0.8 * u - 0.07 * t) + ph[6])) / L0
        kap += self.cone_amp * cone * (2.6 * math.sin(2 * math.pi * 0.17 * t + ph[7])
                                       + 1.2 * math.sin(2 * math.pi * 0.39 * t + ph[8])) / L0
        th = np.concatenate([[0.0], np.cumsum(0.5 * (kap[1:] + kap[:-1]) * np.diff(s))])
        i0 = self.N // 2
        th = th - th[i0] + self.heading
        dx = np.cos(th[:-1]) * np.diff(s)
        dy = np.sin(th[:-1]) * np.diff(s)
        P = np.zeros((self.N, 2))
        P[1:, 0] = np.cumsum(dx)
        P[1:, 1] = np.cumsum(dy)
        P -= P[i0]
        P += self.center
        return dict(P=P, lam=lam, th=th, s=s, t=t)


def body_point(st, u, v=0.0):
    """Posizione nel mondo di un punto corporeo (u, v) nello stato st."""
    P, th, lam = st['P'], st['th'], st['lam']
    uu = np.linspace(0, 1, len(P))
    x = np.interp(u, uu, P[:, 0])
    y = np.interp(u, uu, P[:, 1])
    a = np.interp(u, uu, th)
    w = WH * prof(u) / math.sqrt(np.interp(u, uu, lam))
    return np.array([x - math.sin(a) * v * w, y + math.cos(a) * v * w])


# ------------------------------------------------------------------------------------------ rendering
class MacroCam:
    def __init__(self, cx, cy, s, light=(-0.55, -0.62, 0.56), exposure=1.0):
        self.cx, self.cy, self.s = cx, cy, s * RS
        self.light = np.asarray(light, float) / np.linalg.norm(light)
        self.exposure = exposure

    def world(self, px, py):
        """px, py: coordinate continue dello schermo (0..W, 0..H)."""
        return (px - W / 2) / self.s + self.cx, (py - H / 2) / self.s + self.cy

    def px(self, X, Y):
        return (np.asarray(X) - self.cx) * self.s + W / 2, (np.asarray(Y) - self.cy) * self.s + H / 2


def _hash(i, j, k):
    h = (i * 73856093) ^ (j * 19349663) ^ (k * 83492791)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float32) / float(0xFFFFFF)


def render_adult(cam, anat, st, t, ripple=1.0, glint=1.0):
    """-> (rgb lineare H×W×3, alfa del corpo H×W, info). Fondo nero."""
    P, lam, th = st['P'], st['lam'], st['th']
    N = len(P)
    g = 4
    Wc, Hc = W // g, H // g
    xs = (np.arange(Wc) + 0.5) * g
    ys = (np.arange(Hc) + 0.5) * g
    Xc, Yc = np.meshgrid(*cam.world(xs, ys))
    pts = np.column_stack([Xc.ravel(), Yc.ravel()])
    tree = cKDTree(P)
    _, i0 = tree.query(pts)
    best_d2 = np.full(len(pts), np.inf)
    best_f = np.zeros(len(pts))
    best_sd = np.zeros(len(pts))
    for di in (-1, 0):
        ia = np.clip(i0 + di, 0, N - 2)
        A = P[ia]
        B = P[ia + 1]
        AB = B - A
        L2 = (AB ** 2).sum(1) + 1e-9
        tt = np.clip(((pts - A) * AB).sum(1) / L2, 0.0, 1.0)
        Q = A + AB * tt[:, None]
        dv = pts - Q
        d2 = (dv ** 2).sum(1)
        cr = AB[:, 0] * dv[:, 1] - AB[:, 1] * dv[:, 0]
        sd = np.sign(cr) * np.sqrt(d2)
        b = d2 < best_d2
        best_d2 = np.where(b, d2, best_d2)
        best_f = np.where(b, ia + tt, best_f)
        best_sd = np.where(b, sd, best_sd)
    F = cv2.resize(best_f.reshape(Hc, Wc).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    D = cv2.resize(best_sd.reshape(Hc, Wc).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    u = F / np.float32(N - 1)
    lam_p = np.interp(u, st_u(N), lam).astype(np.float32)
    w_rest = (WH * prof(u)).astype(np.float32)
    w_now = w_rest / np.sqrt(lam_p)
    s = cam.s
    e = np.abs(D) - w_now
    alpha = np.clip(0.5 - e * s, 0.0, 1.0).astype(np.float32)
    rgb = np.zeros((H, W, 3), np.float32)
    ys_, xs_ = np.nonzero(alpha > 0)
    if len(ys_) == 0:
        return rgb, alpha, {}
    y0, y1 = max(0, ys_.min() - 3), min(H, ys_.max() + 4)
    x0, x1 = max(0, xs_.min() - 3), min(W, xs_.max() + 4)
    sl = (slice(y0, y1), slice(x0, x1))
    u = u[sl]
    Dv = D[sl]
    wn = w_now[sl]
    lp = lam_p[sl]
    v = np.clip(Dv / np.maximum(wn, 1.0), -1.2, 1.2)
    a = alpha[sl]
    # mappe anatomiche (livello adatto alla scala)
    lev = 0
    while lev < 3 and RT / 2 ** (lev + 1) >= s * 0.95:
        lev += 1
    f = 1.0 / 2 ** lev
    xr = u * L0
    yr = np.clip(v, -1, 1) * w_rest[sl]
    mx = ((xr * RT + PAD - 0.5) * f - 0.5 * (1 - f)).astype(np.float32)
    my = (((yr + WH) * RT + PAD - 0.5) * f - 0.5 * (1 - f)).astype(np.float32)
    ch = {}
    for gr, tex in zip(anat.groups, anat.levels[lev]):
        M = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if M.ndim == 2:
            M = M[..., None]
        for i, k in enumerate(gr):
            ch[k] = M[..., i]
    # spessore e quota della superficie superiore (ventrale)
    T = thick_rest(u, v).astype(np.float32) / np.sqrt(lp)
    T = T * np.clip(a * 1.5, 0, 1)
    arc = np.interp(u, st_u(N), st['s']).astype(np.float32)
    av = np.abs(v)
    marg = sm((av - 0.50) / 0.50) ** 2
    zr = ripple * marg * (
        260.0 * np.sin(2 * math.pi * (arc / 6200.0 - 0.17 * t) + np.where(v > 0, 0.0, 2.1))
        + 120.0 * np.sin(2 * math.pi * (arc / 2900.0 + 0.11 * t) + np.where(v > 0, 1.3, 4.0)))
    Z = 0.5 * T + zr * a + (ch['bump'] + ch['rel']) * np.clip(T / 350.0, 0, 1)
    gy, gx = np.gradient(Z)
    nx, ny = -gx * s, -gy * s
    nn = np.sqrt(nx * nx + ny * ny + 1.0)
    nx, ny, nz = nx / nn, ny / nn, 1.0 / nn
    l = cam.light
    ndl = np.clip(nx * l[0] + ny * l[1] + nz * l[2], 0, 1)
    hv = l + np.array([0, 0, 1.0])
    hv /= np.linalg.norm(hv)
    ndh = np.clip(nx * hv[0] + ny * hv[1] + nz * hv[2], 0, 1)
    fres = 0.04 + 0.96 * (1 - nz) ** 5
    # tessuto: diffusione interna (campo scuro) + luce dall'alto
    k_int = np.clip(T / 520.0, 0.22, 1.0)
    od = (ch['gut'][..., None] * OD_GUT * 1.05 + ch['ut'][..., None] * OD_UT * 0.85
          + ch['pink'][..., None] * OD_PINK + ch['ap'][..., None] * OD_AP * 0.9) * k_int[..., None]
    od += (0.07 * ch['mot'])[..., None]
    scat = 1.0 + 0.55 * ch['vit'] + 0.55 * ch['tes'] + 0.45 * ch['mus']
    tint = np.stack([np.ones_like(scat), 1.0 - 0.05 * ch['vit'], 1.0 - 0.22 * ch['vit']], -1)
    fill = 1.0 - np.exp(-T / 380.0)
    trans = np.exp(-od)
    L_int = 0.62 * C_TISSUE * (scat * fill)[..., None] * tint * trans
    alb = C_TISSUE * (0.30 + 0.70 * np.exp(-0.55 * od)) * tint
    L_dif = 0.42 * alb * (ndl * (0.45 + 0.55 * fill) * (1.0 + 0.25 * ch['mus']))[..., None]
    L_spec = (fres * (1.3 * ndh ** 40 + 14.0 * ndh ** 380))[..., None] * np.float32(1.0)
    # bordo: sottile alone di luce diffusa al margine traslucido
    rim = (np.exp(-np.maximum(1.0 - av, 0) / 0.025) * a * 0.10)[..., None] * C_TISSUE
    out = L_int + L_dif + L_spec + rim
    # spine del tegumento: faccette inclinate, poche alla volta riflettono la luce
    if glint > 0:
        out += glint * _glints(xr, yr, u, nx, ny, nz, hv, th, st, a, s)[..., None] * np.float32(1.0)
    out *= np.float32(cam.exposure)
    rgb[sl] = out * a[..., None]
    info = dict(sl=sl, u=u, v=v, alpha=a)
    return rgb, alpha, info


_UCACHE = {}


def st_u(N):
    if N not in _UCACHE:
        _UCACHE[N] = np.linspace(0, 1, N)
    return _UCACHE[N]


def _glints(xr, yr, u, nx, ny, nz, hv, th, st, a, s):
    gs = 85.0
    i = np.floor(xr / gs).astype(np.int64)
    odd = (i & 1).astype(np.float32)
    j = np.floor((yr + 0.5 * gs * odd) / gs).astype(np.int64)
    h1, h2, h3, h4 = _hash(i, j, 1), _hash(i, j, 2), _hash(i, j, 3), _hash(i, j, 4)
    cx = (i + 0.5 + 0.35 * (h1 - 0.5)) * gs
    cy = (j + 0.5 + 0.35 * (h2 - 0.5)) * gs - 0.5 * gs * odd
    r = 26.0 * (1.0 - 0.55 * u)
    dd = np.hypot(xr - cx, yr - cy)
    m = np.clip((r - dd) * s + 0.5, 0, 1) * np.clip(r * s * 1.2, 0, 1)
    # faccetta: inclinata verso la parte anteriore del corpo, con dispersione
    tilt = 0.25 + 0.45 * h3
    az = math.pi + (h4 - 0.5) * 2 * math.pi * 0.85
    ang = np.interp(u, st_u(len(st['th'])), st['th']).astype(np.float32)
    ca, sa = np.cos(ang), np.sin(ang)
    lx = np.cos(az) * tilt
    ly = np.sin(az) * tilt
    fx = nx + lx * ca - ly * sa
    fy = ny + lx * sa + ly * ca
    fz = nz
    fn = np.sqrt(fx * fx + fy * fy + fz * fz)
    d = np.clip((fx * hv[0] + fy * hv[1] + fz * hv[2]) / fn, 0, 1)
    # solo una parte delle spine 'accende' (macchie lente), più fitte in avanti
    patch = np.clip(0.5 + 0.9 * np.sin(xr / 1300.0 + 1.7 * np.sin(yr / 1700.0)) * np.sin(yr / 1100.0 + 0.6), 0, 1)
    keep = (h1 * 0.7 + h2 * 0.3) < 0.55
    return 1.6 * m * d ** 900 * a * (1.0 - 0.65 * u) * patch * keep
