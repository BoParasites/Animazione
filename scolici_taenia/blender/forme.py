"""
Forme degli scolici di Taenia solium, T. asiatica e T. saginata.

Ogni scolice è un campo di distanza con segno (negativo dentro) costruito con numpy,
estratto in mesh con marching cubes (scikit-image). Gli uncini di T. solium sono mesh
a parte. Il risultato va in mesh/<specie>.npz e lo legge scena.py (Blender).

Proporzioni prese dalle SEM di riferimento (non da un esemplare misurato):
- testa compatta, quasi quadrata vista dall'alto, con un solco mediano su ogni faccia;
- quattro ventose sugli spigoli, rivolte di lato e appena in alto: rigonfiamenti muscolari a
  cupola con l'apertura rotonda al centro, labbro arrotondato, coppa poco profonda e aperta
  (mai più larga dell'apertura), poche pieghe radiali dentro se la ventosa è contratta;
  stesso disegno nelle tre specie, cambia solo quanto è contratta ciascuna;
- T. solium: rostello a cupola larga e bassa, con solchi radiali e due corone di uncini
  sul margine (13 grandi e 13 piccoli alternati);
- T. asiatica: rostello piccolo e rilevato, senza uncini;
- T. saginata: niente rostello, apice piatto con una piccola fossetta;
- collo più stretto della testa, un po' appiattito, con pieghe trasversali irregolari.

Unità: la testa è larga circa 1.
"""
import sys, os, json, time
import numpy as np
from skimage.measure import marching_cubes

OUT = os.environ.get('SCOLICI_MESH') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mesh')
# per le prove: griglia più rada e solo la testa (SCOLICI_H=0.010 SCOLICI_YMIN=-1.0)
H_PROVA = float(os.environ.get('SCOLICI_H', 0) or 0)
YMIN_PROVA = float(os.environ.get('SCOLICI_YMIN', 0) or 0)

# ----------------------------------------------------------------------------- utilità
def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)

def smax(a, b, k):
    return -smin(-a, -b, k)

def sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)

def sd_cilindro(rad, a, R, L, r):
    """Cilindro centrato in a=0, asse lungo a, raggio R, semialtezza L, spigoli arrotondati di raggio r."""
    dx = rad - (R - r); dy = np.abs(a) - (L - r)
    return np.minimum(np.maximum(dx, dy), 0) + np.sqrt(np.maximum(dx, 0) ** 2 + np.maximum(dy, 0) ** 2) - r

def sd_ellipsoid(x, y, z, rx, ry, rz):
    k0 = np.sqrt((x / rx) ** 2 + (y / ry) ** 2 + (z / rz) ** 2)
    k1 = np.sqrt((x / rx ** 2) ** 2 + (y / ry ** 2) ** 2 + (z / rz ** 2) ** 2)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


class Rumore:
    """Rumore a valori su reticolo 3D, vettoriale, con fbm a dominio ruotato."""
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.perm = np.concatenate([rng.permutation(256)] * 2).astype(np.int32)
        self.val = rng.random(256).astype(np.float32)
        a, b = 0.61, 0.79
        self.rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ \
                   np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])

    def vn(self, x, y, z):
        xi, yi, zi = np.floor(x), np.floor(y), np.floor(z)
        fx, fy, fz = x - xi, y - yi, z - zi
        xi = xi.astype(np.int32) & 255; yi = yi.astype(np.int32) & 255; zi = zi.astype(np.int32) & 255
        u = fx * fx * (3 - 2 * fx); v = fy * fy * (3 - 2 * fy); w = fz * fz * (3 - 2 * fz)
        P, V = self.perm, self.val
        def h(i, j, k):
            return V[P[P[P[i] + j] + k]]
        x1, y1, z1 = (xi + 1) & 255, (yi + 1) & 255, (zi + 1) & 255
        c000, c100 = h(xi, yi, zi), h(x1, yi, zi)
        c010, c110 = h(xi, y1, zi), h(x1, y1, zi)
        c001, c101 = h(xi, yi, z1), h(x1, yi, z1)
        c011, c111 = h(xi, y1, z1), h(x1, y1, z1)
        a = c000 + (c100 - c000) * u; b = c010 + (c110 - c010) * u
        c = c001 + (c101 - c001) * u; d = c011 + (c111 - c011) * u
        e = a + (b - a) * v; f = c + (d - c) * v
        return e + (f - e) * w

    def fbm(self, x, y, z, octaves=4):
        s, amp, norm = 0.0, 0.5, 0.0
        R = self.rot
        for o in range(octaves):
            s = s + amp * self.vn(x + 17.1 * o, y + 3.7 * o, z + 9.3 * o)
            norm += amp
            x, y, z = (R[0, 0] * x + R[0, 1] * y + R[0, 2] * z) * 2.03, \
                      (R[1, 0] * x + R[1, 1] * y + R[1, 2] * z) * 2.03, \
                      (R[2, 0] * x + R[2, 1] * y + R[2, 2] * z) * 2.03
            amp *= 0.5
        return s / norm


# ----------------------------------------------------------------------------- specie
SPECIE = {
    # ventose: stesso disegno per le tre specie (non è un carattere che le distingue); cambia solo
    # quanto è contratta ciascuna. apert: 0 = contratta, 1 = spalancata; ecc: quanto l'apertura è ovale;
    # sporg: quanto il corpo della ventosa sporge dalla testa, in frazioni del suo raggio;
    # tilt: di quanto l'asse della ventosa è alzato verso l'apice (radianti)
    'solium': dict(seed=11, apice='armato', sq=3.2, testa=(0.46, 0.44, 0.46), Rs=0.255, sporg=0.38,
                   apert=[0.55, 0.30, 0.70, 0.45], ecc=[0.08, 0.12, 0.04, 0.10], ys=0.05, tilt=0.30,
                   collo=(0.37, 0.26), piega=(0.15, -0.09, 0.07), torsione=0.35, ruga=0.016),
    'asiatica': dict(seed=23, apice='inerme', sq=3.0, testa=(0.46, 0.45, 0.46), Rs=0.255, sporg=0.38,
                     apert=[0.40, 0.65, 0.50, 0.35], ecc=[0.06, 0.04, 0.10, 0.08], ys=0.06, tilt=0.30,
                     collo=(0.34, 0.24), piega=(-0.08, 0.06, -0.06), torsione=-0.30, ruga=0.016),
    'saginata': dict(seed=37, apice='piatto', sq=3.4, testa=(0.47, 0.46, 0.47), Rs=0.255, sporg=0.38,
                     apert=[0.60, 0.45, 0.70, 0.35], ecc=[0.05, 0.10, 0.03, 0.12], ys=0.07, tilt=0.30,
                     collo=(0.32, 0.23), piega=(0.06, 0.08, 0.06), torsione=0.25, ruga=0.017),
}

Y_COLLO_FINE = -2.6      # il collo continua fuori quadro


def costruisci(nome):
    c = SPECIE[nome]
    nz = Rumore(c['seed'])
    rng = np.random.default_rng(c['seed'] + 1)
    ax, ay, az = c['testa']

    # ventose sugli spigoli (diagonali), rivolte di lato e appena in alto, con piccole differenze
    vent = []
    for k in range(4):
        phi = np.pi / 4 + k * np.pi / 2 + rng.uniform(-0.08, 0.08)
        tilt = c['tilt'] + rng.uniform(-0.08, 0.08)
        A = np.array([np.cos(tilt) * np.cos(phi), np.sin(tilt), np.cos(tilt) * np.sin(phi)])
        # base ortonormale sul disco; l'asse lungo dell'apertura ruota a caso
        U = np.array([-A[0] * A[1], 1 - A[1] ** 2, -A[2] * A[1]]); U /= np.linalg.norm(U)
        W = np.cross(A, U)
        g = rng.uniform(-1.2, 1.2)
        U, W = U * np.cos(g) + W * np.sin(g), -U * np.sin(g) + W * np.cos(g)
        R = c['Rs'] * (1 + rng.uniform(-0.05, 0.05))
        # punto della superficie della testa sulla diagonale, all'altezza della ventosa
        rr = ax * 2 ** (-1 / c['sq']) * np.sqrt(2) * 0.97
        ys = c['ys'] + rng.uniform(-0.03, 0.03)
        P = np.array([rr * np.cos(phi), ys, rr * np.sin(phi)])
        # corpo: coppa corta (cilindro dagli spigoli molto arrotondati) che parte da dentro la testa
        # e ne esce di sporg*R; la faccia anteriore porta l'apertura al centro
        top = c['sporg'] * R; bot = -0.90 * R
        ac = 0.5 * (top + bot); L = 0.5 * (top - bot); rr = 0.60 * R   # spigolo molto tondo: quasi una cupola
        ap = c['apert'][k]
        ro = R * (0.40 + 0.18 * ap)
        # quota della superficie del corpo al raggio dell'apertura (sulla faccia o sullo spigolo tondo)
        dx = ro - (R - rr)
        a_top = top if dx <= 0 else top - rr + np.sqrt(max(0.0, rr * rr - dx * dx))
        vent.append(dict(A=A, U=U, W=W, R=R, P=P, ac=ac, L=L, rr=rr, a_top=a_top, ap=ap, ecc=c['ecc'][k],
                         ro=ro, nf=int(rng.integers(10, 15)), ph=rng.uniform(0, 6.28)))

    def sdf(X, Y, Z):
        # --- testa: blocco a pianta quasi quadrata (superellisse, spigoli sulle diagonali)
        n = c['sq']
        rp = (np.abs(X) ** n + np.abs(Z) ** n) ** (1.0 / n)
        yc = 0.0
        # profilo verticale: più piatto in alto (sotto il rostello), arrotondato in basso
        top = Y > yc
        by = np.where(top, ay, ay * 1.05)
        f = ((rp / ax) ** 2.6 + (np.abs(Y - yc) / by) ** 2.6) ** (1 / 2.6)
        d = (f - 1.0) * 0.45

        # --- ventose: coppe muscolari corte e rotonde sugli spigoli della testa
        for v in vent:
            px, py, pz = X - v['P'][0], Y - v['P'][1], Z - v['P'][2]
            a_ = px * v['A'][0] + py * v['A'][1] + pz * v['A'][2]
            u_ = px * v['U'][0] + py * v['U'][1] + pz * v['U'][2]
            w_ = px * v['W'][0] + py * v['W'][1] + pz * v['W'][2]
            R = v['R']
            corpo = sd_cilindro(np.sqrt(u_ * u_ + w_ * w_), a_ - v['ac'], R, v['L'], v['rr'])
            d = smin(d, corpo, 0.035)
            v['_a'], v['_u'], v['_w'] = a_, u_, w_

        # --- apice
        rho = np.sqrt(X * X + Z * Z)
        phi = np.arctan2(Z, X)
        if c['apice'] == 'armato':
            # cupola larga e bassa, margine netto, solchi radiali
            dome = sd_ellipsoid(X, Y - (ay - 0.02), Z, 0.36, 0.15, 0.36)
            d = smin(d, dome, 0.035)
            d = d + 0.018 * np.exp(-((rho - 0.36) / 0.035) ** 2) * sstep(ay - 0.12, ay - 0.02, Y)   # solco alla base
            rad = np.cos(21 * phi + 3.5 * nz.fbm(X * 5, Y * 3, Z * 5, 2)) ** 2
            d = d + 0.011 * (0.3 + 0.7 * nz.fbm(X * 9, Y * 9, Z * 9, 2)) * rad ** 4 * sstep(0.05, 0.14, rho) * (1 - sstep(0.30, 0.35, rho)) * sstep(ay + 0.02, ay + 0.10, Y)
            d = smax(d, -sd_ellipsoid(X, Y - (ay + 0.13), Z, 0.025, 0.012, 0.025), 0.02)   # piccolo ombelico
        elif c['apice'] == 'inerme':
            dome = sd_ellipsoid(X, Y - (ay - 0.01), Z, 0.20, 0.10, 0.20)
            d = smin(d, dome, 0.06)
            d = d + 0.008 * np.exp(-((rho - 0.215) / 0.03) ** 2) * sstep(ay - 0.08, ay, Y)
        else:
            # apice piatto, fossetta apicale, qualche piega che vi converge
            d = smax(d, -sd_ellipsoid(X, Y - (ay + 0.005), Z, 0.07, 0.035, 0.07), 0.03)
            cr = np.maximum(np.cos(4 * phi + 0.5 + 0.8 * nz.fbm(X * 4, 1.0, Z * 4, 2)), 0) ** 8
            d = d + 0.007 * cr * sstep(0.05, 0.10, rho) * (1 - sstep(0.18, 0.28, rho)) * sstep(ay - 0.08, ay, Y)

        # --- solchi mediani sulle facce (tra le ventose)
        for g in range(4):
            dp = np.angle(np.exp(1j * (phi - g * np.pi / 2 - 0.08 * (nz.vn(g * 5.0, Y * 5, 1.3) - 0.5))))
            env = sstep(-ay, -0.6 * ay, Y) * (1 - sstep(0.5 * ay, 0.85 * ay, Y))
            d = d + 0.040 * env * (0.7 + 0.6 * nz.vn(g * 3.0, Y * 7, 2.0)) * np.exp(-((rho * dp) / 0.042) ** 2)

        # --- collo: nastro un po' appiattito, leggermente piegato, che si fonde con la testa
        wn, tn = c['collo']
        t = np.maximum(0.0, -0.35 - Y)
        pb = c['piega']
        cx = pb[0] * t * t + pb[2] * np.sin(1.7 * t) * t
        cz = pb[1] * t * t
        tw = c['torsione'] * t
        qx = (X - cx) * np.cos(tw) + (Z - cz) * np.sin(tw)
        qz = -(X - cx) * np.sin(tw) + (Z - cz) * np.cos(tw)
        allarga = 1 + 0.10 * sstep(0.0, 2.0, t)
        a_n = wn * allarga * (1 + 0.04 * (nz.fbm(1.0, Y * 2.0, 2.0, 2) - 0.5))
        b_n = tn * allarga
        kk = np.sqrt((qx / a_n) ** 2 + (qz / b_n) ** 2)
        collo = (kk - 1) * np.minimum(a_n, b_n)
        collo = np.maximum(collo, Y + 0.10)
        d = smin(d, collo, 0.18)

        # pieghe trasversali irregolari sul collo
        nm = sstep(-0.36, -0.52, Y)
        vic = 0.06 + 0.94 * np.exp(-t / 0.35)     # pieghe trasversali soprattutto sotto la testa
        uu = (-0.40 - Y) / 0.075 + 3.0 * nz.fbm(X * 1.7 + 3, Y * 0.8, Z * 1.7, 3) + 1.6 * nz.fbm(X * 4.5, Y * 1.2 + 5, Z * 4.5, 3)
        sn = np.sin(np.pi * uu)
        patch = sstep(0.36, 0.66, nz.fbm(X * 4.0 + 7, Y * 2.6, Z * 4.0, 3))
        d = d + nm * 0.026 * (0.4 + 0.8 * nz.vn(X * 3, Y * 5, Z * 3)) * np.exp(-(sn * sn) / (0.08 + 0.14 * nz.vn(X * 6, Y * 4, Z * 6))) * (0.15 + 0.85 * patch) * vic
        # più in basso: tegumento increspato in modo irregolare (creste di rumore), niente reticolo
        cr = 1 - np.abs(2 * nz.fbm(X * 4.5 + 2, Y * 2.2, Z * 4.5, 3) - 1)
        d = d - nm * 0.018 * cr ** 4 * (1.1 - vic)
        d = d + nm * 0.014 * (nz.fbm(X * 8, Y * 5, Z * 8, 2) - 0.5) * (1.1 - vic)

        # --- cavità delle ventose: coppa aperta al centro del rigonfiamento. È una mezza ellissoide
        #     con il centro sul piano dell'orlo: le pareti scendono dritte dall'orlo e non rientrano
        #     mai sotto il labbro (con il centro più in basso la coppa diventava una tasca).
        #     Labbro arrotondato; pieghe radiali sul labbro, più marcate se la ventosa è contratta.
        for v in vent:
            a_, u_, w_ = v['_a'], v['_u'], v['_w']
            R = v['R']
            th = np.arctan2(w_, u_)
            # apertura quasi circolare, appena irregolare
            irr = 1 + 0.06 * (nz.vn(np.cos(th) * 1.6 + v['ph'], np.sin(th) * 1.6, 3.3) - 0.5) * 2
            ro = v['ro']; rw = ro * (1 - v['ecc'])
            uu_, ww_ = u_ / irr, w_ / irr * (ro / rw)
            rq = np.sqrt(uu_ ** 2 + ww_ ** 2)                       # raggio "normalizzato" sull'apertura
            a_top = v['a_top']                                      # quota del corpo sull'orlo
            dep = R * (0.35 + 0.15 * v['ap'])                       # profondità della coppa
            cav = sd_ellipsoid(uu_, a_ - a_top, ww_, ro, dep, ro)
            d = smax(d, -cav, 0.060)                               # labbro arrotondato
            # poche pieghe radiali sul bordo interno, irregolari e appena accennate, solo dove la
            # ventosa è contratta (sul labbro facevano un orlo seghettato, da tappo a corona)
            fr = 0.5 + 0.5 * np.cos(v['nf'] * th + v['ph'] + 2.5 * nz.vn(u_ * 7 + 3, w_ * 7, a_ * 7))
            fr = fr ** 2 * nz.vn(np.cos(th) * 2.2 + 5, np.sin(th) * 2.2, v['ph'])
            m = np.exp(-((rq - 0.92 * ro) / (0.15 * R)) ** 2) * sstep(-0.40 * R, -0.12 * R, a_ - a_top)
            d = d + 0.008 * max(0.0, 0.6 - v['ap']) * m * fr

        # --- tegumento: irregolarità ampie e rugosità media (la grana fine la fa lo shader)
        mask_ap = 1 - 0.7 * sstep(ay - 0.06, ay + 0.02, Y) * (rho < 0.30)
        d = d + c['ruga'] * (nz.fbm(X * 4.5 + 1, Y * 4.5, Z * 4.5, 3) - 0.5) * mask_ap
        d = d + 0.004 * (nz.fbm(X * 14, Y * 14, Z * 14, 2) - 0.5) * mask_ap
        return d

    return sdf, vent


def maschera_ventose(nome, v):
    """Per ogni vertice (coordinate di forme.py, y in su) quanto sta su una ventosa: 1 nella coppa
    e sul labbro, 0 sulla testa. Serve allo shader della resa fotografica."""
    _, vent = costruisci(nome)
    m = np.zeros(len(v), dtype=np.float32)
    for q in vent:
        p = v - q['P']
        a_ = p @ q['A']
        rad = np.sqrt(np.maximum(0.0, np.sum(p * p, axis=1) - a_ * a_))
        R = q['R']
        dentro = 1 - sstep(0.30 * R, 0.60 * R, rad)                 # coppa e labbro
        cupola = 1 - sstep(0.70 * R, 1.00 * R, rad)                 # resto della ventosa, più tenue
        m = np.maximum(m, (0.45 * cupola + 0.55 * dentro) * sstep(-0.30 * R, 0.05 * R, a_))
    return m


def estrai(nome, H=0.0065):
    t0 = time.time()
    H = H_PROVA or H
    sdf, vent = costruisci(nome)
    x = np.arange(-1.05, 1.05 + H, H, dtype=np.float32)
    y = np.arange(YMIN_PROVA or Y_COLLO_FINE, 0.80 + H, H, dtype=np.float32)
    z = np.arange(-1.05, 1.05 + H, H, dtype=np.float32)
    G = np.empty((len(x), len(y), len(z)), dtype=np.float32)
    Xs, Zs = np.meshgrid(x, z, indexing='ij')
    step = 24
    for j0 in range(0, len(y), step):
        ys = y[j0:j0 + step]
        X = np.repeat(Xs[:, None, :], len(ys), axis=1)
        Z = np.repeat(Zs[:, None, :], len(ys), axis=1)
        Y = np.broadcast_to(ys[None, :, None], X.shape)
        G[:, j0:j0 + step, :] = sdf(X, Y, Z)
    G[:, 0, :] = 1.0   # chiudo il fondo del collo (sarà fuori quadro)
    verts, faces, normals, _ = marching_cubes(G, 0.0, spacing=(H, H, H), gradient_direction='ascent')
    verts += np.array([x[0], y[0], z[0]], dtype=np.float32)
    # apice: quota della superficie sull'asse
    col = G[np.argmin(np.abs(x)), :, np.argmin(np.abs(z))]
    jtop = np.where(col < 0)[0].max()
    y_apice = float(y[jtop] + H * col[jtop] / (col[jtop] - col[jtop + 1]))
    print(f'{nome}: griglia {G.shape} {len(verts)} vertici {len(faces)} triangoli, {time.time() - t0:.1f} s, apice {y_apice:.3f}')
    return verts.astype(np.float32), faces.astype(np.int32), sdf, y_apice


# ----------------------------------------------------------------------------- uncini
def uncini(sdf, y_superficie):
    """13 grandi e 13 piccoli alternati sul margine del rostello. Lama ricurva,
    compressa lateralmente, che esce dal tegumento e piega verso l'esterno e in basso."""
    rng = np.random.default_rng(5)
    V, F = [], []
    punte = {'grandi': [], 'piccoli': []}
    NH, M, N = 13, 12, 40

    def un(alpha, rho0, L, r0, a0, giro):
        ca, sa = np.cos(alpha), np.sin(alpha)
        y0 = y_superficie(rho0 * ca, rho0 * sa) - 0.02
        pts = []
        rr, yy = rho0, y0
        ds = L / N
        for k in range(N + 1):
            f = k / N
            r = r0 * (1 - f) ** 0.75 * (1 + 0.25 * np.exp(-((f - 0.18) / 0.10) ** 2)) + 0.0006
            px, pz = rr * ca, rr * sa
            if f > 0.25:
                for _ in range(40):
                    if sdf(np.array([px]), np.array([yy]), np.array([pz]))[0] > r * 1.1:
                        break
                    yy += 0.0015
            pts.append((px, yy, pz, r))
            a = a0 - giro * f ** 1.3
            rr += ds * np.cos(a); yy += ds * np.sin(a)
        pts = np.array(pts)
        B = np.array([-sa, 0.0, ca])
        base = sum(len(v) for v in V)
        ring = []
        for k in range(len(pts)):
            p = pts[k, :3]
            T = pts[min(k + 1, len(pts) - 1), :3] - pts[max(k - 1, 0), :3]
            T /= np.linalg.norm(T)
            Nn = np.cross(B, T); Nn /= np.linalg.norm(Nn)
            for m in range(M):
                th = 2 * np.pi * m / M
                ring.append(p + (Nn * np.cos(th) + B * np.sin(th) * 0.55) * pts[k, 3])
        V.append(np.array(ring))
        for k in range(len(pts) - 1):
            for m in range(M):
                a = base + k * M + m; b = base + k * M + (m + 1) % M
                F.append((a, b, a + M)); F.append((b, b + M, a + M))
        tip = base + (len(pts) - 1) * M
        return pts[int(len(pts) * 0.8), :3].tolist()

    for k in range(NH):
        aL = 2 * np.pi * k / NH + rng.uniform(-0.03, 0.03)
        aS = aL + np.pi / NH + rng.uniform(-0.03, 0.03)
        punte['grandi'].append(un(aL, 0.295 + rng.uniform(-0.005, 0.005), 0.17 * (1 + rng.uniform(-0.05, 0.05)),
                                  0.020, 0.75 + rng.uniform(-0.1, 0.1), 1.55 + rng.uniform(-0.15, 0.15)))
        punte['piccoli'].append(un(aS, 0.322 + rng.uniform(-0.005, 0.005), 0.115 * (1 + rng.uniform(-0.06, 0.06)),
                                   0.016, 0.55 + rng.uniform(-0.1, 0.1), 1.45 + rng.uniform(-0.15, 0.15)))
    return np.concatenate(V).astype(np.float32), np.array(F, dtype=np.int32), punte


def main(nomi):
    os.makedirs(OUT, exist_ok=True)
    for nome in nomi:
        v, f, sdf, y_ap = estrai(nome)
        dati = dict(v=v, f=f)
        meta = dict(y_apice=y_ap)
        if SPECIE[nome]['apice'] == 'armato':
            def y_sup(x, z, lo=0.0, hi=0.8):
                for _ in range(40):
                    m = 0.5 * (lo + hi)
                    if sdf(np.array([x]), np.array([m]), np.array([z]))[0] < 0: lo = m
                    else: hi = m
                return 0.5 * (lo + hi)
            hv, hf, punte = uncini(sdf, y_sup)
            dati.update(hv=hv, hf=hf)
            meta['punte'] = punte
        np.savez_compressed(os.path.join(OUT, f'{nome}.npz'), **dati)
        json.dump(meta, open(os.path.join(OUT, f'{nome}.json'), 'w'))


if __name__ == '__main__':
    main(sys.argv[1:] or list(SPECIE))
