#!/usr/bin/env python3
"""
Compone la copertina YouTube dai due G-buffer di scolice.c, su fondo nero.
Meta' sinistra Taenia solium, meta' destra Taenia saginata. Due rese:

  confocale (default) - come le ricostruzioni 3D al microscopio confocale:
    tessuto grigio-violaceo in rilievo, la faccia delle ventose e gli uncini
    che emettono luce propria (giallo-arancio, lame rosso-arancio), con un
    alone che si spande nel tessuto; tutto a fuoco.

  foto - foto allo stereomicroscopio:
    * tessuto traslucido: la luce diffusa viene sparsa sotto la superficie
      (sfocatura in spazio schermo che rispetta la profondita', piu' larga nel
      rosso) e passa attraverso le parti sottili in base allo spessore;
    * riflessi da tessuto bagnato (GGX) e uncini lucidi e ambrati;
    * i manici degli uncini si intravedono attraverso il rostello;
    * profondita' di campo, alone delle luci, grana del sensore.

Uso:
  python3 componi.py solium.bin saginata.bin --out copertina.png [--stile foto]
"""
import argparse

import cv2
import numpy as np


def load(path):
    with open(path, "rb") as f:
        W, H, C = np.frombuffer(f.read(12), dtype=np.int32)
        meta = np.frombuffer(f.read(48), dtype=np.float32).copy()
        G = np.fromfile(f, dtype=np.float32).reshape(H, W, C)
    return G, meta


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# luci: due a collo di cigno (sinistra, destra) e un riempimento frontale debole
LIGHT_COL = np.array([[1.00, 0.96, 0.90], [1.00, 0.96, 0.90], [0.95, 0.97, 1.00]], np.float32)
LIGHT_INT = np.array([1.35, 1.35, 0.60], np.float32)
AMB = np.array([0.034, 0.026, 0.020], np.float32)

ALB_BODY = np.array([0.88, 0.81, 0.69], np.float32)   # bianco latte, appena crema
ALB_CAV = np.array([0.86, 0.70, 0.60], np.float32)    # fondo delle ventose
ALB_HOOK = np.array([0.46, 0.25, 0.08], np.float32)   # uncini: ambra-bruno, rifrangenti
SIG_TISSUE = np.array([5.0, 7.5, 12.0], np.float32)   # estinzione nel tessuto (per unita')
SIG_HOOK = np.array([6.0, 12.0, 26.0], np.float32)


def ggx(nh, nl, nv, vh, rough, f0):
    a2 = (rough * rough) ** 2
    d = nh * nh * (a2 - 1) + 1
    D = a2 / (np.pi * d * d)
    k = (rough + 1) ** 2 / 8
    G = (nl / (nl * (1 - k) + k)) * (nv / (nv * (1 - k) + k))
    F = f0 + (1 - f0) * (1 - vh) ** 5
    return np.where(nl > 0, D * G * F / (4 * nv), 0.0)


def terms(G, meta, stile="foto"):
    """Termini di shading alla risoluzione di render."""
    if stile == "confocale":
        return terms_confocale(G, meta)
    L = meta[:9].reshape(3, 3)
    elev = float(meta[9])
    V = unit([0.0, np.sin(elev), np.cos(elev)])  # teleobiettivo: vista ~costante
    cov = G[..., 0]
    n = G[..., 1:4]
    ao = G[..., 4]
    sh = G[..., 5:8]
    hook = G[..., 8:9]
    cav = G[..., 9:10]
    dep = G[..., 11:12]
    var = G[..., 12:13]
    ch = G[..., 14:16]
    emb = G[..., 16]
    scale = G.shape[1] / 1280

    nl = n @ L.T                      # (H, W, 3)
    nv = np.clip(n @ V, 0.04, 1.0)

    # albedo
    body = ALB_BODY * (1 + (var - 0.5) * np.array([0.08, -0.02, -0.16], np.float32))
    emb = cv2.GaussianBlur(emb, (0, 0), 1.2 * scale)[..., None]
    body = body * (1 - 0.85 * emb * np.array([0.40, 0.62, 1.0], np.float32))
    A = body * (1 - cav) + ALB_CAV * cav
    A = A * (1 - 0.55 * dep)
    A = A * (1 - hook) + ALB_HOOK * hook

    # irradianza diffusa diretta + ambiente
    E = np.zeros(n.shape, np.float32)
    for i in range(3):
        # ombre un po' riempite: le luci sono grandi e il tessuto e' chiaro
        E += (LIGHT_COL[i] * LIGHT_INT[i]) * (np.clip(nl[..., i:i + 1], 0, 1) * (0.2 + 0.8 * sh[..., i:i + 1]))
    E += AMB * (ao * (0.55 + 0.45 * n[..., 1]))[..., None]

    # luce trasmessa attraverso il tessuto sottile (dalle due key, da dietro)
    sig = SIG_TISSUE * (1 - hook) + SIG_HOOK * hook
    for i in range(2):
        w = sstep(0.3, -0.25, nl[..., i:i + 1])
        E += (LIGHT_COL[i] * LIGHT_INT[i]) * np.exp(-sig * ch[..., i:i + 1]) * w * (0.35 - 0.15 * hook)

    # riflessi: tessuto bagnato (base + velo d'acqua piu' liscio), uncini lucidi
    S = np.zeros(n.shape, np.float32)
    nvh = nv[..., None]
    for i in range(3):
        Li = unit(L[i])
        h = unit(Li + V)
        nh = np.clip(n @ h, 0, 1)[..., None]
        nli = np.clip(nl[..., i:i + 1], 0, 1)
        vh = float(np.clip(V @ h, 0, 1))
        base = ggx(nh, nli, nvh, vh, 0.45 * (1 - hook) + 0.16 * hook, 0.028 * (1 - hook) + 0.05 * hook)
        coat = ggx(nh, nli, nvh, vh, 0.24, 0.02) * (1 - hook) * 0.5
        S += (LIGHT_COL[i] * LIGHT_INT[i]) * (base + coat) * sh[..., i:i + 1]
    S *= (0.35 + 0.65 * ao)[..., None]
    return dict(cov=cov, E=E, A=A, S=S, Em=np.zeros_like(S), Z=G[..., 13], wy=G[..., 10])


# ------------------------------------------------------------ resa confocale
CF_BODY = np.array([0.33, 0.27, 0.33], np.float32)    # tessuto grigio-violaceo
CF_WARM = np.array([0.42, 0.24, 0.22], np.float32)    # tessuto tra ventose e rostello
CF_ROST = np.array([0.95, 0.42, 0.22], np.float32)    # cupola del rostello (emissione)


def ramp(x, xs, cols):
    """Rampa di colore lineare a tratti (x: H,W; cols: lista di RGB)."""
    cols = np.asarray(cols, np.float32)
    out = np.empty(x.shape + (3,), np.float32)
    for c in range(3):
        out[..., c] = np.interp(x, xs, cols[:, c])
    return out


def terms_confocale(G, meta):
    L = meta[:9].reshape(3, 3)
    elev = float(meta[9])
    V = unit([0.0, np.sin(elev), np.cos(elev)])
    cov = G[..., 0]
    n = G[..., 1:4]
    ao = G[..., 4]
    sh = G[..., 5:8]
    hook = G[..., 8]
    var = G[..., 12]
    emb = G[..., 16]
    rn = G[..., 17]
    hpar = G[..., 19]
    rost = G[..., 20]
    hd = G[..., 21]
    # grana fine a puntini chiari, come il rumore delle immagini confocali
    mic = (sstep(0.30, 0.80, G[..., 22]) - 0.5) * 2.0
    scale = G.shape[1] / 1280

    nl = n @ L.T
    nv = np.clip(n @ V, 0.0, 1.0)

    # convessita' in spazio schermo (divergenza della normale proiettata):
    # creste > 0, solchi < 0; mette in risalto le pieghe del tegumento
    fov, dist = float(meta[10]), float(meta[11])
    px_unit = G.shape[0] / (2 * dist * np.tan(fov / 2))
    up = np.array([0.0, np.cos(elev), -np.sin(elev)], np.float32)
    sx = cv2.GaussianBlur(n[..., 0] * cov, (0, 0), 2.2 * scale)
    sy = cv2.GaussianBlur((n @ up) * cov, (0, 0), 2.2 * scale)
    curv = (cv2.Sobel(sx, cv2.CV_32F, 1, 0, ksize=3) - cv2.Sobel(sy, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    curv = np.clip(curv * px_unit / 70.0, -1, 1)
    inside = cv2.erode((cov > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=int(2 * scale))
    curv *= inside * (1 - hook)

    # rilievo: luce morbida dall'alto a sinistra + le due key deboli, AO forte
    # (fa leggere le rughe del tegumento); come nelle ricostruzioni confocali
    # le parti viste di taglio sono piu' chiare (il raggio attraversa piu'
    # tessuto fluorescente): creste delle pieghe e contorni si illuminano
    E = np.zeros(n.shape, np.float32)
    w = [0.50, 0.30, 0.55]
    for i in range(3):
        E += w[i] * (np.clip(nl[..., i:i + 1], 0, 1) * (0.35 + 0.65 * sh[..., i:i + 1]))
    E += (0.10 + 0.55 * (1 - nv[..., None]) ** 2)
    E *= (0.30 * ao ** 2.2 * (1 + 0.45 * curv))[..., None]

    # colore del tessuto: grigio-violaceo con variazioni, piu' caldo vicino
    # alle ventose e al rostello
    warm = np.clip(sstep(1.6, 1.05, rn) * 0.35 + rost * 0.8, 0, 1)[..., None]
    A = CF_BODY * (1 + (var - 0.5)[..., None] * np.array([0.14, 0.10, 0.16], np.float32))
    A = A * (1 + 0.38 * mic)[..., None]
    A = A * (1 - warm) + CF_WARM * warm

    # emissione: faccia delle ventose (giallo al centro, arancio, rosso verso il
    # bordo), labbra dell'apertura chiarissime, fondo dell'apertura scuro
    face = sstep(1.0, 0.86, rn) * sstep(-0.012, 0.004, hd)
    # (verde basso rispetto al rosso: dopo la curva di tono resta giallo-arancio
    # saturo invece di sbiadire nel crema)
    glow = ramp(rn, [0.0, 0.30, 0.45, 0.65, 0.85, 1.0],
                [[0.72, 0.24, 0.020], [0.68, 0.17, 0.014], [0.52, 0.090, 0.010],
                 [0.32, 0.045, 0.008], [0.13, 0.020, 0.006], [0.035, 0.008, 0.005]])
    # hd: profondita' sotto la cresta del bordo; il fondo della coppa e' a
    # 0.04, sotto comincia l'apertura
    inner = sstep(0.75, 0.6, rn)
    lips = sstep(0.026, 0.037, hd) * sstep(0.056, 0.041, hd) * inner
    hole = sstep(0.042, 0.064, hd) * inner
    Em = glow * (face * (0.55 + 0.45 * nv))[..., None]
    Em += np.array([1.00, 0.40, 0.045], np.float32) * (0.45 * lips)[..., None]
    Em *= (1 - 0.95 * hole)[..., None]
    Em *= (0.75 + 0.25 * ao)[..., None] * (1 + 0.55 * mic)[..., None]

    # uncini: manici gialli, lame arancio che diventano rosse verso la punta;
    # i manici si vedono anche attraverso il rostello
    hc = ramp(hpar, [-0.6, -0.15, 0.05, 0.35, 1.0],
              [[0.90, 0.36, 0.04], [0.85, 0.20, 0.025], [0.72, 0.085, 0.018],
               [0.54, 0.040, 0.014], [0.32, 0.018, 0.010]])
    # forma: luce di riempimento + bordi delle lame piu' accesi
    hshade = 0.35 + 0.65 * np.clip(nl[..., 2], 0, 1) * (0.4 + 0.6 * sh[..., 2])
    hedge = hshade + 0.5 * (1 - nv) ** 2
    Em = Em * (1 - hook[..., None]) + hc * (hook * hedge * 0.40 * (1 + 0.3 * mic))[..., None]
    embb = cv2.GaussianBlur(emb, (0, 0), 1.2 * scale)
    Em += np.array([0.9, 0.62, 0.18], np.float32) * (0.35 * embb * (1 - hook))[..., None]
    # cupola del rostello: arancio-rosato tenue
    Em += CF_ROST * (0.10 * rost * (1 - hook) * (0.4 + 0.6 * ao))[..., None]

    # dove il tessuto emette, il colore del rilievo cede il passo
    A = A * (1 - 0.92 * np.clip(face + hook, 0, 1))[..., None]

    # riflesso morbido e lucido (superficie umida), molto contenuto
    S = np.zeros(n.shape, np.float32)
    for i in range(3):
        Li = unit(L[i])
        h = unit(Li + V)
        nh = np.clip(n @ h, 0, 1)[..., None]
        nli = np.clip(nl[..., i:i + 1], 0, 1)
        vh = float(np.clip(V @ h, 0, 1))
        S += w[i] * ggx(nh, nli, np.clip(nv, 0.04, 1)[..., None], vh, 0.35, 0.03) * sh[..., i:i + 1]
    S *= (0.3 + 0.7 * ao)[..., None] * np.array([0.45, 0.45, 0.55], np.float32)
    return dict(cov=cov, E=E, A=A, S=S, Em=Em, Z=G[..., 13], wy=G[..., 10])


def downsample(T, size):
    """Riduce i termini (premoltiplicati per la copertura) alla risoluzione di lavoro."""
    w, h = size
    cov = T["cov"]
    out = {"cov": cv2.resize(cov, (w, h), interpolation=cv2.INTER_AREA)}
    c = np.maximum(out["cov"], 1e-6)
    for k in ("E", "A", "S", "Em"):
        out[k] = cv2.resize(T[k] * cov[..., None], (w, h), interpolation=cv2.INTER_AREA) / c[..., None]
    for k in ("Z", "wy"):
        out[k] = cv2.resize(T[k] * cov, (w, h), interpolation=cv2.INTER_AREA) / c
    return out


def sss_blur(E, Z, M, sig_px, zsig):
    """Diffusione sottocutanea: sfocatura separabile, piu' larga nel rosso,
    che non attraversa salti di profondita' ne' lo sfondo."""
    smax = max(sig_px)
    step = max(1, int(round(smax / 5)))
    offs = range(-int(3 * smax), int(3 * smax) + 1, step)
    X = E
    for axis in (1, 0):
        acc = np.zeros_like(X)
        ws = np.zeros_like(X)
        for o in offs:
            Zs = np.roll(Z, o, axis)
            Ms = np.roll(M, o, axis)
            wz = Ms * np.exp(-((Zs - Z) / zsig) ** 2)
            Xs = np.roll(X, o, axis)
            for c in range(3):
                g = np.exp(-0.5 * (o / sig_px[c]) ** 2)
                if g < 1e-3:
                    continue
                acc[..., c] += g * wz * Xs[..., c]
                ws[..., c] += g * wz
        X = acc / np.maximum(ws, 1e-6)
    return X


def disk(r):
    R = int(np.ceil(r))
    y, x = np.mgrid[-R:R + 1, -R:R + 1]
    k = np.clip(r + 0.5 - np.sqrt(x * x + y * y), 0, 1).astype(np.float32)
    return k / k.sum()


def depth_of_field(P, cov, Z, focus, k, rmax):
    """Profondita' di campo senza cuciture: l'immagine (premoltiplicata) viene
    sfocata a raggi crescenti e ogni pixel interpola tra i due livelli vicini
    al proprio cerchio di confusione. Fuori dall'oggetto il cerchio di
    confusione si estende dai bordi, cosi' anche le sagome sfocate si allargano."""
    coc = np.clip(k * np.abs(Z - focus), 0, rmax) * cov
    sig = max(2.0, rmax)
    cb = cv2.GaussianBlur(cov, (0, 0), sig)
    cocx = cv2.GaussianBlur(coc, (0, 0), sig) / np.maximum(cb, 1e-4)
    coc = np.where(cov > 0.5, coc / np.maximum(cov, 1e-6), cocx)
    levels = [0.0] + [r for r in (0.75, 1.5, 2.5, 3.5, 5.0, 6.5, 8.0, 10.0) if r <= rmax + 1e-6]
    if levels[-1] < rmax:
        levels.append(rmax)
    stack = []
    X = np.concatenate([P, cov[..., None]], axis=2)
    for r in levels:
        stack.append(X if r == 0 else cv2.filter2D(X, -1, disk(r), borderType=cv2.BORDER_CONSTANT))
    f = np.interp(coc, levels, np.arange(len(levels), dtype=np.float32))
    i0 = np.clip(np.floor(f).astype(np.int32), 0, len(levels) - 2)
    t = (f - i0)[..., None]
    out = np.zeros_like(X)
    for i in range(len(levels) - 1):
        m = (i0 == i)[..., None]
        out += np.where(m, stack[i] * (1 - t) + stack[i + 1] * t, 0)
    return out[..., :3], out[..., 3]


def aces(x):
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


def render_half(path, work, args):
    G, meta = load(path)
    T = terms(G, meta, args.stile)
    del G
    T = downsample(T, work)
    W = work[0]
    s = W / 1280                                  # pixel di lavoro per pixel finale
    fov, dist = float(meta[10]), float(meta[11])
    unit_px = work[1] / (2 * dist * np.tan(fov / 2))   # pixel per unita' sul piano a fuoco
    if args.stile == "confocale":
        return render_confocale(T, s, unit_px, args)
    # raggi di diffusione: ~0.012 / 0.008 / 0.006 unita' (R, G, B)
    sig = [0.012 * unit_px * args.sss, 0.008 * unit_px * args.sss, 0.006 * unit_px * args.sss]
    Es = sss_blur(T["E"], T["Z"], T["cov"], sig, zsig=0.02)
    E = 0.4 * T["E"] + 0.6 * Es
    col = T["A"] * E + T["S"]
    # le luci sono puntate sulla testa: il collo si spegne verso il basso
    col *= (sstep(-0.98, -0.38, T["wy"]) ** 1.3)[..., None]
    P = col * T["cov"][..., None]
    # messa a fuoco sul davanti (bordi delle ventose e corona)
    m = T["cov"] > 0.5
    focus = float(np.percentile(T["Z"][m], 12))
    P, a = depth_of_field(P, T["cov"], T["Z"], focus, k=args.dof * s, rmax=8 * s)
    return P, a


def render_confocale(T, s, unit_px, args):
    M = T["cov"]
    # il rilievo resta nitido; un po' di diffusione solo per ammorbidire
    Es = sss_blur(T["E"], T["Z"], M, [0.004 * unit_px] * 3, zsig=0.02)
    col = T["A"] * (0.6 * T["E"] + 0.4 * Es) + T["S"]
    # l'emissione si spande nel tessuto: nucleo nitido + alone stretto e largo
    Em = T["Em"]
    g1 = sss_blur(Em, T["Z"], M, [0.010 * unit_px, 0.008 * unit_px, 0.006 * unit_px], zsig=0.03)
    g2 = sss_blur(Em, T["Z"], M, [0.030 * unit_px, 0.022 * unit_px, 0.016 * unit_px], zsig=0.06)
    col = col + 0.55 * Em + 0.45 * g1 + 0.35 * g2
    # il collo si spegne verso il basso
    col *= (sstep(-1.05, -0.40, T["wy"]) ** 1.3)[..., None]
    P = col * M[..., None]
    return P, M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solium")
    ap.add_argument("saginata")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--work", type=float, default=2.0, help="risoluzione di lavoro rispetto all'uscita")
    ap.add_argument("--gap", type=float, default=0.0035, help="larghezza del taglio (frazione della larghezza)")
    ap.add_argument("--stile", choices=("confocale", "foto"), default="confocale")
    ap.add_argument("--exposure", type=float, default=None, help="default: 0.45 foto, 1.0 confocale")
    ap.add_argument("--sss", type=float, default=1.0, help="raggio della diffusione sottocutanea (x)")
    ap.add_argument("--dof", type=float, default=7.0, help="sfocatura (pixel finali per unita' di distanza)")
    ap.add_argument("--grain", type=float, default=0.012)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    if a.exposure is None:
        a.exposure = 1.0 if a.stile == "confocale" else 0.45
    ow, oh = (int(x) for x in a.size.split("x"))
    work = (int(round(ow * a.work)), int(round(oh * a.work)))
    Pa, _ = render_half(a.solium, work, a)
    Pb, _ = render_half(a.saginata, work, a)
    Wk = work[0]
    img = Pb
    img[:, : Wk // 2] = Pa[:, : Wk // 2]

    # alone: piccolo (ottica) e largo (velo), solo sulle luci alte
    hi = np.clip(img - 0.75, 0, None)
    img = img + 0.10 * cv2.GaussianBlur(hi, (0, 0), Wk / 300) + 0.025 * cv2.GaussianBlur(hi, (0, 0), Wk / 70)

    g = max(1, int(round(a.gap * Wk / 2)))
    img[:, Wk // 2 - g: Wk // 2 + g] = 0

    img = aces(img * a.exposure) ** (1 / 2.2)
    out = cv2.resize(img.astype(np.float32), (ow, oh), interpolation=cv2.INTER_AREA)

    # grana del sensore: solo dove c'e' immagine, lo sfondo resta nero
    rng = np.random.default_rng(a.seed)
    lum = out.mean(axis=2, keepdims=True)
    mask = sstep(0.015, 0.12, lum)
    grain = rng.normal(0, 1, (oh, ow, 1)).astype(np.float32) * 0.8 + rng.normal(0, 1, (oh, ow, 3)).astype(np.float32) * 0.35
    out = out + a.grain * grain * mask * np.sqrt(np.clip(lum, 0, 1))
    out8 = np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
    cv2.imwrite(a.out, out8[..., ::-1])
    print("scritto", a.out, out8.shape)


if __name__ == "__main__":
    main()
