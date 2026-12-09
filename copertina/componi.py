#!/usr/bin/env python3
"""
Compone la copertina YouTube dai due G-buffer di scolice.c, con una resa da
foto allo stereomicroscopio su fondo nero (tessuto bianco latte):

  * tessuto traslucido: la luce diffusa viene sparsa sotto la superficie
    (sfocatura in spazio schermo che rispetta la profondita', piu' larga nel
    rosso) e passa attraverso le parti sottili (bordi delle ventose, uncini,
    contorni) in base allo spessore attraversato;
  * riflessi da tessuto bagnato (GGX) e uncini lucidi e ambrati;
  * i manici degli uncini si intravedono attraverso il rostello;
  * profondita' di campo, alone delle luci, grana del sensore.

Meta' sinistra Taenia solium, meta' destra Taenia saginata.

Uso:
  python3 componi.py solium.bin saginata.bin --out copertina.png [--size 1280x720]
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
ALB_HOOK = np.array([0.50, 0.34, 0.15], np.float32)   # uncini: ambra chiaro, rifrangenti
ALB_HOOK_TIP = np.array([0.62, 0.52, 0.36], np.float32)  # punta sottile, quasi trasparente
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


def terms(G, meta):
    """Termini di shading alla risoluzione di render."""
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
    ht = G[..., 17:18] if G.shape[2] > 17 else np.full_like(hook, 0.6)
    scale = G.shape[1] / 1280

    nl = n @ L.T                      # (H, W, 3)
    nv = np.clip(n @ V, 0.04, 1.0)

    # albedo
    body = ALB_BODY * (1 + (var - 0.5) * np.array([0.08, -0.02, -0.16], np.float32))
    emb = cv2.GaussianBlur(emb, (0, 0), 1.2 * scale)[..., None]
    body = body * (1 - 0.85 * emb * np.array([0.40, 0.62, 1.0], np.float32))
    A = body * (1 - cav) + ALB_CAV * cav
    A = A * (1 - 0.55 * dep)
    # uncini: piu' scuri e saturi dove sono spessi (manico e guardia), piu'
    # chiari e quasi trasparenti verso la punta, con macchie irregolari e bordi
    # che si scuriscono di taglio (chitina spessa vista di sbieco)
    hk = ALB_HOOK * (0.92 + 0.38 * sstep(0.22, 0.80, ht)) * (1 + (var - 0.5) * 0.35)
    tip = sstep(0.86, 1.0, ht) * 0.55
    hk = hk * (1 - tip) + ALB_HOOK_TIP * tip
    hk = hk * (0.62 + 0.38 * np.sqrt(nv))[..., None]
    A = A * (1 - hook) + hk * hook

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
        base = ggx(nh, nli, nvh, vh, 0.45 * (1 - hook) + 0.27 * hook, 0.028 * (1 - hook) + 0.045 * hook)
        coat = ggx(nh, nli, nvh, vh, 0.24, 0.02) * (1 - hook) * 0.5
        # velo umido a chiazze sugli uncini: riflessi piccoli e netti, non una
        # lucentezza uniforme da plastica
        coat += ggx(nh, nli, nvh, vh, 0.07, 0.03) * hook * 0.35 * sstep(0.35, 0.75, var)
        S += (LIGHT_COL[i] * LIGHT_INT[i]) * (base + coat) * sh[..., i:i + 1]
    S *= (0.35 + 0.65 * ao)[..., None]
    return dict(cov=cov, E=E, A=A, S=S, Z=G[..., 13], wy=G[..., 10])


def downsample(T, size):
    """Riduce i termini (premoltiplicati per la copertura) alla risoluzione di lavoro."""
    w, h = size
    cov = T["cov"]
    out = {"cov": cv2.resize(cov, (w, h), interpolation=cv2.INTER_AREA)}
    c = np.maximum(out["cov"], 1e-6)
    for k in ("E", "A", "S"):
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
    T = terms(G, meta)
    del G
    T = downsample(T, work)
    W = work[0]
    s = W / 1280                                  # pixel di lavoro per pixel finale
    fov, dist = float(meta[10]), float(meta[11])
    unit_px = work[1] / (2 * dist * np.tan(fov / 2))   # pixel per unita' sul piano a fuoco
    # raggi di diffusione: ~0.012 / 0.008 / 0.006 unita' (R, G, B)
    sig = [0.012 * unit_px * args.sss, 0.008 * unit_px * args.sss, 0.006 * unit_px * args.sss]
    Es = sss_blur(T["E"], T["Z"], T["cov"], sig, zsig=0.02)
    E = 0.5 * T["E"] + 0.5 * Es
    col = T["A"] * E + T["S"]
    # le luci sono puntate sulla testa: il collo si spegne verso il basso
    col *= (sstep(-0.98, -0.38, T["wy"]) ** 1.3)[..., None]
    P = col * T["cov"][..., None]
    # messa a fuoco sul davanti (bordi delle ventose e corona)
    m = T["cov"] > 0.5
    focus = float(np.percentile(T["Z"][m], 12))
    P, a = depth_of_field(P, T["cov"], T["Z"], focus, k=args.dof * s, rmax=8 * s)
    return P, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solium")
    ap.add_argument("saginata")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--work", type=float, default=2.0, help="risoluzione di lavoro rispetto all'uscita")
    ap.add_argument("--gap", type=float, default=0.0035, help="larghezza del taglio (frazione della larghezza)")
    ap.add_argument("--exposure", type=float, default=0.45)
    ap.add_argument("--sss", type=float, default=1.0, help="raggio della diffusione sottocutanea (x)")
    ap.add_argument("--dof", type=float, default=3.5, help="sfocatura (pixel finali per unita' di distanza)")
    ap.add_argument("--grain", type=float, default=0.012)
    ap.add_argument("--sharpen", type=float, default=0.35, help="maschera di contrasto finale (0 = niente)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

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
    # definizione: maschera di contrasto leggera, a scala costante rispetto all'immagine
    if a.sharpen > 0:
        out = out + a.sharpen * (out - cv2.GaussianBlur(out, (0, 0), 0.7 * ow / 1280))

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
