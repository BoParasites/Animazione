#!/usr/bin/env python3
"""
Compone la variante "scontro" della copertina dal G-buffer di scontro.c:
due scolici apice contro apice (T. saginata a sinistra, T. solium a destra)
con una scintilla nel punto di contatto, su un fondo di nebulosa scura.

La resa del tessuto e degli uncini e' quella di componi.py (stesse funzioni);
qui si aggiungono la luce calda della scintilla (diretta, con ombra, e
trasmessa attraverso il tessuto sottile), il fondo, le scintille e il bagliore.

Uso:
  python3 componi_scontro.py scontro.bin --out copertina_scontro.png [--size 1280x720]
"""
import argparse

import cv2
import numpy as np

import componi as C

SHADOW_WARM = np.array([1.00, 0.80, 0.60], np.float32)
SPARK_COL = np.array([1.00, 0.62, 0.28], np.float32)   # luce della scintilla, calda
# qui il riempimento frontale fa quasi tutta la luce sulle facce: neutro-caldo,
# cosi' le pieghe in ombra restano color crema e non virano al grigio-blu
C.LIGHT_COL[2] = np.array([1.00, 0.94, 0.86], np.float32)


def background(ow, oh, rng):
    """Nebulosa scura blu-verde con polvere e bokeh."""
    def octave_noise(scale):
        scale *= ow / 3840   # stesse nubi a ogni risoluzione
        h, w = max(2, int(oh / scale)), max(2, int(ow / scale))
        n = rng.random((h, w)).astype(np.float32)
        return cv2.resize(n, (ow, oh), interpolation=cv2.INTER_CUBIC)

    n = sum(octave_noise(s) * a for s, a in ((260, 0.5), (120, 0.28), (55, 0.14), (24, 0.08)))
    n = cv2.GaussianBlur(n, (0, 0), ow / 400)
    n = np.clip((n - 0.38) / 0.5, 0, 1) ** 2
    yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    xx /= ow
    yy /= oh
    # piu' luminosa in alto e ai lati, piu' scura al centro-basso dietro i corpi
    shape = 0.55 + 0.45 * (np.abs(xx - 0.5) * 1.6) + 0.35 * (1 - yy)
    vign = np.clip(1.15 - 1.1 * ((xx - 0.5) ** 2 * 1.6 + (yy - 0.45) ** 2 * 2.2), 0, 1)
    base = np.array([0.0035, 0.0085, 0.013], np.float32)
    teal = np.array([0.050, 0.180, 0.200], np.float32)
    deep = np.array([0.010, 0.030, 0.060], np.float32)
    bg = base + (teal * n[..., None] + deep * (1 - n[..., None]) * 0.5) * (shape * vign)[..., None]
    # bokeh: dischi morbidi, pochi grandi e molti piccoli
    bok = np.zeros((oh, ow), np.float32)
    s = ow / 1280
    for _ in range(140):
        x, y = rng.random() * ow, rng.random() * oh
        r = (1.5 + 10 * rng.random() ** 3) * s
        a = 0.25 + 0.75 * rng.random()
        cv2.circle(bok, (int(x), int(y)), max(1, int(r)), a, -1, lineType=cv2.LINE_AA)
    bok = cv2.GaussianBlur(bok, (0, 0), 1.2 * s)
    dust = (rng.random((oh, ow)) > 0.9993).astype(np.float32) * rng.random((oh, ow)).astype(np.float32)
    dust = cv2.GaussianBlur(dust, (0, 0), 0.6 * s) * 6
    bg += (bok * 0.09 + dust * 0.10)[..., None] * np.array([0.45, 0.85, 0.95], np.float32) * vign[..., None]
    return bg


def sparks(ow, oh, cx, cy, rng, n=300):
    """Scintille: scie che partono dal contatto, con un po' di gravita'."""
    ss = 2  # disegnate al doppio e poi ridotte: bordi morbidi
    W, H = ow * ss, oh * ss
    can = np.zeros((H, W, 3), np.float32)
    s = ow / 1280 * ss
    for _ in range(n):
        # quasi tutte escono dallo spiraglio, in alto e in basso; poche di lato
        if rng.random() < 0.75:
            ang = (np.pi / 2 if rng.random() < 0.55 else -np.pi / 2) + rng.normal(0, 0.55)
        else:
            ang = rng.random() * 2 * np.pi
        spd = (50 + 430 * rng.random() ** 2.4) * s
        dx, dy = np.cos(ang), np.sin(ang) * 1.15
        t1 = 0.15 + 0.85 * rng.random()
        tl = 0.03 + 0.07 * rng.random()
        g = 260 * s
        pts = []
        for t in np.linspace(max(t1 - tl, 0.02), t1, 6):
            pts.append((cx * ss + dx * spd * t, cy * ss + dy * spd * t + 0.5 * g * t * t))
        pts = np.array(pts, np.float32)
        hot = rng.random()
        col = np.array([0.55, 0.85, 1.0]) * (1 - hot) + np.array([0.75, 0.95, 1.0]) * hot  # BGR
        col = np.array([col[0] * 0.55, col[1] * 0.85, col[2]], np.float32)
        inten = (0.6 + 2.4 * rng.random() ** 3) * (1.2 - t1)
        w = max(1, int(round((0.7 + 1.3 * rng.random()) * s)))
        for k in range(len(pts) - 1):
            f = (k + 1) / (len(pts) - 1)
            p0 = tuple(int(v) for v in pts[k]); p1 = tuple(int(v) for v in pts[k + 1])
            cv2.line(can, p0, p1, (col * inten * f).tolist(), w, lineType=cv2.LINE_8)
    can = cv2.resize(can, (ow, oh), interpolation=cv2.INTER_AREA)
    # bagliore del punto di contatto
    yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (ow / 1280) ** 2
    core = 9.0 * np.exp(-r2 / (2 * 5.0 ** 2)) + 1.6 * np.exp(-r2 / (2 * 16.0 ** 2)) + 0.22 * np.exp(-r2 / (2 * 70.0 ** 2))
    flash = core[..., None] * np.array([0.55, 0.80, 1.0], np.float32)  # BGR, bianco caldo
    return can[..., ::-1], flash[..., ::-1]   # in RGB


def render(path, work, args):
    G, meta = C.load(path)
    # ombre: una leggera media pesata sulla copertura toglie la grana del
    # campionamento senza sbavare oltre i contorni
    sc = G.shape[1] / 1280
    cov = G[..., 0]
    cb = cv2.GaussianBlur(cov, (0, 0), 1.2 * sc) + 1e-6
    for c in (5, 6, 7):
        G[..., c] = np.where(cov > 0, cv2.GaussianBlur(G[..., c] * cov, (0, 0), 1.2 * sc) / cb, 0)
    # luce trasmessa dalle due key attraverso il tessuto sottile: con la
    # normale della forma senza rilievo (canali 20-22), non con quella delle
    # micro-pieghe, che la farebbe accendere a chiazze. La versione interna di
    # terms() si spegne con una corda enorme
    Ltr = meta[:9].reshape(3, 3)
    Etr = np.zeros(G.shape[:2] + (3,), np.float32)
    # a strisce: a piena risoluzione (4K x2) i temporanei non stanno in memoria
    for y0 in range(0, G.shape[0], 256):
        g = G[y0:y0 + 256]
        hook = g[..., 8:9]
        n0 = g[..., 20:23] if G.shape[2] > 22 else g[..., 1:4]
        nl0 = n0 @ Ltr.T
        sigt = C.SIG_TISSUE * (1 - hook) + C.SIG_HOOK * hook
        e = Etr[y0:y0 + 256]
        for i in range(2):
            w = C.sstep(0.3, -0.25, nl0[..., i:i + 1])
            e += (C.LIGHT_COL[i] * C.LIGHT_INT[i]) * np.exp(-sigt * g[..., 14 + i:15 + i]) * w * (0.35 - 0.15 * hook)
        # nelle zone in ombra il tessuto chiaro e traslucido resta caldo: un
        # poco della luce bloccata rientra per diffusione, calcolata sulla
        # forma liscia (cosi' le ombre non diventano chiazze grigie granulose)
        for i in range(3):
            e += (C.LIGHT_COL[i] * C.LIGHT_INT[i] * SHADOW_WARM) * (
                np.clip(nl0[..., i:i + 1], 0, 1) * (1 - g[..., 5 + i:6 + i]) * 0.55 * (1 - hook))
        e *= g[..., 0:1]
    G[..., 14:16] = 1e3
    T = C.terms(G, meta)
    T["E"] += Etr
    del Etr
    # luce della scintilla: diretta (con ombra) e trasmessa nel tessuto sottile
    for y0 in range(0, G.shape[0], 256):
        g = G[y0:y0 + 256]
        hook = g[..., 8:9]
        sig = C.SIG_TISSUE * (1 - hook) + C.SIG_HOOK * hook
        trans = np.exp(-sig * g[..., 19:20]) * C.sstep(0.6, 0.0, g[..., 19:20])
        T["E"][y0:y0 + 256] += SPARK_COL * args.spark * (g[..., 18:19] + 0.35 * trans)
    del G
    T = C.downsample(T, work)
    W = work[0]
    s = W / 1280
    fov, dist = float(meta[10]), float(meta[11])
    unit_px = work[1] / (2 * dist * np.tan(fov / 2))
    sigs = [0.012 * unit_px * args.sss, 0.008 * unit_px * args.sss, 0.006 * unit_px * args.sss]
    Es = C.sss_blur(T["E"], T["Z"], T["cov"], sigs, zsig=0.02)
    E = 0.5 * T["E"] + 0.5 * Es
    col = T["A"] * E + T["S"]
    # il nastro si spegne un poco scendendo (canale 10 = -distanza lungo il corpo)
    col *= (0.45 + 0.55 * C.sstep(-3.4, -0.9, T["wy"]))[..., None]
    P = col * T["cov"][..., None]
    m = T["cov"] > 0.5
    focus = float(np.percentile(T["Z"][m], 8))
    P, a = C.depth_of_field(P, T["cov"], T["Z"], focus, k=args.dof * s, rmax=8 * s)
    return P, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--work", type=float, default=2.0)
    ap.add_argument("--exposure", type=float, default=0.50)
    ap.add_argument("--sss", type=float, default=1.0)
    ap.add_argument("--dof", type=float, default=1.0)
    ap.add_argument("--spark", type=float, default=1.5, help="intensita' della luce della scintilla")
    ap.add_argument("--grain", type=float, default=0.012)
    ap.add_argument("--sharpen", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    ow, oh = (int(x) for x in a.size.split("x"))
    work = (int(round(ow * a.work)), int(round(oh * a.work)))
    P, alpha = render(a.scene, work, a)
    Wk = work[0]
    hi = np.clip(P - 0.75, 0, None)
    P = P + 0.10 * cv2.GaussianBlur(hi, (0, 0), Wk / 300) + 0.025 * cv2.GaussianBlur(hi, (0, 0), Wk / 70)
    P = cv2.resize(P.astype(np.float32), (ow, oh), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha.astype(np.float32), (ow, oh), interpolation=cv2.INTER_AREA)[..., None]

    rng = np.random.default_rng(a.seed)
    fx, fy = (float(v) for v in open(a.scene + ".txt").read().split())
    cx, cy = fx * ow, fy * oh
    bg = background(ow, oh, rng)
    sp, flash = sparks(ow, oh, cx, cy, rng)
    img = P + bg * (1 - alpha)
    # alone delle scintille e del lampo
    glow = sp + flash
    glow_wide = cv2.GaussianBlur(glow, (0, 0), 3 * ow / 1280) * 0.6 + cv2.GaussianBlur(glow, (0, 0), 14 * ow / 1280) * 0.35
    img = img + sp + flash + glow_wide

    img = C.aces(np.maximum(img, 0) * a.exposure) ** (1 / 2.2)
    if a.sharpen > 0:
        img = img + a.sharpen * (img - cv2.GaussianBlur(img, (0, 0), 0.7 * ow / 1280))
    lum = img.mean(axis=2, keepdims=True)
    grain = rng.normal(0, 1, (oh, ow, 1)).astype(np.float32) * 0.8 + rng.normal(0, 1, (oh, ow, 3)).astype(np.float32) * 0.35
    img = img + a.grain * grain * np.sqrt(np.clip(lum, 0.02, 1))
    out8 = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)
    cv2.imwrite(a.out, out8[..., ::-1])
    print("scritto", a.out, out8.shape)


if __name__ == "__main__":
    main()
