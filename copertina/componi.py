#!/usr/bin/env python3
"""
Compone la copertina YouTube dai due G-buffer prodotti da scolice.c:
meta' sinistra Taenia solium, meta' destra Taenia saginata, sfondo nero.

Uso:
  python3 componi.py solium.bin saginata.bin --out copertina.png --size 1280x720
"""
import argparse

import cv2
import numpy as np


def load(path):
    with open(path, "rb") as f:
        W, H, C = np.frombuffer(f.read(12), dtype=np.int32)
        meta = np.frombuffer(f.read(52), dtype=np.float32)
        G = np.fromfile(f, dtype=np.float32).reshape(H, W, C)
    lights = meta[:12].reshape(4, 3)
    return G, lights, float(meta[12])


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


KEY = np.array([1.00, 0.90, 0.76], np.float32) * 1.15
FILL = np.array([0.80, 0.62, 0.52], np.float32) * 0.16
RIM = np.array([0.70, 0.84, 1.00], np.float32) * 1.8
AMB = np.array([0.10, 0.07, 0.06], np.float32)

ALB_BODY = np.array([0.86, 0.71, 0.58], np.float32)
ALB_CAV = np.array([0.62, 0.38, 0.32], np.float32)
ALB_HOOK = np.array([0.42, 0.25, 0.08], np.float32)


def aces(x):
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


def shade(buf):
    # direzioni di luce ed elevazione arrivano dal file, come le ha usate scolice.c
    G, lights, elev = buf
    L_KEY, L_FILL, L_RIM_L, L_RIM_R = (unit(l) for l in lights)
    VIEW = unit([0.0, np.sin(elev), np.cos(elev)])  # teleobiettivo: vista ~costante
    cov = G[..., 0:1]
    n = G[..., 1:4]
    ao = G[..., 4:5]
    sh_k, sh_f, sh_rl, sh_rr = (G[..., k:k + 1] for k in (5, 6, 7, 8))
    hook = G[..., 9:10]
    cav = G[..., 10:11]
    wy = G[..., 11:12]
    dep = G[..., 12:13]
    var = G[..., 13:14]

    def ndl(L):
        return (n @ L)[..., None]

    nk, nf, nrl, nrr = ndl(L_KEY), ndl(L_FILL), ndl(L_RIM_L), ndl(L_RIM_R)
    nv = np.clip(ndl(VIEW), 0.0, 1.0)

    # macchie di colore leggere: piu' giallo / piu' rosato
    body = ALB_BODY * (1 + (var - 0.5) * np.array([0.10, -0.06, -0.22]))
    alb = body * (1 - cav) + ALB_CAV * cav
    alb = alb * (1 - 0.7 * dep)
    alb = alb * (1 - hook) + ALB_HOOK * hook

    wrap = 0.3
    wk = np.clip((nk + wrap) / (1 + wrap), 0, 1)
    diff = KEY * wk * sh_k + FILL * np.clip(nf, 0, 1) * sh_f + AMB * ao * (0.6 + 0.4 * n[..., 1:2])
    # finta diffusione sottocutanea: il terminatore si scalda
    sss = KEY * np.clip(wk - np.clip(nk, 0, 1), 0, 1) * sh_k * np.array([1.0, 0.42, 0.28]) * 0.45
    fres = (1 - nv) ** 3
    rim = RIM * fres * (np.clip(nrl, 0, 1) * sh_rl + np.clip(nrr, 0, 1) * sh_rr)
    # tessuto sottile in controluce: i bordi illuminati dalla key si scaldano
    trans = KEY * np.array([1.0, 0.55, 0.32]) * fres * np.clip(nk + 0.25, 0, 1) * sh_k * 0.9

    ks = 0.40 * (1 - hook) + 0.9 * hook
    shin = 70 * (1 - hook) + 110 * hook
    spec = np.zeros_like(diff)
    for L, col, sh in ((L_KEY, KEY, sh_k), (L_RIM_L, RIM, sh_rl), (L_RIM_R, RIM, sh_rr)):
        h = unit(L + VIEW)
        spec += col * np.clip(n @ h, 0, 1)[..., None] ** shin * sh * ks

    c = alb * diff + (sss + trans) * (1 - hook) + rim * (1 - 0.5 * hook) + spec
    c *= 0.25 + 0.75 * ao ** 1.3
    # il collo sfuma nel nero
    c *= (np.clip((wy + 0.85) / 0.42, 0, 1) ** 1.6)
    return c * cov, cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solium")
    ap.add_argument("saginata")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--gap", type=float, default=0.004, help="larghezza del taglio (frazione della larghezza)")
    ap.add_argument("--exposure", type=float, default=0.8)
    a = ap.parse_args()

    ca, _ = shade(load(a.solium))
    cb, _ = shade(load(a.saginata))
    H, W = ca.shape[:2]
    img = cb.copy()
    img[:, : W // 2] = ca[:, : W // 2]
    # bagliore leggero sulle luci alte
    hi = np.clip(img - 0.9, 0, None)
    img += 0.25 * cv2.GaussianBlur(hi, (0, 0), W / 200)

    g = max(1, int(round(a.gap * W / 2)))
    img[:, W // 2 - g: W // 2 + g] = 0

    img = aces(img * a.exposure) ** (1 / 2.2)
    ow, oh = (int(x) for x in a.size.split("x"))
    out = cv2.resize(img, (ow, oh), interpolation=cv2.INTER_AREA)
    out8 = np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
    cv2.imwrite(a.out, out8[..., ::-1])
    print("scritto", a.out, out8.shape)


if __name__ == "__main__":
    main()
