"""Riduzione dello sfarfallio fra fotogrammi, a render finito (nessun nuovo rendering).

Il denoiser di Cycles (OIDN) lavora su un fotogramma alla volta: il rumore residuo che lascia
cambia da un fotogramma all'altro e in movimento si vede come un leggero "ribollire" della
superficie. Qui ogni fotogramma viene mediato con i vicini (±R) dopo averli riallineati con
il flusso ottico, così la media non crea scie quando la camera o la testa si muovono. Dove il
vicino riallineato non coincide (bordi scoperti, riflessi che cambiano davvero) il suo peso
crolla e resta il fotogramma originale.

Uso:  python denoise_temporale.py IN_DIR OUT_DIR [--da N --a M --raggio 2 --sigma 0.02]
"""
import argparse
import os
import sys

import cv2
import numpy as np


def carica(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        sys.exit(f'impossibile leggere {path}')
    sc = 65535.0 if im.dtype == np.uint16 else 255.0
    return im[..., :3].astype(np.float32) / sc


def grigio8(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    # curva leggera: il flusso lavora meglio con le ombre un po' aperte
    return np.clip(np.sqrt(np.clip(g, 0, 1)) * 255, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--da', type=int, default=0)
    ap.add_argument('--a', type=int, default=None)
    ap.add_argument('--raggio', type=int, default=2)
    ap.add_argument('--sigma', type=float, default=0.02)
    a = ap.parse_args()

    files = sorted(f for f in os.listdir(a.inp) if f.endswith('.png') and 'tmp' not in f)
    n = len(files)
    f1 = n if a.a is None else min(a.a, n)
    os.makedirs(a.out, exist_ok=True)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    cache = {}

    def get(i):
        if i not in cache:
            im = carica(os.path.join(a.inp, files[i]))
            cache[i] = (im, grigio8(im))
        return cache[i]

    H = W = None
    for t in range(a.da, f1):
        for k in list(cache):
            if k < t - a.raggio:
                del cache[k]
        cur, gcur = get(t)
        if H is None:
            H, W = cur.shape[:2]
            gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        acc = cur.copy()
        wsum = np.ones((H, W, 1), np.float32)
        for d in range(1, a.raggio + 1):
            for s in (-d, d):
                j = t + s
                if j < 0 or j >= n:
                    continue
                nb, gnb = get(j)
                flow = dis.calc(gcur, gnb, None)
                warped = cv2.remap(nb, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
                diff = np.abs(warped - cur).mean(axis=2)
                diff = cv2.GaussianBlur(diff, (0, 0), 1.5)
                # soglia relativa alla luminosità: nelle zone chiare il rumore è più ampio
                lum = cv2.GaussianBlur(cur.mean(axis=2), (0, 0), 1.5)
                sig = a.sigma * (0.3 + lum)
                w = np.exp(-(diff / sig) ** 2) * (0.85 ** (d - 1))
                w = w[..., None].astype(np.float32)
                acc += warped * w
                wsum += w
        res = acc / wsum
        out = np.clip(res * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
        cv2.imwrite(os.path.join(a.out, files[t]), out)
        print(f'{files[t]}  peso medio vicini {float(wsum.mean() - 1):.2f}', flush=True)


if __name__ == '__main__':
    main()
