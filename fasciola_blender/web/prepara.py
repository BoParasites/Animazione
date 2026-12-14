"""Dalle mappe cotte ai file della pagina: colore con l'occlusione di contatto e un po' più di saturazione (nel film la
diffusione sotto la superficie scalda e satura il tessuto, qui non c'è), normali in WebP, maglia.

Uso:  python prepara.py CARTELLA_COTTE CARTELLA_PAGINA [saturazione] [peso_ao]
"""
import base64
import json
import os
import sys

import numpy as np
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
SAT = float(sys.argv[3]) if len(sys.argv) > 3 else 1.35
PESO_AO = float(sys.argv[4]) if len(sys.argv) > 4 else 0.8


def lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def ripara(a):
    """Texel mai cotti (neri: una riga sottile vicino alla punta, dove la griglia è più stretta del texel):
    presi dal primo texel buono sopra o sotto nella stessa colonna."""
    a = a.copy()
    buco = a.reshape(a.shape[0], a.shape[1], -1).max(-1) == 0
    for d in range(1, 9):
        for s_ in (d, -d):
            vicino = np.roll(a, s_, axis=0)
            ok = buco & (np.roll(buco, s_, axis=0) == 0)
            a[ok] = vicino[ok]
            buco &= ~ok
    return a


c = lin(ripara(np.asarray(Image.open(os.path.join(src, 'colore.png')).convert('RGB'), np.float32)) / 255.0)
pa = os.path.join(src, 'ao.png')
if os.path.exists(pa):
    ao = ripara(np.asarray(Image.open(pa).convert('L'), np.float32)) / 255.0
    c *= (1 - PESO_AO + PESO_AO * ao)[..., None]
y = (c * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(-1, keepdims=True)
c = y + (c - y) * SAT
Image.fromarray((srgb(c) * 255 + 0.5).astype(np.uint8)).save(os.path.join(dst, 'colore.jpg'), quality=90,
                                                               optimize=True)
Image.fromarray(ripara(np.asarray(Image.open(os.path.join(src, 'normali.png')).convert('RGB')))).save(os.path.join(dst, 'normali.webp'), quality=92,
                                                                  method=6)
meta = json.load(open(os.path.join(src, 'maglia.json')))
meta['dati'] = base64.b64encode(open(os.path.join(src, 'maglia.bin'), 'rb').read()).decode('ascii')
json.dump(meta, open(os.path.join(dst, 'maglia.json'), 'w'))
if os.path.exists(os.path.join(dst, 'maglia.bin')):
    os.remove(os.path.join(dst, 'maglia.bin'))
for f in sorted(os.listdir(dst)):
    print(f, os.path.getsize(os.path.join(dst, f)))
