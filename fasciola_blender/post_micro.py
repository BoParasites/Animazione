"""Post-produzione "da microscopio" dei fotogrammi di una clip: quello che l'ottica e la telecamera aggiungono
all'immagine e che un render pulito non ha.

  - morbidezza: l'immagine di un obiettivo non è nitida al pixel (diffrazione, lenti);
  - alone (bloom): le parti chiare si allargano un po', più forte vicino e debole lontano;
  - aberrazione cromatica laterale: rosso e blu ingranditi in modo appena diverso, frange colorate ai bordi;
  - vignettatura leggera;
  - fondo non perfettamente nero: una velatura debole e irregolare che cambia piano (luce diffusa nell'acqua);
  - grana del sensore, diversa a ogni fotogramma, più visibile sulle parti chiare.

Uso (con lo stesso Python di Blender, che ha numpy, scipy e PIL):
    python post_micro.py clip/06_cercaria [--forza 1.0] [--alone 1.0]
Legge f_NNNN.png e scrive p_NNNN.png nella stessa cartella (salta quelli già fatti).
--alone scala solo il bloom; senza, vale ALONE per la cartella (1 se non c'è; per i fotogrammi del film, ALONE_FILM). L'adulto è grande, chiaro e opaco,
ripreso a occhio nudo nel video: lì attorno al verme non c'è alone.
"""
import glob
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as nd


ALONE = {'09_adulto': 0.25}
# nel film (cartella fotogrammi/) l'alone cambia col tempo: quasi nullo mentre si vede l'adulto (secondi)
ALONE_FILM = [(0.0, 1.0), (53.0, 1.0), (56.0, 0.25), (69.0, 0.25), (71.0, 1.0), (72.0, 1.0)]


def velatura(shape, seme, scala):
    g = np.random.default_rng(seme)
    h, w = shape
    a = g.normal(size=(max(2, int(h / scala)) + 2, max(2, int(w / scala)) + 2))
    z = nd.zoom(a, ((h + 2 * scala) / a.shape[0], (w + 2 * scala) / a.shape[1]), order=3)
    return z[scala:scala + h, scala:scala + w]


def tratta(img, f, forza=1.0, seme=0, alone=1.0):
    x = img.astype(np.float32) / 255.0
    lin = x ** 2.2
    h, w = lin.shape[:2]
    # morbidezza
    lin = nd.gaussian_filter(lin, sigma=(0.55 * w / 960, 0.55 * w / 960, 0))
    # alone: due scale
    b1 = nd.gaussian_filter(lin, sigma=(0.008 * w, 0.008 * w, 0))
    b2 = nd.gaussian_filter(lin, sigma=(0.035 * w, 0.035 * w, 0))
    lin = lin + forza * alone * (0.10 * b1 + 0.06 * b2)
    # aberrazione cromatica laterale (rosso un po' più grande, blu un po' più piccolo)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    for c, k in ((0, 1.0 + 0.0016 * forza), (2, 1.0 - 0.0016 * forza)):
        lin[..., c] = nd.map_coordinates(lin[..., c], [cy + (yy - cy) / k, cx + (xx - cx) / k], order=1,
                                         mode='nearest')
    # vignettatura
    r2 = ((xx - cx) / cx) ** 2 * 0.6 + ((yy - cy) / cy) ** 2 * 0.4
    lin *= (1.0 - 0.16 * forza * r2)[..., None]
    # velatura del fondo: luce diffusa debolissima, a chiazze larghe che derivano lentamente
    t = f / 24.0
    v = velatura((h, w), 1000 + seme, int(0.18 * w))
    v2 = velatura((h, w), 2000 + seme, int(0.18 * w))
    a = 0.5 + 0.5 * np.sin(2 * np.pi * t / 7.0)
    vel = np.clip(0.5 + 0.5 * ((1 - a) * v + a * v2), 0, 1) ** 2
    lin += forza * 0.0007 * vel[..., None] * np.array([0.9, 0.95, 1.0], dtype=np.float32)
    out = np.clip(lin, 0, None) ** (1 / 2.2)
    # grana: rumore un po' sfocato (non a pixel singolo), più forte sulle parti chiare, con un po' di colore
    g = np.random.default_rng(seme * 100003 + f)
    lum = out.mean(axis=2, keepdims=True)
    n = nd.gaussian_filter(g.normal(size=(h, w, 1)).astype(np.float32), sigma=(0.6, 0.6, 0)) * 1.6
    nc = nd.gaussian_filter(g.normal(size=(h, w, 3)).astype(np.float32), sigma=(0.9, 0.9, 0)) * 1.6
    out = out + forza * (0.0045 + 0.02 * np.sqrt(lum)) * n + forza * 0.003 * nc
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    args = sys.argv[1:]
    d = args[0]
    forza = float(args[args.index('--forza') + 1]) if '--forza' in args else 1.0
    nome = os.path.basename(os.path.normpath(d))
    alone = float(args[args.index('--alone') + 1]) if '--alone' in args else ALONE.get(nome, 1.0)
    seme = sum(map(ord, nome))
    for fp in sorted(glob.glob(os.path.join(d, 'f_*.png'))):
        op = fp.replace('f_', 'p_')
        if os.path.exists(op) and os.path.getmtime(op) > os.path.getmtime(fp):
            continue
        f = int(os.path.basename(fp)[2:6])
        img = np.asarray(Image.open(fp).convert('RGB'))
        a = float(np.interp((f - 1) / 24.0, *zip(*ALONE_FILM))) if nome == 'fotogrammi' and '--alone' not in args \
            else alone
        Image.fromarray(tratta(img, f, forza, seme, a)).save(op)
    print('fatto', d)


if __name__ == '__main__':
    main()
