"""Bozza del ciclo in 3D: esposizione, render a blocchi, codifica. Nessuna scritta nel video.

    python3 -m fasciola3d.montaggio expo           prepasso d'esposizione a bassa risoluzione
    python3 -m fasciola3d.montaggio render A B     fotogrammi [A, B) -> uno spezzone
    python3 -m fasciola3d.montaggio join           unisce gli spezzoni e codifica il video

Render a 960x540, uscita a 1280x720 (ingrandita), 24 fps. Il video è un anello: l'ultimo fotogramma
precede il primo, e anche l'esposizione è smussata in modo circolare.
"""
import math
import os
import subprocess
import sys
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import post, scena, vr
from .scena import T_TOTAL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'out_fasciola3d')
PARTS = os.path.join(OUT, 'parti')
FPS = 24
NF = int(round(T_TOTAL * FPS))
RW, RH = 960, 540
OW, OH = 1280, 720
EGG_RGB = np.array([4.4, 3.3, 1.8], np.float32) * 0.8     # luminosità media dell'uovo nel render (k = 1)


# ----------------------------------------------------------------------------- uova lontane come punti
def add_sprites(rgb, sprites, cam):
    """Le uova piccole sullo schermo (pochi pixel) si disegnano anche come punti luminosi, come
    farebbero in campo scuro; sopra i ~7 px di raggio resta solo il render volumetrico."""
    H, W = rgb.shape[:2]
    for pos, rad, a in sprites:
        x, y, z = cam.project(pos, W, H)
        if z <= 1e-3:
            continue
        r = rad / cam.pixel_size(z, H)
        w = a * float(np.clip((7.0 - r) / 4.0, 0, 1))
        if w <= 0.003:
            continue
        s = max(0.75, 0.6 * r)
        x0, x1 = int(math.floor(x - 4 * s)), int(math.ceil(x + 4 * s)) + 1
        y0, y1 = int(math.floor(y - 4 * s)), int(math.ceil(y + 4 * s)) + 1
        if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
            continue
        x0c, x1c, y0c, y1c = max(x0, 0), min(x1, W), max(y0, 0), min(y1, H)
        gx = np.exp(-0.5 * ((np.arange(x0c, x1c) + 0.5 - x) / s) ** 2)
        gy = np.exp(-0.5 * ((np.arange(y0c, y1c) + 0.5 - y) / s) ** 2)
        rgb[y0c:y1c, x0c:x1c] += w * gy[:, None, None] * gx[None, :, None] * EGG_RGB
    return rgb


def render_hdr(sc, t, W, H, seed):
    fr = sc.frame(t)
    rgb, _ = vr.render(fr['objs'], fr['cam'], W, H, seed=seed)
    add_sprites(rgb, fr.get('sprites', []), fr['cam'])
    return fr, rgb


# ----------------------------------------------------------------------------- esposizione
EXPO = os.path.join(OUT, 'esposizione.npy')


def exposure_plan(step=2, W=192):
    sc = scena.Scene()
    idx = np.arange(0, NF, step)
    p = np.full(len(idx), np.nan)
    t0 = time.time()
    for n, i in enumerate(idx):
        _, rgb = render_hdr(sc, i / FPS, W, W * 9 // 16, seed=7)
        m = rgb.max(-1)
        v = m[m > 1e-3]
        if len(v) > 12:
            p[n] = np.percentile(v, 99.5)
        if n % 100 == 0:
            print('expo %d/%d %.0fs' % (n, len(idx), time.time() - t0), flush=True)
    ok = np.isfinite(p)
    le = np.log(0.85 / p[ok])
    le = np.interp(idx, idx[ok], le, period=NF)
    le = gaussian_filter1d(le, 0.5 * FPS / step, mode='wrap')
    expo = np.exp(np.interp(np.arange(NF), idx, le, period=NF))
    os.makedirs(OUT, exist_ok=True)
    np.save(EXPO, expo)
    np.save(os.path.join(OUT, 'esposizione_grezza.npy'), np.stack([idx, p]))
    print('expo min %.3f max %.3f' % (expo.min(), expo.max()))


# ----------------------------------------------------------------------------- render a blocchi
def _ffmpeg(path, crf=16):
    return subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                             '-s', '%dx%d' % (OW, OH), '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
                             '-preset', 'medium', '-crf', str(crf), '-pix_fmt', 'yuv420p', path],
                            stdin=subprocess.PIPE)


def render_chunk(a, b):
    os.makedirs(PARTS, exist_ok=True)
    expo = np.load(EXPO)
    sc = scena.Scene()
    tag = '%04d_%04d' % (a, b)
    p1 = _ffmpeg(os.path.join(PARTS, 'pulito_%s.mp4' % tag))
    t0 = time.time()
    for i in range(a, b):
        t = i / FPS
        fr, rgb = render_hdr(sc, t, RW, RH, seed=i)
        img = post.finish(rgb, exposure=float(expo[i]), grain=0.008, seed=i)
        img = cv2.resize(img, (OW, OH), interpolation=cv2.INTER_LANCZOS4)
        p1.stdin.write(img.tobytes())
        if (i - a) % 24 == 0:
            el = time.time() - t0
            print('%s frame %d t=%.2f %s %.2fs/f eta %.0fs' % (tag, i, t, fr.get('stage', ''), el / (i - a + 1),
                                                               el / (i - a + 1) * (b - i - 1)), flush=True)
    p1.stdin.close()
    p1.wait()
    with open(os.path.join(PARTS, 'ok_%s' % tag), 'w') as f:
        f.write('%.0f\n' % (time.time() - t0))


def join(kbps=3200):
    for name in ('pulito',):
        parts = sorted(p for p in os.listdir(PARTS) if p.startswith(name + '_') and p.endswith('.mp4'))
        lst = os.path.join(PARTS, name + '.txt')
        with open(lst, 'w') as f:
            for p in parts:
                f.write("file '%s'\n" % os.path.join(PARTS, p))
        src = os.path.join(PARTS, name + '_tutto.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', src],
                       check=True)
        dst = os.path.join(OUT, 'fasciola_ciclo_3d_bozza.mp4')
        log = os.path.join(PARTS, 'x264_' + name)
        common = ['-c:v', 'libx264', '-preset', 'slow', '-b:v', '%dk' % kbps, '-pix_fmt', 'yuv420p',
                  '-passlogfile', log]
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src] + common + ['-pass', '1', '-an', '-f', 'mp4',
                                                                                 os.devnull], check=True)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src] + common + ['-pass', '2', '-movflags', '+faststart',
                                                                                 dst], check=True)
        print(dst, os.path.getsize(dst) / 1e6, 'MB')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'expo':
        exposure_plan()
    elif cmd == 'render':
        render_chunk(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == 'join':
        join()
