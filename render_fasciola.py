#!/usr/bin/env python3
"""
Ciclo vitale di Fasciola hepatica — rendering.

  python3 render_fasciola.py --still uova:1,6,12 schiusa:3,5 --rs 0.5      # fotogrammi di prova
  python3 render_fasciola.py --clip schiusa --rs 0.5                        # una sola inquadratura (mp4)
  python3 render_fasciola.py --video -j 4                                   # video completo (2 versioni)
"""
import argparse
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument('--still', nargs='*')
ap.add_argument('--clip', nargs='*')
ap.add_argument('--video', action='store_true')
ap.add_argument('--rs', type=float, default=1.0)
ap.add_argument('-j', type=int, default=os.cpu_count())
ap.add_argument('--out', default='out_fasciola')
ap.add_argument('--frames', default=None, help='intervallo a:b')
ap.add_argument('--captions', action='store_true', help='anche nelle anteprime')
args = ap.parse_args()
os.environ['FASCIOLA_RS'] = str(args.rs)

import numpy as np  # noqa: E402
import cv2  # noqa: E402

from fasciola.core import W, H, FPS  # noqa: E402
from fasciola import montaggio  # noqa: E402
from fasciola.testi import Overlay  # noqa: E402

os.makedirs(args.out, exist_ok=True)
TL = None
OV = None


def init(only):
    global TL, OV
    TL = montaggio.build(only)
    OV = Overlay()


def work(fi):
    clean, capt = TL.frame(fi, OV)
    return fi, clean, capt


def ffmpeg(path):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                             '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow',
                             '-crf', '17', '-tune', 'grain', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path],
                            stdin=subprocess.PIPE)


def run_frames(frames, only, name, write_capt=True):
    import multiprocessing as mp
    ctx = mp.get_context('fork')
    p_clean = ffmpeg(os.path.join(args.out, name + '.mp4'))
    p_capt = ffmpeg(os.path.join(args.out, name + '_didascalie.mp4')) if write_capt else None
    t0 = time.time()
    with ctx.Pool(args.j, initializer=init, initargs=(only,)) as pool:
        for k, (fi, clean, capt) in enumerate(pool.imap(work, frames, chunksize=4)):
            p_clean.stdin.write(clean.tobytes())
            if p_capt is not None:
                p_capt.stdin.write(capt.tobytes())
            if k % 30 == 0:
                el = time.time() - t0
                print('%d/%d  %.1fs  (%.2fs/fotogramma)' % (k, len(frames), el, el / (k + 1)), flush=True)
    for p in (p_clean, p_capt):
        if p is not None:
            p.stdin.close()
            p.wait()
    print('fatto in %.0fs' % (time.time() - t0))


if args.still:
    init(None)
    for spec in args.still:
        name, ts = spec.split(':')
        idx = [i for i, sh in enumerate(TL.shots) if sh.name == name][0]
        for t in [float(x) for x in ts.split(',')]:
            fi = int(round((TL.start[idx] + t) * FPS))
            t0 = time.time()
            clean, capt = TL.frame(fi, OV)
            img = capt if args.captions else clean
            fn = os.path.join(args.out, '%s_%05.2f.png' % (name, t))
            cv2.imwrite(fn, img[..., ::-1])
            print(fn, '%.2fs' % (time.time() - t0), flush=True)

if args.clip:
    init(args.clip)
    n = int(TL.total * FPS)
    frames = list(range(n))
    if args.frames:
        a, b = args.frames.split(':')
        frames = frames[int(a):int(b)]
    run_frames(frames, args.clip, 'clip_' + '_'.join(args.clip))

if args.video:
    init(None)
    n = int(round(TL.total * FPS))
    frames = list(range(n))
    if args.frames:
        a, b = args.frames.split(':')
        frames = frames[int(a):int(b)]
    print('durata %.1fs, %d fotogrammi' % (TL.total, n))
    run_frames(frames, None, 'fasciola_hepatica_ciclo')
