"""Bozza del ciclo in 3D: esposizione, render a blocchi, didascalie, codifica.

    python3 -m fasciola3d.montaggio expo           prepasso d'esposizione a bassa risoluzione
    python3 -m fasciola3d.montaggio render A B     fotogrammi [A, B) -> due spezzoni (pulito, con didascalie)
    python3 -m fasciola3d.montaggio join           unisce gli spezzoni e codifica i due video

Render a 960x540, uscita a 1280x720 (ingrandita), 24 fps. Il video è un anello: l'ultimo fotogramma
precede il primo, e anche l'esposizione è smussata in modo circolare.
"""
import math
import os
import subprocess
import sys
import time

os.environ.setdefault('FASCIOLA_RS', '0.6666667')     # didascalie a 1280x720

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import post, scena, vr
from .scena import D_CAM, FOV, T_TOTAL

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


# ----------------------------------------------------------------------------- didascalie
# (inizio, fine, sovrimpressione). Testi ripresi dalla versione 2D, dove sono documentati.
STAGES = [
    (0.0, 9.8, dict(kicker='1 · uovo', title='Uovo',
                    text=["Esce non embrionato con le feci dell'ospite (pecora, bovino, uomo)",
                          'In acqua dolce il miracidio si forma in 13–15 giorni a 26 °C'],
                    speed='time-lapse', speed2='due settimane in pochi secondi', place='acqua dolce')),
    (9.8, 17.5, dict(kicker='2 · schiusa', title='Schiusa',
                     text=['Luce e calore gonfiano due vacuoli fra embrione e guscio:',
                           "la pressione apre l'opercolo e il miracidio esce"],
                     speed='accelerato', place='acqua dolce')),
    (17.5, 29.0, dict(kicker='3 · miracidio', title='Miracidio',
                      text=['Nuota a circa 1,6 mm/s ruotando sul proprio asse',
                            'Vive al massimo una decina di ore: deve trovare la lumaca ospite'],
                      speed='nuoto sul posto', speed2='la camera lo segue', place='acqua dolce')),
    (29.0, 36.4, dict(kicker='4 · lumaca ospite', title='Penetrazione',
                      text=["Entra nella lumaca _Galba truncatula_ e perde le placche ciliate:",
                            'diventa una sporocisti'],
                      speed='accelerato', place='_Galba truncatula_')),
    (36.4, 48.4, dict(kicker='5 · sporocisti', title='Sporocisti',
                      text=['Un sacco senza ciglia: le sue cellule germinali formano,',
                            'senza fecondazione, le redie, che poi ne escono'],
                      speed='time-lapse', place='_Galba truncatula_')),
    (48.4, 61.8, dict(kicker='6 · redia', title='Redia',
                      text=['Ha una faringe e un intestino; dentro si formano le cercarie,',
                            'che escono dal poro di nascita dietro il collare'],
                      speed='time-lapse', place='_Galba truncatula_')),
    (61.8, 75.4, dict(kicker='7 · cercaria', title='Cercaria',
                      text=['Dopo alcune settimane le cercarie lasciano la lumaca e nuotano con la coda',
                            'Il corpo è scuro per i granuli delle cellule cistogene'],
                      speed='battito della coda rallentato', place='acqua dolce')),
    (75.4, 91.4, dict(kicker='8 · metacercaria', title='Incistamento',
                      text=["Si fissa all'erba o a piante acquatiche, perde la coda",
                            'e si chiude in una cisti: la metacercaria, la forma infettante'],
                      speed='tempo compresso', place="su erba o piante acquatiche")),
    (91.4, 100.6, dict(kicker='9 · ospite definitivo', title='Excistamento',
                       text=["Ingerita con l'erba, nel duodeno la bile stimola la giovane fasciola",
                             'a uscire dal tappo ventrale della cisti'],
                       speed='tempo compresso', place="intestino dell'ospite")),
    (100.6, 107.6, dict(kicker='10 · parete intestinale', title='Giovane fasciola',
                        text=["Si aggrappa con le ventose e le spine del tegumento, attraversa la parete",
                              "dell'intestino e raggiunge il fegato attraverso la cavità addominale"],
                        speed='tempo compresso', place='intestino → fegato')),
    (107.6, 121.4, dict(kicker='11 · fegato', title='Crescita',
                        text=['Per circa 6–7 settimane scava nel tessuto del fegato, si nutre e cresce;',
                              "l'intestino si ramifica. Poi entra nei dotti biliari, dove diventa adulta"],
                        speed='time-lapse', speed2='settimane in pochi secondi', place='fegato',
                        note='forme e dimensioni intermedie indicative')),
    (121.4, 134.2, dict(kicker='12 · dotti biliari', title='Adulto',
                        text=['Lungo fino a circa 3 cm, depone fino a decine di migliaia di uova al giorno:',
                              "con la bile arrivano all'intestino ed escono con le feci"],
                        speed='deposizione accelerata', place='dotti biliari')),
    (134.2, 144.0, dict(kicker='1 · uovo', title='Il ciclo ricomincia',
                        text=["Nell'acqua dolce, in circa due settimane, in ogni uovo si forma un nuovo miracidio"],
                        place='acqua dolce')),
]
FADE = 0.6


def _fio(t, t0, t1, a=0.8):
    if t < t0 or t > t1:
        return 0.0
    x = min((t - t0) / a, (t1 - t) / a, 1.0)
    return x * x * (3 - 2 * x)


def huds(t, k):
    """Sovrimpressioni al tempo t: lo stadio (incrociando i vicini), il tempo e la barra di scala."""
    out = []
    for n, (a, b, hd) in enumerate(STAGES):
        # peso dello stadio: 1 dentro, incrocio di +-FADE ai bordi (non al bordo dell'anello)
        wa = 1.0 if (n == 0 or t >= a + FADE) else max(0.0, (t - (a - FADE)) / (2 * FADE))
        wb = 1.0 if (n == len(STAGES) - 1 or t <= b - FADE) else max(0.0, ((b + FADE) - t) / (2 * FADE))
        w = min(wa, wb)
        if w <= 0:
            continue
        # le scritte di uno stadio escono prima che entrino quelle del successivo
        w2 = max(0.0, 2 * w - 1)
        main = {kk: v for kk, v in hd.items() if kk not in ('speed', 'speed2')}
        # titolo e testo: dentro lo stadio, con dissolvenze, al massimo 9 s; mai a cavallo dell'anello
        main['alpha_title'] = _fio(t, a + 0.5, min(b - 0.5, a + 9.0), 0.8)
        out.append((main, w2, None, t))
        if hd.get('speed'):
            sp = dict(speed=hd['speed'], speed2=hd.get('speed2'))
            # all'inizio del video l'indicazione del tempo entra piano (l'ultimo stadio non ne ha: anello)
            sp['alpha_hud'] = min(1.0, t / 1.0) if n == 0 else 1.0
            out.append((sp, w2, None, t))
    s = (OH / 2) / (D_CAM * math.tan(math.radians(FOV) / 2)) / k
    out.append((dict(scale=s), 1.0, None, t))
    return out


# ----------------------------------------------------------------------------- render a blocchi
def _ffmpeg(path, crf=16):
    return subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                             '-s', '%dx%d' % (OW, OH), '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
                             '-preset', 'medium', '-crf', str(crf), '-pix_fmt', 'yuv420p', path],
                            stdin=subprocess.PIPE)


def render_chunk(a, b):
    from fasciola.testi import Overlay
    os.makedirs(PARTS, exist_ok=True)
    expo = np.load(EXPO)
    sc = scena.Scene()
    ov = Overlay()
    tag = '%04d_%04d' % (a, b)
    p1 = _ffmpeg(os.path.join(PARTS, 'pulito_%s.mp4' % tag))
    p2 = _ffmpeg(os.path.join(PARTS, 'didascalie_%s.mp4' % tag))
    t0 = time.time()
    for i in range(a, b):
        t = i / FPS
        fr, rgb = render_hdr(sc, t, RW, RH, seed=i)
        img = post.finish(rgb, exposure=float(expo[i]), grain=0.008, seed=i)
        img = cv2.resize(img, (OW, OH), interpolation=cv2.INTER_LANCZOS4)
        p1.stdin.write(img.tobytes())
        p2.stdin.write(ov.compose(img, huds(t, fr['k'])).tobytes())
        if (i - a) % 24 == 0:
            el = time.time() - t0
            print('%s frame %d t=%.2f %s %.2fs/f eta %.0fs' % (tag, i, t, fr.get('stage', ''), el / (i - a + 1),
                                                               el / (i - a + 1) * (b - i - 1)), flush=True)
    for p in (p1, p2):
        p.stdin.close()
        p.wait()
    with open(os.path.join(PARTS, 'ok_%s' % tag), 'w') as f:
        f.write('%.0f\n' % (time.time() - t0))


def join(kbps=3800):
    for name in ('pulito', 'didascalie'):
        parts = sorted(p for p in os.listdir(PARTS) if p.startswith(name + '_') and p.endswith('.mp4'))
        lst = os.path.join(PARTS, name + '.txt')
        with open(lst, 'w') as f:
            for p in parts:
                f.write("file '%s'\n" % os.path.join(PARTS, p))
        src = os.path.join(PARTS, name + '_tutto.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', src],
                       check=True)
        dst = os.path.join(OUT, 'fasciola_ciclo_3d_bozza_%s.mp4' % name)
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
