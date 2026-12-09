"""
Sovrimpressioni della versione con didascalie: titolo e testo dello stadio (in basso a sinistra),
indicatore del tempo (in alto a sinistra), luogo (in alto a destra), barra di scala (in basso a destra).
Il testo è pre-rasterizzato (con ombra morbida) e messo in cache.
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .core import W, H, RS

FONT_DIR = '/usr/share/fonts/opentype/inter/'


def _font(name, size):
    return ImageFont.truetype(FONT_DIR + name, max(8, int(round(size * RS))))


class Overlay:
    def __init__(self):
        self.f_title = _font('Inter-SemiBold.otf', 50)
        self.f_kicker = _font('Inter-Medium.otf', 22)
        self.f_text = _font('Inter-Regular.otf', 29)
        self.f_hud = _font('Inter-Medium.otf', 27)
        self.f_small = _font('Inter-Regular.otf', 21)
        self.f_scale = _font('Inter-Medium.otf', 23)
        # corsivo per i nomi scientifici (testo fra trattini bassi: _Galba truncatula_)
        self.italic = {id(self.f_title): _font('Inter-SemiBoldItalic.otf', 50),
                       id(self.f_kicker): _font('Inter-MediumItalic.otf', 22),
                       id(self.f_text): _font('Inter-Italic.otf', 29),
                       id(self.f_hud): _font('Inter-MediumItalic.otf', 27),
                       id(self.f_small): _font('Inter-Italic.otf', 21)}
        # titolo d'apertura e titoli di coda
        self.f_cover = {'cov_a': _font('InterDisplay-Light.otf', 46),
                        'cov_b': _font('InterDisplay-SemiBoldItalic.otf', 108),
                        'cov_c': _font('Inter-Regular.otf', 27),
                        'cov_d': _font('InterDisplay-Medium.otf', 40)}
        self.italic[id(self.f_cover['cov_c'])] = _font('Inter-Italic.otf', 27)
        self.cache = {}
        yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        # velo scuro in basso per la leggibilità del testo
        self.band = np.clip((yy - 0.60) / 0.40, 0, 1) ** 1.6

    # -------------------------------------------------------------- testo in cache
    def text(self, s, font, color=(255, 255, 255), shadow=0.55, track=0):
        key = (s, id(font), color, shadow)
        if key in self.cache:
            return self.cache[key]
        pad = int(14 * RS) + 4
        if '_' in s and id(font) in self.italic:
            # segmenti alternati tondo / corsivo, sulla stessa linea di base
            segs = s.split('_')
            fonts = [font if k % 2 == 0 else self.italic[id(font)] for k in range(len(segs))]
            plain = s.replace('_', '')
            bb = font.getbbox(plain)
            tw = sum(f.getlength(sg) for f, sg in zip(fonts, segs))
            bbox = (bb[0], bb[1], bb[0] + int(math.ceil(tw)) + 2, bb[3])
            w = bbox[2] - bbox[0] + 2 * pad
            h = bbox[3] - bbox[1] + 2 * pad
            im = Image.new('L', (w, h), 0)
            d = ImageDraw.Draw(im)
            x = pad - bb[0]
            for f, sg in zip(fonts, segs):
                d.text((x, pad - bb[1]), sg, font=f, fill=255)
                x += f.getlength(sg)
        else:
            bbox = font.getbbox(s)
            w = bbox[2] - bbox[0] + 2 * pad
            h = bbox[3] - bbox[1] + 2 * pad
            im = Image.new('L', (w, h), 0)
            d = ImageDraw.Draw(im)
            d.text((pad - bbox[0], pad - bbox[1]), s, font=font, fill=255)
        a = np.asarray(im, np.float32) / 255.0
        sh = np.asarray(im.filter(ImageFilter.GaussianBlur(max(1.0, 5 * RS))), np.float32) / 255.0
        out = (a, np.clip(sh * 1.6, 0, 1) * shadow, np.asarray(color, np.float32) / 255.0, pad, bbox)
        self.cache[key] = out
        return out

    def blit(self, img, item, x, y, alpha, anchor='lt'):
        """x,y: posizione dell'angolo del testo (senza margine)."""
        a, sh, col, pad, bbox = item
        h, w = a.shape
        tw, th = w - 2 * pad, h - 2 * pad
        if anchor[0] == 'r':
            x = x - tw
        if anchor[1] == 'b':
            y = y - th
        X0, Y0 = int(round(x)) - pad, int(round(y)) - pad
        x0, y0 = max(0, X0), max(0, Y0)
        x1, y1 = min(W, X0 + w), min(H, Y0 + h)
        if x1 <= x0 or y1 <= y0 or alpha <= 0.002:
            return tw, th
        aa = a[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0, None] * alpha
        ss = sh[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0, None] * alpha
        reg = img[y0:y1, x0:x1]
        reg *= (1 - ss)
        reg += (col[None, None, :] - reg) * aa
        return tw, th

    # -------------------------------------------------------------- barra di scala
    @staticmethod
    def nice_scale(s_px_per_um, target=(150, 330)):
        """Lunghezza 'tonda' (µm) che occupa fra target[0] e target[1] px a 1080p."""
        cands = [5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000, 20000]
        s = s_px_per_um / RS
        best = cands[0]
        for c in cands:
            if c * s >= target[0]:
                best = c
                if c * s <= target[1]:
                    break
        return best

    @staticmethod
    def fmt_len(um):
        if um >= 1000:
            v = um / 1000
            return ('%g mm' % v).replace('.', ',')
        return '%d µm' % um

    def scalebar(self, img, s_px_per_um, alpha):
        L = self.nice_scale(s_px_per_um)
        lp = L * s_px_per_um
        x1 = W - int(70 * RS)
        y = H - int(66 * RS)
        x0 = x1 - lp
        th = max(2, int(round(6 * RS)))
        # ombra + barra
        ys, ye = int(y), int(y) + th
        xs, xe = int(round(x0)), int(round(x1))
        img[ys - 2:ye + 2, xs - 2:xe + 2] *= (1 - 0.35 * alpha)
        img[ys:ye, xs:xe] += (1.0 - img[ys:ye, xs:xe]) * alpha
        it = self.text(self.fmt_len(L), self.f_scale)
        self.blit(img, it, (xs + xe) / 2 - (it[0].shape[1] - 2 * it[3]) / 2, ys - int(12 * RS), alpha, anchor='lb')

    # -------------------------------------------------------------- composizione
    def compose(self, frame_u8, huds):
        """huds: [(dict, peso, shot, t)]. Restituisce un nuovo uint8."""
        img = frame_u8.astype(np.float32) / 255.0
        orig = huds
        if len(huds) == 2:
            # in una transizione le scritte non si sovrappongono: escono le prime, poi entrano le seconde
            wb = huds[1][1]
            huds = [(huds[0][0], max(0.0, 1.0 - 2.0 * wb), huds[0][2], huds[0][3]),
                    (huds[1][0], max(0.0, 2.0 * wb - 1.0), huds[1][2], huds[1][3])]
        # velo scuro: proporzionale alla presenza di una didascalia
        band_a = 0.0
        for hd, w, sh, t in orig:
            if hd.get('title'):
                band_a += w * hd.get('alpha_title', 1.0)
        if band_a > 0.002:
            img *= (1 - 0.40 * min(1.0, band_a) * self.band)[..., None]
        for hd, w, sh, t in huds:
            if not hd:
                continue
            # titolo d'apertura / titoli di coda: righe grandi, allineate a sinistra o centrate
            ac = w * hd.get('alpha_cover', 0.0)
            if hd.get('cover') and ac > 0.002:
                items = [self.text(ln, self.f_cover[fk], color=(246, 242, 236), shadow=0.7) for ln, fk in hd['cover']]
                gaps = [int(hd.get('cover_gap', 18) * RS)] * len(items)
                hs = [it[0].shape[0] - 2 * it[3] for it in items]
                tot = sum(hs) + sum(gaps[:-1])
                yy = hd.get('cover_y', 0.5) * H - tot / 2
                for k, it in enumerate(items):
                    tw = it[0].shape[1] - 2 * it[3]
                    if hd.get('cover_align', 'left') == 'center':
                        x = (W - tw) / 2
                    else:
                        x = hd.get('cover_x', 0.08) * W
                    a_k = ac * (0.82 if hd['cover'][k][1] in ('cov_a', 'cov_c') else 1.0)
                    self.blit(img, it, x, yy, a_k)
                    yy += hs[k] + gaps[k]
            # titolo e testo
            at = w * hd.get('alpha_title', 1.0)
            if hd.get('title') and at > 0.002:
                x = int(72 * RS)
                y = H - int(70 * RS)
                lines = hd.get('text', [])
                if isinstance(lines, str):
                    lines = [lines]
                # dal basso verso l'alto
                yy = y
                for ln in reversed(lines):
                    it = self.text(ln, self.f_text, color=(236, 240, 248))
                    _, th = self.blit(img, it, x, yy, at * 0.96, anchor='lb')
                    yy -= th + int(12 * RS)
                yy -= int(10 * RS)
                ttl = '_%s_' % hd['title'] if hd.get('title_italic') else hd['title']
                it = self.text(ttl, self.f_title)
                _, th = self.blit(img, it, x - 2, yy, at, anchor='lb')
                yy -= th + int(16 * RS)
                if hd.get('kicker'):
                    it = self.text(hd['kicker'].upper(), self.f_kicker, color=(200, 214, 240))
                    self.blit(img, it, x, yy, at * 0.9, anchor='lb')
            # tempo
            ah = w * hd.get('alpha_hud', 1.0)
            if hd.get('speed') and ah > 0.002:
                it = self.text(hd['speed'], self.f_hud)
                _, th = self.blit(img, it, int(72 * RS), int(56 * RS), ah)
                if hd.get('speed2'):
                    it = self.text(hd['speed2'], self.f_small, color=(214, 222, 236))
                    self.blit(img, it, int(72 * RS), int(56 * RS) + th + int(12 * RS), ah * 0.9)
            if hd.get('place') and ah > 0.002:
                it = self.text(hd['place'], self.f_small, color=(224, 230, 240))
                self.blit(img, it, W - int(72 * RS), int(60 * RS), ah * 0.92, anchor='rt')
            if hd.get('scale') and ah > 0.002:
                self.scalebar(img, hd['scale'], ah)
            if hd.get('note') and ah > 0.002:
                it = self.text(hd['note'], self.f_small, color=(214, 222, 236))
                self.blit(img, it, W - int(72 * RS), H - int(118 * RS), ah * 0.85, anchor='rb')
        return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def fade_in_out(t, dur, a=0.6, b=0.6, t0=0.0, t1=None):
    """Opacità di una sovrimpressione visibile fra t0 e t1 (default: tutta l'inquadratura)."""
    t1 = dur if t1 is None else t1
    if t < t0 or t > t1:
        return 0.0
    x = min((t - t0) / a if a > 0 else 1.0, (t1 - t) / b if b > 0 else 1.0, 1.0)
    return x * x * (3 - 2 * x)
