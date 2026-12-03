"""Mappe degli organi per la versione 3D ricavate dal preparato fotografato (foto/texture.png).

Il preparato colorato dà la disposizione vera degli organi (testicoli ramificati, ovario, utero,
vitellogeni); qui la si ricolora come i vermi vivi del video di colangioscopia di riferimento
(clono/c.mp4): corpo grigio con una punta di azzurro-lavanda, massa interna bruno-dorata, margini
grigio-azzurri. Scrive in foto/:
- viva_colore.png  colore di base
- viva_densita.png quanto il tessuto è denso (organi): accorcia la diffusione della luce
- viva_rilievo.png rilievo leggero degli organi e grana del tegumento
Le mappe sono nello stesso spazio pixel della foto, quindi usano le stesse UV della versione foto.
Colori: corpo e massa bruna misurati su fotogrammi del video (rapporto con la parete del dotto,
presa come bianco); la ripartizione del bruno fra utero e vitellogeni e il tono di testicoli e ovario
sono una mia scelta, il video non li distingue.
"""
import os, json
import sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from forma import L0
D = os.path.join(HERE, 'foto')
t = cv2.imread(os.path.join(D, 'texture.png'), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
bgr, alpha = t[..., :3], t[..., 3]
P = json.load(open(os.path.join(D, 'profilo.json')))
H, Wd = alpha.shape
xh, Lpx = P['x_testa'], P['lunghezza_px']
inside = alpha > 0.5

# coordinate del corpo per ogni pixel: u lungo il corpo, c trasversale (-1..1)
xx, yy = np.meshgrid(np.arange(Wd, dtype=np.float32), np.arange(H, dtype=np.float32))
U = np.clip((xh - xx) / Lpx, 0, 1)
pu = np.array(P['u']); pm = np.array(P['mediana']); ph = np.array(P['semilarghezza'])
mid = np.interp(U, pu, pm); hw = np.maximum(np.interp(U, pu, ph), 1.0)
C = np.clip((mid - yy) / hw, -1, 1)


def sm(e0, e1, x):
    q = np.clip((x - e0) / (e1 - e0), 0, 1)
    return q * q * (3 - 2 * q)


# scurimento dovuto alla colorazione: 0 parenchima, 1 organo pieno
lum = 0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2]
ref = np.percentile(lum[inside], 85)          # parenchima chiaro
dark = np.clip((ref - lum) / (ref - np.percentile(lum[inside], 3)), 0, 1)
org = sm(0.18, 0.7, dark)
org = cv2.GaussianBlur(org, (0, 0), 1.2)
# la grana dei vitellogeni (follicoli piccoli) va tenuta; il resto si sfuma un poco in profondità
org_soft = cv2.GaussianBlur(org, (0, 0), 3.0)

# regioni lungo il corpo (testa u=0): utero tra acetabolo e ovario, poi ovario, poi testicoli
z_utero = sm(0.19, 0.27, U) * sm(0.62, 0.52, U)
z_ovario = sm(0.52, 0.6, U) * sm(0.7, 0.62, U)
z_test = sm(0.6, 0.68, U) * sm(0.99, 0.94, U)
z_vit = sm(0.22, 0.28, U) * sm(0.64, 0.58, U) * sm(0.55, 0.7, np.abs(C))
z_utero = z_utero * (1 - z_vit)

# dettaglio fine della colorazione (uova nell'utero, contorni degli organi): modula i toni
det = dark - cv2.GaussianBlur(dark, (0, 0), 6.0)
det = np.clip(det / (np.abs(det[inside]).max() + 1e-6) * 2.5, -1, 1)

# colori del verme vivo (BGR, valori sRGB). Misure dal video, rispetto alla parete bianca del dotto:
# corpo grigio (0.46, 0.48, 0.49 RGB), massa bruno-dorata (0.37-0.54, 0.30-0.45, 0.25-0.36),
# margine grigio-azzurro (0.34, 0.38, 0.43). Qui un po' schiariti: la scena è su fondo nero.
parenchima = np.array([0.53, 0.50, 0.50])        # grigio con punta di lavanda
utero = np.array([0.30, 0.40, 0.53])             # bruno-dorato (uova)
ovario = np.array([0.46, 0.46, 0.49])            # grigio
testicoli = np.array([0.63, 0.61, 0.62])         # grigio chiaro (scelta mia)
vitello = np.array([0.31, 0.42, 0.52])           # bruno-dorato chiaro, granuloso
ventose = np.array([0.60, 0.58, 0.59])           # come il lobo chiaro del video (0.62, 0.60, 0.65 RGB)

w_ut = (org_soft * z_utero)[..., None]
w_ov = (org_soft * z_ovario)[..., None]
w_te = (org_soft * z_test)[..., None]
w_vi = (org * z_vit)[..., None]
col = np.broadcast_to(parenchima, bgr.shape).copy()
col = col * (1 - 0.8 * w_ut) + utero * 0.8 * w_ut
col = col * (1 - 0.6 * w_ov) + ovario * 0.6 * w_ov
col = col * (1 - 0.45 * w_te) + testicoli * 0.45 * w_te
col = col * (1 - 0.55 * w_vi) + vitello * 0.55 * w_vi
# ventose: muscolose, viste dal dorso attraverso il corpo come dischi un po' più chiari e rilevati.
# Orale: centro e diametro (circa 0,55 mm) presi dal preparato, dove è ben visibile a u = 0,05.
# Ventrale: nel preparato non si distingue; la metto a un quinto della lunghezza, come nelle
# descrizioni della specie, più piccola dell'orale (diametro 0,4 mm, stima).
PXMM = Lpx / L0
w_s = np.zeros_like(U); bordo_s = np.zeros_like(U)
for u0, R_mm in ((0.05, 0.27), (0.2, 0.2)):
    cx, cy, R = xh - u0 * Lpx, float(np.interp(u0, pu, pm)), R_mm * PXMM
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    w_s = np.maximum(w_s, sm(1.2 * R, 0.4 * R, r))
    bordo_s = np.maximum(bordo_s, np.exp(-((r - 0.85 * R) / (0.2 * R)) ** 2))
w_s = w_s[..., None]
col = col * (1 - 0.3 * w_s) + ventose * 0.3 * w_s
col = np.clip(col * (1 + 0.04 * bordo_s[..., None]), 0, 1)
col = np.clip(col * (1 - 0.18 * det[..., None] * np.clip(w_ut + 0.4 * w_te + w_vi, 0, 1)), 0, 1)
# variazioni lente di tono, come nel tessuto vero
rng = np.random.default_rng(3)
n = cv2.GaussianBlur(rng.normal(0, 1, (H // 8 + 1, Wd // 8 + 1)).astype(np.float32), (0, 0), 2)
n = cv2.resize(n, (Wd, H), interpolation=cv2.INTER_CUBIC)
n = n / (np.abs(n).max() + 1e-6)
col = np.clip(col * (1 + 0.05 * n[..., None]), 0, 1)
# margine sottile: grigio-azzurro (misurato 0.34, 0.38, 0.43 RGB nel video, qui schiarito come il resto)
edge = sm(0.75, 1.0, np.abs(C))[..., None]
col = col * (1 - 0.45 * edge) + np.array([0.54, 0.47, 0.43]) * 0.45 * edge

dens = np.clip(0.15 + 0.85 * np.maximum.reduce([0.8 * org_soft * z_utero, 0.5 * org * z_vit, 0.2 * org_soft * z_test,
                                                0.4 * org_soft * z_ovario, 0.15 * w_s[..., 0]]), 0, 1)
# grana del tegumento (fine) + rilievo degli organi
g = cv2.GaussianBlur(rng.normal(0, 1, (H, Wd)).astype(np.float32), (0, 0), 1.5)
g = g / (np.abs(g).max() + 1e-6)
ril = np.clip(0.5 + 0.35 * org_soft - 0.15 * edge[..., 0] + 0.08 * g + 0.12 * w_s[..., 0] + 0.08 * bordo_s, 0, 1)

cv2.imwrite(os.path.join(D, 'viva_colore.png'), (col * 255).astype(np.uint8))
cv2.imwrite(os.path.join(D, 'viva_densita.png'), (dens * 255).astype(np.uint8))
cv2.imwrite(os.path.join(D, 'viva_rilievo.png'), (ril * 255).astype(np.uint8))
prev = (col * inside[..., None] * 255).astype(np.uint8)
cv2.imwrite(os.path.join(D, '_controllo_viva.png'), cv2.resize(prev, None, fx=0.4, fy=0.4))
print('mappe scritte in', D)
