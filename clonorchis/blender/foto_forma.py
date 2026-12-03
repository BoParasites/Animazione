"""Forma del corpo ricavata dalla foto (foto/profilo.json, scritto da foto_profilo.py), in mm.

semilarg(u), mediana(u): contorno del verme fotografato scalato alla lunghezza L0;
uv(u, c): coordinate nella texture della foto (e nelle mappe derivate, stesso spazio pixel).
"""
import os, json, math
from forma import L0

HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(HERE, 'foto', 'profilo.json')))
Wi, Hi = P['larghezza_px'], P['altezza_px']
xh, Lpx = P['x_testa'], P['lunghezza_px']
pu, pm, ph = P['u'], P['mediana'], P['semilarghezza']
ref = sum(pm) / len(pm)
MM = L0 / Lpx


def _interp(u, arr):
    f = min(max(u * len(pu) - 0.5, 0.0), len(pu) - 1.0)
    i = min(int(f), len(pu) - 2)
    a = f - i
    return arr[i] * (1 - a) + arr[i + 1] * a


# estremità: nel profilo della foto la punta è a V e asimmetrica (e il profilo levigato non arriva a
# zero). Entro RA (testa) e RC (coda) il contorno diventa un'ellisse con la larghezza e la linea
# mediana che la foto ha a quella distanza: punte arrotondate e simmetriche.
RA, RC = 0.028, 0.04


def _calotta(d, r):
    if d >= r:
        return 1.0
    e = 1.0 - d / r
    return math.sqrt(max(1.0 - e * e, 0.0))


def _uc(u):
    return min(max(u, RA), 1.0 - RC)


def _hw_px(u):
    return max(_interp(_uc(u), ph) * _calotta(u, RA) * _calotta(1.0 - u, RC), 0.3)


def _mid_px(u):
    return _interp(_uc(u), pm)


def semilarg(u):
    return _hw_px(u) * MM


def mediana(u):
    return -(_mid_px(u) - ref) * MM


def uv(u, c):
    # stessa forma (in px) della mesh: la foto resta in scala 1:1, l'alfa della foto fa il contorno
    col = xh - u * Lpx
    row = _mid_px(u) - c * _hw_px(u)
    return ((col + 0.5) / Wi, 1.0 - (row + 0.5) / Hi)
