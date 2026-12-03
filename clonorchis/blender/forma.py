"""Forma a riposo di Clonorchis sinensis condivisa da texture e scena (unità: mm).

u = 0 estremità anteriore (ventosa orale), u = 1 estremità posteriore.
"""
import math

L0 = 15.0      # lunghezza a riposo
W = 1.85       # semilarghezza massima
T = 0.30       # semispessore massimo


def clamp(x, a, b):
    return a if x < a else b if x > b else x


def smooth(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def prof_w(u):
    """Semilarghezza normalizzata: avantcorpo che si restringe con punta smussata,
    corpo largo tra 0,5 e 0,65, coda larga che si chiude arrotondata (come nel preparato)."""
    u = clamp(u, 0.0, 1.0)
    a = 0.28 + 0.72 * math.sin(math.pi / 2 * clamp(u / 0.52, 0.0, 1.0)) ** 1.3
    tp = 1 - 0.15 * smooth(0.62, 1.0, u) ** 1.5
    e = 1 - clamp((1 - u) / 0.107, 0.0, 1.0)
    r = math.sqrt(max(1 - e * e, 0.0))
    # punta anteriore: chiusura arrotondata sugli ultimi ~0,5 mm (smussata, non a punta)
    ea = 1 - clamp(u / 0.035, 0.0, 1.0)
    ra = math.sqrt(max(1 - ea * ea, 0.0))
    return max(a * tp * r * ra, 0.0)


def prof_t(u):
    """Semispessore normalizzato lungo il corpo."""
    u = clamp(u, 0.0, 1.0)
    t = 0.5 + 0.5 * smooth(0.03, 0.42, u) * (1 - 0.4 * smooth(0.72, 1.0, u))
    t += 0.12 * math.exp(-((u - 0.03) / 0.03) ** 2)      # ventosa orale appena rilevata
    t += 0.10 * math.exp(-((u - 0.2) / 0.02) ** 2)       # acetabolo
    e = 1 - clamp((1 - u) / 0.107, 0.0, 1.0)
    ea = 1 - clamp(u / 0.035, 0.0, 1.0)
    return t * max(math.sqrt(max(1 - e * e, 0.0)), 0.0) * math.sqrt(max(1 - ea * ea, 0.0))
