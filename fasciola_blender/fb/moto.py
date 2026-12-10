"""Movimenti non periodici: rumore liscio e fase che integra una frequenza variabile (usati dalle clip degli
stadi e dal film)."""
import math


def rumore(seme, periodo):
    """Rumore liscio in [-1, 1] circa (valori a caso ogni `periodo` secondi, raccordati con Catmull-Rom): i
    movimenti degli animali veri non sono periodici, cambiano di ampiezza e di ritmo."""
    import random
    g = random.Random(seme)
    v = [g.uniform(-1.0, 1.0) for _ in range(256)]

    def f(t):
        x = t / periodo + 7.0
        i = int(math.floor(x))
        u = x - i
        p0, p1, p2, p3 = (v[(i + k) % 256] for k in (-1, 0, 1, 2))
        return 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u +
                      (3 * p1 - p0 - 3 * p2 + p3) * u ** 3)
    return f


def integrale(f, D, passo=1.0 / 240):
    """Primitiva numerica di f su [0, D + 1] (per una frequenza che varia: la fase è l'integrale)."""
    n = int((D + 1.0) / passo) + 2
    acc = [0.0]
    for i in range(1, n):
        a, b = (i - 1) * passo, i * passo
        acc.append(acc[-1] + 0.5 * (f(a) + f(b)) * passo)

    def F(t):
        x = min(max(t / passo, 0.0), n - 1.001)
        i = int(x)
        return acc[i] + (acc[i + 1] - acc[i]) * (x - i)
    return F
