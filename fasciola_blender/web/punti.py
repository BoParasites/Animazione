"""Punti d'interesse per la pagina (µm, coordinate del modello): posizione sulla superficie e normale uscente."""
import json
import os
import sys

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(QUI))
import numpy as np  # noqa: E402
from fb.stadi import adulto_vicino as AV  # noqa: E402

leaf = AV.make_leaf(3)
PV = AV.PHI_V
dove = {
    'orale': (AV.VENTOSE['orale']['t'], PV),
    'ventrale': (AV.VENTOSE['ventrale']['t'], PV),
    'poro': (AV.VENTOSE['poro']['t'], PV),
    'cono': (0.95, 0.5 * np.pi),
    'spine': (0.82, PV + 0.35),
    'margine': (0.45, 0.05),
}
out = {}
for k, (t, ph) in dove.items():
    p, n = leaf.normal(np.array([t]), np.array([ph]))
    out[k] = {'p': [float(x) for x in p[0]], 'n': [float(x) for x in n[0]]}
json.dump(out, open(sys.argv[1], 'w'), indent=1)
print(out)
