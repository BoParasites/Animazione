"""Griglie costruite una volta e salvate su disco (out_fasciola3d/cache)."""
import json
import os

import numpy as np

from .vr import Grid

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'out_fasciola3d', 'cache')


def grid(name, build):
    os.makedirs(ROOT, exist_ok=True)
    f = os.path.join(ROOT, name + '.npy')
    m = os.path.join(ROOT, name + '.json')
    if os.path.exists(f) and os.path.exists(m):
        meta = json.load(open(m))
        g = Grid(np.load(f, mmap_mode=None), meta['h'], np.array(meta['origin']))
        for k, v in meta.get('extra', {}).items():
            setattr(g, k, {kk: np.array(vv) for kk, vv in v.items()} if isinstance(v, dict) else np.array(v))
        return g
    g = build()
    extra = {}
    for k in ('anat', 'plug'):
        if hasattr(g, k):
            v = getattr(g, k)
            extra[k] = {kk: np.asarray(vv).tolist() for kk, vv in v.items()} if isinstance(v, dict) else np.asarray(v).tolist()
    tmp = f + '.tmp.npy'
    np.save(tmp, g.data)
    os.replace(tmp, f)
    json.dump(dict(h=g.h, origin=list(map(float, g.origin)), extra=extra), open(m, 'w'))
    return g


def obj(name, build):
    """Oggetti Python qualsiasi (es. il miracidio con le sue placche): pickle."""
    import pickle
    os.makedirs(ROOT, exist_ok=True)
    f = os.path.join(ROOT, name + '.pkl')
    if os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    o = build()
    tmp = f + '.tmp'
    pickle.dump(o, open(tmp, 'wb'), protocol=4)
    os.replace(tmp, f)
    return o
