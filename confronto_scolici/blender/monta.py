"""Compone i fotogrammi finali dagli strati della regia (dissolvenze passando dal nero).

Uso:  python monta.py [--out out]   ->  out/fotogrammi/, poi
      python denoise_temporale.py out/fotogrammi out/fotogrammi_dn
      ffmpeg ... (vedi README)
"""
import argparse
import os
import sys
import types

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# scena.py importa bpy al caricamento: qui servono solo i tempi della regia
for m in ('bpy', 'addon_utils'):
    sys.modules.setdefault(m, types.ModuleType(m))
import scena as SC  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'out'))
    a = ap.parse_args()
    base = os.path.join(a.out, 'strati')
    fdir = os.path.join(a.out, 'fotogrammi')
    os.makedirs(fdir, exist_ok=True)
    cache = {}
    nero = cv2.imread(os.path.join(base, 'fermo.png'), cv2.IMREAD_UNCHANGED)
    if nero is None:
        sys.exit('manca fermo.png')
    nero = np.zeros(nero.shape[:2] + (3,), np.float32)
    for f in range(SC.N_FOTOGRAMMI):
        acc = nero.copy()
        for nome, w in SC.strati(f):
            p = os.path.join(base, 'fermo.png') if nome == 'fermo' else os.path.join(base, nome, f'{f:04d}.png')
            if p not in cache:
                im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
                if im is None:
                    sys.exit(f'manca {p}')
                cache = {k: v for k, v in cache.items() if k.endswith('fermo.png')}
                cache[p] = im[..., :3].astype(np.float32)
            acc += cache[p] * w
        cv2.imwrite(os.path.join(fdir, f'{f:04d}.png'), np.clip(acc + 0.5, 0, 65535).astype(np.uint16))
    print(f'{SC.N_FOTOGRAMMI} fotogrammi in {fdir}')


if __name__ == '__main__':
    main()
