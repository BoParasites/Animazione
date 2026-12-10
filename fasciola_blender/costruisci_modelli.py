"""Costruisce i modelli 3D degli stadi di Fasciola hepatica: un file .blend per stadio in modelli/ e
un'anteprima PNG per stadio in anteprime/.

Uso (con Blender 4.2 o successivo; provato con il modulo bpy 5.3):
    blender -b -P costruisci_modelli.py -- [--solo uovo,cercaria] [--campioni 48] [--senza-anteprime]
oppure, con il modulo bpy installato in Python:
    python costruisci_modelli.py -- [opzioni]

Unità: 1 unità di Blender = 1 µm (la scena mostra le lunghezze in µm). Asse +Y = davanti, +Z = dorso.
"""
import math
import os
import sys
import time

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, QUI)

import bpy  # noqa: E402
import addon_utils  # noqa: E402
from mathutils import Vector  # noqa: E402

from fb import controlli, core, rig  # noqa: E402
from fb.stadi import (uovo, miracidio, sporocisti, redia, cercaria, metacercaria, giovane,  # noqa: E402
                      adulto)

# nome del file, titolo della scena, modulo, argomenti di build, inquadratura (azimut, elevazione in radianti;
# ingombro in µm e centro; None = dal riquadro dell'oggetto)
STADI = [
    ('01_uovo', 'Uovo', uovo, {}, (-0.9, 0.55, None, None)),
    ('02_uovo_embrionato', 'Uovo embrionato', uovo, {'embryonated': True}, (-0.9, 0.55, None, None)),
    ('03_miracidio', 'Miracidio', miracidio, {}, (-0.9, 0.45, None, None)),
    ('04_sporocisti', 'Sporocisti', sporocisti, {}, (0.0, 1.2, 360.0, None)),
    ('05_redia', 'Redia', redia, {}, (0.0, 1.2, 2100.0, None)),
    ('06_cercaria', 'Cercaria', cercaria, {}, (-0.6, 1.1, 1250.0, (0.0, -330.0, 0.0))),
    ('07_metacercaria', 'Metacercaria', metacercaria, {}, (-0.6, 0.9, 400.0, None)),
    ('08_giovane', 'Giovane (NEJ)', giovane, {}, (0.0, 1.2, None, None)),
    ('09_adulto', 'Adulto', adulto, {}, (0.0, 1.3, 26000.0, None)),
]


def opzioni():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    o = {'solo': None, 'campioni': 48, 'anteprime': True, 'res': (1280, 720)}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--solo':
            o['solo'] = set(argv[i + 1].split(','))
            i += 1
        elif a == '--campioni':
            o['campioni'] = int(argv[i + 1])
            i += 1
        elif a == '--senza-anteprime':
            o['anteprime'] = False
        elif a == '--res':
            w, h = argv[i + 1].split('x')
            o['res'] = (int(w), int(h))
            i += 1
        i += 1
    return o


def riquadro(objs):
    """Riquadro (min, max) in coordinate del mondo degli oggetti valutati (modificatori compresi)."""
    dg = bpy.context.evaluated_depsgraph_get()
    lo = Vector((1e30, 1e30, 1e30))
    hi = -lo
    for ob in objs:
        if ob.type not in {'MESH', 'CURVES', 'POINTCLOUD', 'VOLUME'} or ob.hide_render:
            continue                      # le forme nascoste da istanziare stanno fuori scena
        ev = ob.evaluated_get(dg)
        for c in ev.bound_box:
            p = ev.matrix_world @ Vector(c)
            lo = Vector(map(min, lo, p))
            hi = Vector(map(max, hi, p))
    return lo, hi


def sistema_viste(size):
    """Le viste 3D del file si aprono con limiti di ritaglio adatti a oggetti misurati in µm."""
    for scr in bpy.data.screens:
        for area in scr.areas:
            if area.type != 'VIEW_3D':
                continue
            for sp in area.spaces:
                if sp.type == 'VIEW_3D':
                    sp.clip_start = max(0.01, size * 1e-4)
                    sp.clip_end = size * 200.0
                    if sp.region_3d is not None:
                        sp.region_3d.view_distance = size * 2.0
                        sp.region_3d.view_location = (0.0, 0.0, 0.0)


def costruisci(nome, titolo, modulo, kw, inquadra, o):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable('cycles', default_set=True)
    bpy.context.preferences.filepaths.save_version = 0      # niente copie .blend1
    bpy.context.scene.name = titolo
    coll = bpy.data.collections.new(titolo + ' · modello')
    bpy.context.scene.collection.children.link(coll)
    t0 = time.time()
    modulo.build(coll, **kw)
    core.alleggerisci(coll.all_objects)
    t_build = time.time() - t0
    bpy.context.view_layer.update()
    az, el, size, target = inquadra
    lo, hi = riquadro(coll.all_objects)
    if target is None:
        target = tuple((lo + hi) * 0.5)
    if size is None:
        size = max(hi.x - lo.x, hi.y - lo.y, hi.z - lo.z) * 1.08
    luci = getattr(modulo, 'LUCI', {})          # stadi opachi (adulto): più luce dall'alto, meno controluce
    sc, cam = rig.stage_scene(titolo, size, target=target, azimuth=az, elevation=el, samples=o['campioni'],
                              res=o['res'], **luci)
    sc.cycles.volume_bounces = 4
    sistema_viste(size)
    controlli.prepara_tutti()        # dissolvenza e densità dal colore dell'oggetto (vedi fb/controlli.py)
    os.makedirs(os.path.join(QUI, 'modelli'), exist_ok=True)
    path = os.path.join(QUI, 'modelli', nome + '.blend')
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
    mb = os.path.getsize(path) / 1e6
    msg = '%-20s costruito in %5.1f s, file %6.1f MB' % (nome, t_build, mb)
    if o['anteprime']:
        os.makedirs(os.path.join(QUI, 'anteprime'), exist_ok=True)
        sc.render.filepath = os.path.join(QUI, 'anteprime', nome + '.png')
        t0 = time.time()
        bpy.ops.render.render(write_still=True, scene=sc.name)
        msg += ', anteprima in %5.1f s' % (time.time() - t0)
    print(msg, flush=True)


def main():
    o = opzioni()
    scelti = [st for st in STADI if not o['solo'] or any(s in st[0] for s in o['solo'])]
    if len(scelti) == 1:
        costruisci(*scelti[0], o)
        return
    # uno stadio per processo: Blender non restituisce tutta la memoria fra uno stadio e l'altro
    import subprocess
    if bpy.app.binary_path and os.path.basename(bpy.app.binary_path).lower().startswith('blender'):
        cmd0 = [bpy.app.binary_path, '-b', '--factory-startup', '-P', os.path.abspath(__file__), '--']
    else:
        cmd0 = [sys.executable, os.path.abspath(__file__), '--']
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    resto = []
    i = 0
    while i < len(argv):
        if argv[i] == '--solo':
            i += 2
            continue
        resto.append(argv[i])
        i += 1
    for st in scelti:
        subprocess.run(cmd0 + ['--solo', st[0]] + resto, check=True)


if __name__ == '__main__':
    main()
