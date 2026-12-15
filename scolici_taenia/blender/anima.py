"""
Animazione in Blender (Cycles): legge camera e posa degli scolici esportate da regia.js
e calcola i fotogrammi in PNG. I testi si sovrappongono dopo, con ffmpeg (vedi monta.sh).

  python anima.py --dati regia.json --out fotogrammi/ --stile foto --campioni 24 --sfondo mesh/fondale.exr [--da 0 --a 1290 --passo 1]
"""
import os, sys, json, math, time, argparse
import numpy as np
import bpy
from mathutils import Matrix, Vector, Quaternion

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scena

C = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))   # three.js (y su) -> Blender (z su)
C3 = C.to_3x3()
# direzione del "rivelatore" rispetto alla camera (destra, su, indietro), come nella pagina
DIR_RIV = Vector((-0.45, 0.75, 0.55)).normalized()


def m_three(a):
    """matrice 4x4 di three.js (array in ordine di colonna) -> Matrix"""
    return Matrix([[a[c * 4 + r] for c in range(4)] for r in range(4)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dati', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--da', type=int, default=0)
    ap.add_argument('--a', type=int, default=None)
    ap.add_argument('--passo', type=int, default=1)
    ap.add_argument('--campioni', type=int, default=16)
    ap.add_argument('--solo', default=None, help='elenco di fotogrammi separati da virgole')
    ap.add_argument('--riprendi', action='store_true', help='salta i fotogrammi già calcolati')
    ap.add_argument('--stile', default='sem', choices=['sem', 'foto'])
    ap.add_argument('--fstop', type=float, default=0.0, help='resa foto: profondità di campo (0 = tutto a fuoco)')
    ap.add_argument('--sfondo', default=None, help='resa foto: immagine EXR del fondale (strobilo.py), per esempio mesh/fondale.exr')
    a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:])

    dati = json.load(open(a.dati))
    F = dati['frames']
    sc = scena.prepara(a.campioni, a.stile)
    sc.render.use_persistent_data = True
    sc.cycles.use_adaptive_sampling = True
    if a.stile == 'sem':
        sc.cycles.max_bounces = 0          # solo luce diretta: il resto lo fa l'emissione dello shader
        sc.cycles.adaptive_threshold = 0.02
        # niente denoiser (costa più del rendering stesso): il poco rumore che resta cambia a ogni
        # fotogramma e somiglia al rumore di scansione del SEM
        sc.cycles.use_denoising = False
        sc.cycles.use_animated_seed = True
    else:
        # resa fotografica: pochi campioni e denoiser (il rumore qui non è voluto)
        sc.cycles.adaptive_threshold = 0.03

    perni, mats = {}, {}
    for k, s in enumerate(F[0]['sp']):
        # distanziati durante la cottura dell'occlusione, così non si fanno ombra a vicenda
        piv = scena.carica_specie(s['key'], sc, posizione=(6.0 * k, 0, 0), ao_cotta=True, stile=a.stile)
        perni[s['key']] = piv
        mats[s['key']] = [m for o in piv.children for m in o.data.materials]
    mat_fondo = None
    if a.sfondo:
        _, mat_fondo = scena.fondale(sc, a.sfondo)
        # il fondale compare con il primo scolice e sparisce con l'ultimo, senza calare nei cambi
        vis = [max(s['fade'] for s in fr['sp']) for fr in F]
        da_inizio = np.maximum.accumulate(vis)
        da_fine = np.maximum.accumulate(vis[::-1])[::-1]
        vis_fondo = np.minimum(np.minimum(da_inizio, da_fine), 1.0)
    cam = scena.camera(sc, (0, -5, 0), (0, 0, 0))
    cam.data.sensor_fit = 'VERTICAL'
    luce = bpy.data.objects['rivelatore']
    if a.fstop > 0:
        cam.data.dof.use_dof = True
        cam.data.dof.aperture_fstop = a.fstop

    os.makedirs(a.out, exist_ok=True)
    idx = [int(x) for x in a.solo.split(',')] if a.solo else list(range(a.da, a.a if a.a is not None else len(F), a.passo))
    t_tot = time.time()
    for n, i in enumerate(idx):
        fr = F[i]
        for s in fr['sp']:
            piv = perni[s['key']]
            piv.matrix_world = C @ m_three(s['m']) @ C.inverted()
            vis = s['fade'] > 0.002
            for o in piv.children:
                o.hide_render = not vis
            for m in mats[s['key']]:
                m.node_tree.nodes['visibile'].outputs[0].default_value = min(1.0, s['fade'])
        if mat_fondo is not None:
            mat_fondo.node_tree.nodes['visibile'].outputs[0].default_value = float(vis_fondo[i])
        p = Vector(fr['cam']['pos']); q = fr['cam']['quat']          # three: x, y, z, w
        R = C3 @ Quaternion((q[3], q[0], q[1], q[2])).to_matrix()
        cam.matrix_world = Matrix.Translation(C3 @ p) @ R.to_4x4()
        cam.data.angle_y = math.radians(fr['cam']['fov'])
        # il rivelatore segue la camera (come nel microscopio: è fisso rispetto alla colonna)
        pos_l = C3 @ p + R @ (DIR_RIV * 9.0)
        avanti = C3 @ p + R @ Vector((0, 0, -6.0))
        luce.location = pos_l
        luce.rotation_euler = (avanti - pos_l).to_track_quat('-Z', 'Y').to_euler()
        if a.stile == 'foto':
            # luci e messa a fuoco sul baricentro delle specie visibili
            pesi = [(min(1.0, s['fade']), perni[s['key']].matrix_world.translation.copy())
                    for s in fr['sp'] if s['fade'] > 0.002]
            if pesi:
                tot = sum(w for w, _ in pesi)
                bers = sum((t * w for w, t in pesi), Vector()) / tot
            else:
                bers = avanti
            scena.piazza_luci_foto(C3 @ p, R, bers)
            cam.data.dof.focus_distance = max(0.1, -(R.inverted() @ (bers - C3 @ p)).z)
        sc.render.filepath = os.path.join(a.out, f'f{i:04d}.png')
        if a.riprendi and os.path.exists(sc.render.filepath):
            continue
        sc.frame_set(i)        # cambia il seme del rumore
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f'fotogramma {i} ({n + 1}/{len(idx)}) {time.time() - t0:.1f} s', flush=True)
    print(f'totale {time.time() - t_tot:.0f} s')


if __name__ == '__main__':
    main()
