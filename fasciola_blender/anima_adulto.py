"""Adulto di Fasciola hepatica da vicino: un'unica ripresa continua, senza stacchi e senza profondità di campo.

La camera parte dal verme intero visto dall'alto di tre quarti, scende al margine laterale e lo guarda quasi di
taglio (lo spessore: lente spessa al centro, lamina sottile al bordo), passa sotto, al ventre, e risale verso la
testa: ventosa ventrale (cupola muscolare con il lume), poro genitale, cono cefalico con la ventosa orale; finisce
sulle spine del tegumento accanto alla ventosa orale, a poche centinaia di µm. Da lì si allontana senza stacchi
fino al verme intero, visto questa volta dal ventre: il punto delle spine scivola piano verso il cono mentre
l'inquadratura si allarga, e alla fine si vedono le due ventose al loro posto sulla foglia.

Il verme resta fermo al centro e respira appena: i margini ondeggiano piano e la sezione si gonfia e si sgonfia di
poco, con le stesse onde per il corpo, le spine e le papille (stesso modificatore). Le luci sono agganciate alla
camera (una principale, una di riempimento, due controluce): l'aspetto non cambia quando la camera gira sotto il
verme. Nessuna sfocatura: tutto quello che si vede è geometria a fuoco.

    python anima_adulto.py [-- --campioni 16 --anteprima 640x360]
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bpy  # noqa: E402
import addon_utils  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

from fb import gn, rig  # noqa: E402
from fb.stadi import adulto_vicino as AV  # noqa: E402

FILE = os.path.join(HERE, 'fasciola_adulto.blend')
FPS = 24
T_VICINO = 26.5      # fine dell'avvicinamento, sulle spine
T_LONTANO = 36.5     # fine dell'allontanamento, sul verme intero
DUR = 37.5           # un secondo fermo in fondo
NF = int(round(DUR * FPS))
RES = (960, 540)
HFOV = math.radians(32.0)
PIX_ANG = 2 * math.tan(HFOV / 2) / RES[0]


def opzioni():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    o = {'campioni': 8, 'anteprima': None, 'spine': True}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--campioni':
            o['campioni'] = int(argv[i + 1])
            i += 1
        elif a == '--anteprima':
            o['anteprima'] = tuple(int(v) for v in argv[i + 1].split('x'))
            i += 1
        elif a == '--senza-spine':
            o['spine'] = False
        i += 1
    return o


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def chiavi(leaf):
    """Pose della camera: (secondi, punto guardato, larghezza dell'inquadratura in µm, direzione dal punto alla
    camera). Il verme ha la testa verso +Y e il dorso verso +Z."""
    y = lambda t: float(leaf.y(t))  # noqa: E731
    w = lambda t: float(leaf.w(t))  # noqa: E731
    vs, os_ = AV.VENTOSE['ventrale'], AV.VENTOSE['orale']
    # punto delle spine: fianco ventrale del cono, poco dietro e di lato alla ventosa orale
    ts, phs = 0.958, 1.5 * math.pi + 0.55
    p_sp, n_sp = leaf.normal(np.array([ts]), np.array([phs]))
    p_sp, n_sp = p_sp[0], n_sp[0]
    tang = unit(np.array([0.0, -1.0, 0.0]) - n_sp * (-n_sp[1]))     # verso la coda, nel piano della pelle
    ex = np.array([1.0, 0.0, 0.0])
    # le spine si guardano da davanti e da sopra: si vedono le facce delle scaglie e i bordi dentellati
    d_sp = unit(0.75 * n_sp + 0.35 * ex - 0.30 * tang)
    d_sp2 = unit(0.82 * n_sp + 0.30 * ex - 0.25 * tang)
    # la camera resta sul lato destro del verme (+X): la testa resta a destra nell'inquadratura
    K = [
        (0.0, (0.0, -300.0, 0.0), 30000.0, unit((0.50, -0.22, 0.84))),
        (4.0, (0.0, 200.0, 0.0), 27500.0, unit((0.66, -0.30, 0.69))),
        # spessore: il margine destro a metà corpo, quasi di taglio
        (8.0, (w(0.5) * 0.75, y(0.5), 0.0), 6000.0, unit((0.97, -0.24, 0.035))),
        # sotto il margine, verso il ventre e la testa
        (11.0, (1300.0, y(0.83), -800.0), 4200.0, unit((0.78, -0.18, -0.60))),
        # ventosa ventrale da sotto e di lato: la cupola, il bordo e il lume
        (14.0, (0.0, y(vs['t']), -800.0), 2700.0, unit((0.62, -0.12, -0.78))),
        # poro genitale e cono con la ventosa orale
        (17.5, (0.0, y(0.92), -500.0), 3000.0, unit((0.55, -0.02, -0.83))),
        (20.5, (40.0, y(os_['t']) - 60.0, -330.0), 1150.0, unit((0.55, 0.08, -0.83))),
        # spine accanto alla ventosa orale
        (24.0, tuple(p_sp), 300.0, d_sp),
        (T_VICINO, tuple(p_sp - 25.0 * tang), 210.0, d_sp2),
    ]
    return K


def chiave_lontana():
    """Posa finale dell'allontanamento: il verme intero dal ventre, di tre quarti, con la testa a destra come
    nell'apertura."""
    return (T_LONTANO, (0.0, -300.0, 0.0), 30000.0, unit((0.50, -0.22, -0.84)))


def percorso(K, lontana=None):
    """Spline cubiche (velocità nulla solo all'inizio e alla fine) per punto guardato, log della larghezza e
    direzione: un solo movimento continuo che non si ferma alle chiavi.

    Dopo l'ultima chiave, se c'è 'lontana', l'allontanamento: il log della larghezza va dalla posa vicina a quella
    lontana con velocità nulla ai due capi (si raccorda senza scatti alla fine dell'avvicinamento, dove la camera
    è ferma). Il punto guardato si sposta in proporzione alla larghezza, così il punto di partenza scivola piano
    nell'inquadratura invece di schizzare via; la direzione gira soprattutto nella seconda parte, quando la camera
    è già lontana. Le pose fino all'ultima chiave restano quelle di prima."""
    ts = np.array([k[0] for k in K])
    tg = np.array([k[1] for k in K])
    lw = np.log(np.array([k[2] for k in K]))
    dr = np.array([k[3] for k in K])
    s_tg = CubicSpline(ts, tg, bc_type='clamped')
    s_lw = CubicSpline(ts, lw, bc_type='clamped')
    s_dr = CubicSpline(ts, dr, bc_type='clamped')

    def vicina(t):
        t = min(max(t, ts[0]), ts[-1])
        return s_tg(t), math.exp(float(s_lw(t))), unit(s_dr(t))

    def posa(t):
        if lontana is not None and t > ts[-1]:
            t1, tg1, W1, d1 = lontana
            tg0, W0, d0 = vicina(ts[-1])
            s = min((t - ts[-1]) / (t1 - ts[-1]), 1.0)
            S = s * s * (3 - 2 * s)
            W = math.exp(math.log(W0) + (math.log(W1) - math.log(W0)) * S)
            g = (W - W0) / (W1 - W0)
            target = tg0 + (np.asarray(tg1) - tg0) * g
            u = min(max((s - 0.15) / 0.85, 0.0), 1.0)
            h = u * u * (3 - 2 * u)
            d = unit(d0 + (np.asarray(d1) - d0) * h)
        else:
            target, W, d = vicina(t)
        dist = (W / 2) / math.tan(HFOV / 2)
        return target, W, d, dist
    return posa


def luci(coll, cam):
    """Soli figli della camera. 'da' è la direzione da cui arriva la luce, in coordinate della camera (x a destra,
    y in alto, z verso chi guarda)."""
    out = []
    for nome, da, energia, ango in (('luce principale', (-0.55, 0.62, 0.56), 3.2, 8.0),
                                    ('luce di riempimento', (0.85, -0.15, 0.5), 1.3, 20.0),
                                    ('controluce alta', (0.25, 0.6, -0.76), 2.0, 6.0),
                                    ('controluce bassa', (-0.45, -0.5, -0.74), 1.4, 10.0)):
        Ld = bpy.data.lights.new(nome, 'SUN')
        Ld.energy = energia
        Ld.angle = math.radians(ango)
        Ld.color = (1.0, 0.97, 0.92)
        ob = bpy.data.objects.new(nome, Ld)
        coll.objects.link(ob)
        ob.parent = cam
        ob.rotation_euler = Vector(da).normalized().to_track_quat('Z', 'Y').to_euler()
        ob.visible_camera = False
        out.append(ob)
    return out


def mondo_nero_con_ambiente(sc, ambiente=0.035):
    """Fondo nero per la camera; per gli altri raggi un ambiente grigio debolissimo, che toglie il nero pieno
    dentro le coppe senza cambiare il fondo."""
    rig.black_world(sc)
    w = sc.world
    nt = w.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputWorld')
    lp = nt.nodes.new('ShaderNodeLightPath')
    b0 = nt.nodes.new('ShaderNodeBackground')
    b0.inputs['Color'].default_value = (0, 0, 0, 1)
    b1 = nt.nodes.new('ShaderNodeBackground')
    b1.inputs['Color'].default_value = (0.9, 0.92, 1.0, 1)
    b1.inputs['Strength'].default_value = ambiente
    mx = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(lp.outputs['Is Camera Ray'], mx.inputs['Fac'])
    nt.links.new(b1.outputs['Background'], mx.inputs[1])
    nt.links.new(b0.outputs['Background'], mx.inputs[2])
    nt.links.new(mx.outputs['Shader'], out.inputs['Surface'])


def costruisci(o):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable('cycles', default_set=True)
    prefs = bpy.context.preferences
    prefs.filepaths.save_version = 0
    sc = bpy.context.scene
    sc.name = 'Adulto di Fasciola hepatica'
    bpy.ops.wm.save_as_mainfile(filepath=FILE)
    rig.render_settings(sc, samples=o['campioni'], res=RES)
    cy = sc.cycles
    cy.max_bounces = 8
    cy.diffuse_bounces = 2
    cy.glossy_bounces = 3
    cy.transmission_bounces = 4
    cy.transparent_max_bounces = 8
    cy.caustics_refractive = False
    sc.render.use_persistent_data = True
    mondo_nero_con_ambiente(sc)
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, NF
    sc.render.image_settings.file_format = 'PNG'
    sc.render.filepath = '//fotogrammi_adulto/a_'

    coll = bpy.data.collections.new('Adulto')
    sc.collection.children.link(coll)
    root, leaf, corpo, pcs = AV.build(coll, pix_ang=PIX_ANG, spine=o['spine'])

    # respiro: margini che ondeggiano e sezione che si gonfia appena; stesse onde per corpo, spine e papille
    defo = []
    for ob in [corpo] + pcs:
        defo.append(gn.add_deform(ob, first=True, **{
            'Peristalsi': 0.012, 'Passo': 9000.0, 'Increspatura': 0.004 * AV.L, 'Onde': 7.0,
            'Centro': float(leaf.y(0.45)), 'Semilarghezza': float(leaf.w(0.6))}))
    for f in (1, NF):
        t = (f - 1) / FPS
        for mo in defo:
            gn.set_input(mo, 'Fase increspatura', 2 * math.pi * t / 6.5)
            gn.set_input(mo, 'Fase peristalsi', 2 * math.pi * t / 8.0)
            for nome in ('Fase increspatura', 'Fase peristalsi'):
                ident = gn.socket_id(mo.node_group, nome)
                props = getattr(mo, 'properties', None)
                if props is not None and hasattr(props, 'inputs'):       # Blender 5.x
                    getattr(props.inputs, ident).keyframe_insert('value', frame=f)
                else:
                    mo.id_data.keyframe_insert('modifiers["%s"]["%s"]' % (mo.name, ident), frame=f)

    # camera
    rc = bpy.data.collections.new('Camera e luci')
    sc.collection.children.link(rc)
    cd = bpy.data.cameras.new('camera')
    cd.sensor_fit = 'HORIZONTAL'
    cd.sensor_width = 36.0
    cd.lens = 18.0 / math.tan(HFOV / 2)
    cd.dof.use_dof = False
    cam = bpy.data.objects.new('camera', cd)
    rc.objects.link(cam)
    sc.camera = cam
    luci(rc, cam)
    posa = percorso(chiavi(leaf), chiave_lontana())
    for f in range(1, NF + 1):
        t = (f - 1) / FPS
        target, W, d, dist = posa(t)
        loc = Vector(target + d * dist)
        fwd = -Vector(d)
        rot = fwd.to_track_quat('-Z', 'Y')
        # su della camera: il +Z del mondo proiettato (to_track_quat lo fa già con 'Y' come asse alto)
        cam.location = loc
        cam.rotation_mode = 'QUATERNION'
        cam.rotation_quaternion = rot
        cam.keyframe_insert('location', frame=f)
        cam.keyframe_insert('rotation_quaternion', frame=f)
        cd.clip_start = dist * 0.02
        cd.clip_end = dist * 6.0 + 30000.0
        cd.keyframe_insert('clip_start', frame=f)
        cd.keyframe_insert('clip_end', frame=f)
    for ad in (cam.animation_data, cd.animation_data):
        if ad and ad.action:
            for fc in _fcurves(ad.action):
                for kp in fc.keyframe_points:
                    kp.interpolation = 'LINEAR'
    # le fasi del respiro crescono in modo uniforme (anche le chiavi messe dentro i modificatori)
    for act in bpy.data.actions:
        if act in (getattr(cam.animation_data, 'action', None), getattr(cd.animation_data, 'action', None)):
            continue
        for fc in _fcurves(act):
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
            fc.extrapolation = 'LINEAR'

    sc.frame_set(1)
    if o['anteprima']:
        sc.render.resolution_x, sc.render.resolution_y = o['anteprima']
    bpy.ops.wm.save_as_mainfile(filepath=FILE, compress=True, relative_remap=True)
    print('salvato', FILE, '%.1f MB' % (os.path.getsize(FILE) / 1e6))
    return sc


def _fcurves(action):
    """F-curve di un'azione (Blender 5: dentro strati e canali; prima: action.fcurves)."""
    fcs = getattr(action, 'fcurves', None)
    if fcs is not None:
        return list(fcs)
    out = []
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                out.extend(bag.fcurves)
    return out


if __name__ == '__main__':
    costruisci(opzioni())
