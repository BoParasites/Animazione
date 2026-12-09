"""Uovo.

Dati: ellissoidale, opercolato, 130–150 × 60–90 µm, emesso non embrionato (CDC DPDx); qui 142 × 80 µm. Il miracidio
si forma in 13–15 giorni a 26 °C; prima della schiusa compare un cuscinetto viscoso sotto l'opercolo e le vescicole
delle cellule vitelline formano vacuoli (Hussein et al. 2010; Schmidt 1998).

Stime mie: spessore del guscio (1,2 µm), diametro dell'opercolo (~30 µm), leggera asimmetria del profilo, numero e
dimensione delle cellule vitelline, posizione della cellula uovo.
"""
import math

import numpy as np

from .. import core, mat
from . import miracidio

LEN = 142.0
WID = 80.0
SHELL = 1.2
OPER_R = 15.0       # raggio dell'apertura dell'opercolo (stima)


def _r(s):
    """Raggio del guscio; s = 0 polo abopercolare, s = 1 polo opercolare (un po' più stretto)."""
    u = 2 * np.asarray(s, dtype=np.float64) - 1
    return (WID / 2) * np.sqrt(np.clip(1 - u * u, 0, 1)) * (1 - 0.045 * u)


def _s_cut():
    sg = np.linspace(0.8, 1.0, 20001)
    i = np.argmin(np.abs(_r(sg) - OPER_R))
    return float(sg[i])


def _ring_points(s, nv):
    phi = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    S, PH = np.meshgrid(s, phi, indexing='ij')
    r = _r(S)
    y = (S - 0.5) * LEN
    return np.stack([r * np.cos(PH), y, r * np.sin(PH)], -1)


def shell_meshes(nv=128):
    sc = _s_cut()
    gap = 0.004
    s_body = core.cos_spacing(140, 0.0, sc)
    body = core.loft_grid(_ring_points(s_body, nv), pole0=True, pole1=False)
    s_cap = np.linspace(sc + gap, 1.0, 24)
    cap = core.loft_grid(_ring_points(s_cap, nv), pole0=False, pole1=True)
    return body, cap, sc


def _solidify(ob, t):
    m = ob.modifiers.new('spessore', 'SOLIDIFY')
    m.thickness = t
    m.offset = -1.0
    m.use_even_offset = True
    m.use_rim = True
    m.use_quality_normals = True
    return m


def build(coll, parent=None, embryonated=False, seed=5, materials=None):
    rng = np.random.default_rng(seed)
    M = materials or make_materials()
    root = core.empty('Uovo embrionato' if embryonated else 'Uovo', coll, parent=parent, size=40)
    (Vb, Fb), (Vc, Fc), sc = shell_meshes()
    shell = core.mesh_object('uovo · guscio', Vb, Fb, coll, parent=root, material=M['guscio'])
    _solidify(shell, SHELL)
    # l'opercolo ruota attorno a una cerniera sul bordo dorsale dell'apertura
    hinge = np.array([0.0, (sc - 0.5) * LEN, OPER_R])
    Vc = Vc - hinge
    cap = core.mesh_object('uovo · opercolo', Vc, Fc, coll, parent=root, material=M['guscio'])
    cap.location = tuple(hinge)
    _solidify(cap, SHELL)

    inner = np.array([WID / 2 - SHELL - 0.6, LEN / 2 - SHELL - 0.6, WID / 2 - SHELL - 0.6])
    if not embryonated:
        # massa delle cellule vitelline: un volume solo, con la trama delle cellule nel materiale
        V, F = core.uv_ellipsoid((0, -1.5, 0), inner * np.array([0.97, 0.96, 0.97]), nu=48, nv=64)
        core.mesh_object('uovo · cellule vitelline', V, F, coll, parent=root, material=M['tuorlo'])
        # cellula uovo (zigote): più chiara, con nucleo
        c = np.array([3.0, 0.22 * LEN, -2.0])
        V, F = core.uv_ellipsoid(c, (10.5, 11.5, 10.0), nu=20, nv=28)
        core.mesh_object('uovo · cellula uovo', V, F, coll, parent=root, material=M['zigote'])
        V, F = core.uv_ellipsoid(c + np.array([1.0, 1.5, 0.5]), (3.6, 3.8, 3.5), nu=12, nv=16)
        core.mesh_object('uovo · nucleo', V, F, coll, parent=root, material=M['nucleo'])
    else:
        # miracidio pronto: un po' più piccolo dell'animale libero, con il cuscinetto viscoso sotto l'opercolo
        mroot = miracidio.build(coll, parent=root, seed=seed + 1)
        mroot.scale = (0.86, 0.86, 0.86)
        mroot.location = (0.0, -4.0, 0.0)
        V, F = core.uv_ellipsoid((0, 0.405 * LEN, 0), (27.0, 9.0, 27.0), nu=16, nv=32)
        core.mesh_object('uovo · cuscinetto viscoso', V, F, coll, parent=root, material=M['cuscinetto'])
        # resti di cellule vitelline al polo opposto
        parts = []
        for _ in range(9):
            p = np.array([rng.uniform(-22, 22), rng.uniform(-62, -50), rng.uniform(-22, 22)])
            q = p / inner
            if np.linalg.norm(q) > 0.88:
                p *= 0.88 / np.linalg.norm(q)
            r = rng.uniform(4.5, 7.5)
            parts.append(core.uv_ellipsoid(p, (r, r * 0.9, r), nu=12, nv=16))
        V, F = core.join_arrays(parts)
        core.mesh_object('uovo · resti vitellini', V, F, coll, parent=root, material=M['tuorlo'])
    return root


def yolk_material():
    """Volume con la trama delle cellule vitelline (bordi più chiari) e i granuli di tuorlo."""
    import bpy
    m = mat.organ('uovo · tuorlo', density=0.028, color=(0.95, 0.86, 0.62), absorption=(0.85, 0.66, 0.36),
                  granules=(1.4, 1.6))
    nt = m.node_tree
    vol = [n for n in nt.nodes if n.bl_idname == 'ShaderNodeVolumePrincipled'][0]
    dens_src = vol.inputs['Density'].links[0].from_socket
    tc = nt.nodes.new('ShaderNodeTexCoord')
    tc.location = (-1300, 300)
    mp = nt.nodes.new('ShaderNodeMapping')
    mp.location = (-1100, 300)
    k = 1.0 / 17.0                       # cellule di ~17 µm
    mp.inputs['Scale'].default_value = (k, k, k)
    nt.links.new(tc.outputs['Object'], mp.inputs['Vector'])
    vo = nt.nodes.new('ShaderNodeTexVoronoi')
    vo.location = (-900, 300)
    vo.feature = 'DISTANCE_TO_EDGE'
    nt.links.new(mp.outputs['Vector'], vo.inputs['Vector'])
    mr = nt.nodes.new('ShaderNodeMapRange')
    mr.location = (-700, 300)
    mr.inputs['From Min'].default_value = 0.0
    mr.inputs['From Max'].default_value = 0.08
    mr.inputs['To Min'].default_value = 0.35
    mr.inputs['To Max'].default_value = 1.0
    nt.links.new(vo.outputs['Distance'], mr.inputs['Value'])
    mul = nt.nodes.new('ShaderNodeMath')
    mul.operation = 'MULTIPLY'
    mul.location = (-150, 0)
    nt.links.new(dens_src, mul.inputs[0])
    nt.links.new(mr.outputs['Result'], mul.inputs[1])
    nt.links.new(mul.outputs['Value'], vol.inputs['Density'])
    return m


def make_materials():
    return {
        'guscio': mat.glassy('uovo · guscio', tint=(0.97, 0.88, 0.62), ior=1.5, roughness=0.12,
                             absorption=(0.85, 0.62, 0.3), density=0.18),
        'tuorlo': yolk_material(),
        'zigote': mat.organ('uovo · zigote', density=0.006, color=(0.95, 0.93, 0.88), absorption=(0.9, 0.88, 0.8)),
        'nucleo': mat.organ('uovo · nucleo', density=0.02, color=(0.9, 0.9, 0.9), absorption=(0.75, 0.72, 0.7)),
        'cuscinetto': mat.organ('uovo · cuscinetto viscoso', density=0.004, color=(0.9, 0.92, 0.95),
                                absorption=(0.95, 0.95, 0.95)),
    }
