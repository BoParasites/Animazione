"""Cercaria (gimnocefala) che nuota.

Dal video di riferimento (Bennett & Barlow 2021, Ridgeway Research, 2:17–2:25), dove la cercaria nuota sotto il
microscopio: il corpo è un disco bruno, opaco e granuloso, appena più lungo che largo (misurato 103 × 94 px nel
fotogramma 2:17,5), visto di taglio è sottile e un po' incurvato a coppa (111 × 44 px a 2:24,5); al centro c'è
una zona più chiara ad anello attorno alla ventosa ventrale; la coda è lunga, spessa alla base (circa 0,3 volte
la larghezza del corpo), rosata e traslucida, con una striscia chiara lungo l'asse, e batte in onde a S ampie
(circa un'onda intera lungo la coda). La coda misurata sul fotogramma 2:17,5 è lunga almeno 3,5 volte il corpo,
ma la punta è sfocata e incerta: uso 3,5 volte.

Dati dalle fonti (nel README): il corpo è pieno di ghiandole cistogene granulose che producono la parete della
cisti, per questo da vivo appare scuro e opaco (Køie et al. 1977); la coda batte nel piano laterale, ha due creste
laterali basse che fanno da bordo d'attacco e una fila di 32 papille sensoriali sulla linea medio-ventrale
(Bennett 2001).

Stime mie: corpo 280 µm (il video indica 250–350 µm), larghezza 250 µm, spessore 80 µm; coda 980 µm, larga
~92 µm alla base; incurvatura a coppa; colori e grana del corpo.

La coda si piega con il gruppo di nodi "Flessione a onda" (modificatore "onda"): per farla battere si dà una
Velocità in rad/s (2π · frequenza), che fa correre l'onda col tempo della scena, oppure si anima la Fase.
"""
import numpy as np

from .. import core, gn, mat
from .verme import Leaf

APERTURA = 0.045   # raggio dell'apertura / dimensione dell'oggetto: profondità di campo (vedi anima_stadi.fuoco)

L = 280.0
TAIL = 3.5 * L                    # 980 µm
TAIL_BASE = -L / 2 + 8.0          # la coda entra di 8 µm nel corpo
TAIL_R = 46.0                     # raggio alla base: 0,37 volte la larghezza del corpo
LUCI = {"back": 3.0, "front": 2.5}   # corpo opaco: serve luce dal davanti; la coda resta in controluce
T_VS = 0.47                       # ventosa ventrale
CUP_X = 0.0016                    # incurvatura a coppa (µm⁻¹): i margini laterali scendono verso il ventre
CUP_Y = 0.0004


def make_leaf():
    leaf = Leaf(L,
                halfwidth=[(0, 0.0), (0.01, 0.12), (0.05, 0.25), (0.12, 0.34), (0.25, 0.41), (0.42, 0.445),
                           (0.55, 0.445), (0.7, 0.425), (0.82, 0.38), (0.91, 0.3), (0.96, 0.21), (0.99, 0.11),
                           (1.0, 0.0)],
                thickness=[(0, 0.0), (0.01, 0.08), (0.06, 0.17), (0.2, 0.25), (0.5, 0.285), (0.8, 0.26),
                           (0.95, 0.17), (0.99, 0.08), (1.0, 0.0)],
                dorsal=0.56, edge_exp=1.0)
    leaf.add_sucker(0.925, 0.0, 26.0, 8.0, 4.0)       # ventosa orale
    leaf.add_sucker(T_VS, 0.0, 34.0, 11.0, 7.0)       # ventosa ventrale
    return leaf


def coppa(V):
    """Incurva il corpo a coppa (ventre concavo): z diminuisce col quadrato della distanza dal centro."""
    V = V.copy()
    V[:, 2] -= CUP_X * V[:, 0] ** 2 + CUP_Y * V[:, 1] ** 2
    return V


def tail_radius(s):
    """s = 0 alla base (attacco al corpo), 1 in punta: spessa per metà della lunghezza, poi si assottiglia."""
    s = np.asarray(s, dtype=np.float64)
    r = TAIL_R * (1 - 0.8 * s ** 2.0)
    r = r * np.sqrt(np.clip((1 - s) / 0.015, 0, 1))                 # punta arrotondata
    r = r * (1 - 0.15 * np.exp(-((s - 0.02) / 0.016) ** 2))          # strozzatura all'attacco
    return np.clip(r, 0.0, None)


def tail_mesh(nu=300, nv=48, scale=1.0, ridge_h=0.32):
    """Coda dritta lungo -Y (la piega la dà il modificatore): sezione appena schiacciata con due creste laterali.
    scale < 1 dà il fascio muscolare assiale, dentro la coda, senza creste."""
    s = core.cos_spacing(nu)                           # 0 attacco, 1 punta
    phi = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    S, PH = np.meshgrid(s, phi, indexing='ij')
    r = tail_radius(S) * scale
    r = r * (0.35 + 0.65 * np.sqrt(np.clip(S / 0.012, 0, 1)))       # base chiusa dentro il corpo
    dphi = np.minimum(np.abs(np.angle(np.exp(1j * PH))), np.abs(np.angle(np.exp(1j * (PH - np.pi)))))
    ridge = ridge_h * np.exp(-(dphi / 0.2) ** 2) * np.clip(np.sin(np.pi * S) * 1.6, 0, 1)
    x = r * (1 + ridge) * np.cos(PH)
    z = r * 0.86 * np.sin(PH) + tail_z0()
    y = TAIL_BASE - S * TAIL
    return core.loft_grid(np.stack([x, y, z], -1))


def tail_z0():
    """Quota dell'asse della coda: segue la coppa del corpo al polo posteriore."""
    return -CUP_Y * TAIL_BASE ** 2


def build(coll, parent=None, seed=17, spines=False, tail=True, materials=None, name='Cercaria',
          tail_angle=1.7, tail_phase=1.3):
    """spines è tenuto per compatibilità: le spine (1,3 µm) a queste distanze non si vedono e non si fanno più."""
    rng = np.random.default_rng(seed)
    M = materials or make_materials()
    leaf = make_leaf()
    root = core.empty(name, coll, parent=parent, size=80)
    V, F = leaf.mesh(nu=240, nv=288)
    V = core.surface_bumps(V, F, rng, spacing=16.0, amp=0.6)      # le ghiandole sollevano appena il tegumento
    V = coppa(V)
    core.mesh_object('cercaria · corpo', V, F, coll, parent=root, material=M['corpo'])
    # nel video attorno al disco bruno c'è un orlo chiaro e traslucido (tegumento e parenchima periferico senza
    # ghiandole): un guscio appena più grande del corpo, trasparente, che brilla di taglio
    c = V.mean(0)
    Vt = c + (V - c) * np.array([1.07, 1.06, 1.18])
    core.mesh_object('cercaria · tegumento', Vt, F, coll, parent=root, material=M['tegumento'])

    if tail:
        y_edge = leaf.y0                                     # bordo posteriore del corpo: da qui la coda si piega
        bend_len = y_edge - (TAIL_BASE - TAIL)
        onda = dict(angle=tail_angle, wavelength=0.8 * TAIL, phase=tail_phase)
        V, F = tail_mesh()
        ob = core.mesh_object('cercaria · coda', V, F, coll, parent=root, material=M['coda'], riposo=True)
        gn.add_wave(ob, y_edge, bend_len, **onda)
        V, F = tail_mesh(nu=240, nv=20, scale=0.62, ridge_h=0.0)
        ob = core.mesh_object('cercaria · coda · fascio assiale', V, F, coll, parent=root, material=M['asse'])
        gn.add_wave(ob, y_edge, bend_len, **onda)
        # 32 papille sensoriali sulla linea medio-ventrale della coda
        s = np.linspace(0.06, 0.9, 32)
        pts = [core.uv_ellipsoid((0, TAIL_BASE - si * TAIL, tail_z0() - 0.86 * float(tail_radius(si)) + 0.8),
                                 (2.4, 2.4, 1.8), nu=6, nv=8) for si in s]
        V, F = core.join_arrays(pts)
        ob = core.mesh_object('cercaria · papille della coda', V, F, coll, parent=root, material=M['papille'])
        gn.add_wave(ob, y_edge, bend_len, **onda)
    root['lunghezza_corpo_um'] = L
    root['lunghezza_coda_um'] = TAIL
    root['base_coda_y'] = TAIL_BASE
    return root, leaf


def materiale_corpo(name='cercaria · corpo'):
    """Corpo opaco: diffusione sotto la superficie, colore bruno a chiazze e a granuli (ghiandole cistogene),
    anello più chiaro attorno alla ventosa ventrale; il rilievo dei granuli va nel nodo Bump."""
    m, nt, out = mat._new(name)
    N = nt.nodes
    tc = N.new('ShaderNodeTexCoord')
    tc.location = (-1400, 0)

    def mapping(k, off, loc):
        mp = N.new('ShaderNodeMapping')
        mp.location = loc
        mp.inputs['Scale'].default_value = (k, k, k)
        mp.inputs['Location'].default_value = off
        nt.links.new(tc.outputs['Object'], mp.inputs['Vector'])
        return mp.outputs['Vector']

    nz = N.new('ShaderNodeTexNoise')                 # chiazze larghe
    nz.location = (-1000, 300)
    nz.inputs['Detail'].default_value = 1.5
    nz.inputs['Roughness'].default_value = 0.55
    nt.links.new(mapping(1 / 45.0, (3.1, 1.7, 0.4), (-1200, 300)), nz.inputs['Vector'])
    ramp = N.new('ShaderNodeValToRGB')
    ramp.location = (-800, 300)
    el = ramp.color_ramp.elements
    el[0].position, el[0].color = 0.3, (0.085, 0.045, 0.026, 1)
    el[1].position, el[1].color = 0.72, (0.28, 0.17, 0.1, 1)
    mid = el.new(0.5)
    mid.color = (0.165, 0.095, 0.052, 1)
    nt.links.new(nz.outputs['Fac'], ramp.inputs['Fac'])

    vo = N.new('ShaderNodeTexVoronoi')               # granuli delle ghiandole cistogene (~5 µm)
    vo.location = (-1000, -100)
    vo.feature = 'F1'
    nt.links.new(mapping(1 / 5.0, (0.0, 0.0, 0.0), (-1200, -100)), vo.inputs['Vector'])
    gr = N.new('ShaderNodeMapRange')
    gr.location = (-800, -100)
    gr.inputs['From Min'].default_value = 0.0
    gr.inputs['From Max'].default_value = 0.7
    gr.inputs['To Min'].default_value = 1.02
    gr.inputs['To Max'].default_value = 0.95
    nt.links.new(vo.outputs['Distance'], gr.inputs['Value'])

    # anello chiaro attorno alla ventosa ventrale: distanza nel piano xy dal suo centro
    yvs = -L / 2 + T_VS * L
    sub = N.new('ShaderNodeVectorMath')
    sub.location = (-1000, -400)
    sub.operation = 'MULTIPLY'
    sub.inputs[1].default_value = (1.0, 1.0, 0.0)
    nt.links.new(tc.outputs['Object'], sub.inputs[0])
    dist = N.new('ShaderNodeVectorMath')
    dist.location = (-850, -400)
    dist.operation = 'DISTANCE'
    dist.inputs[1].default_value = (0.0, yvs, 0.0)
    nt.links.new(sub.outputs['Vector'], dist.inputs[0])
    a = mat_math(nt, 'SUBTRACT', dist.outputs['Value'], 62.0, (-700, -400))
    a = mat_math(nt, 'DIVIDE', a, 18.0, (-550, -400))
    a = mat_math(nt, 'POWER', a, 2.0, (-400, -400))
    a = mat_math(nt, 'MULTIPLY', a, -1.0, (-250, -400))
    a = mat_math(nt, 'EXPONENT', a, None, (-100, -400))

    col = N.new('ShaderNodeMix')                     # chiazze × granuli
    col.location = (-500, 200)
    col.data_type = 'RGBA'
    col.blend_type = 'MULTIPLY'
    col.inputs['Factor'].default_value = 1.0
    nt.links.new(ramp.outputs['Color'], col.inputs[6])
    nt.links.new(gr.outputs['Result'], col.inputs[7])
    pale = N.new('ShaderNodeMix')                    # + anello chiaro
    pale.location = (-250, 200)
    pale.data_type = 'RGBA'
    pale.blend_type = 'MIX'
    fac = mat_math(nt, 'MULTIPLY', a, 0.55, (-100, -250))
    nt.links.new(fac, pale.inputs['Factor'])
    nt.links.new(col.outputs[2], pale.inputs[6])
    pale.inputs[7].default_value = (0.38, 0.25, 0.15, 1.0)

    b = N.new('ShaderNodeBsdfPrincipled')
    b.location = (200, 200)
    nt.links.new(pale.outputs[2], b.inputs['Base Color'])
    mat._set(b, 'Subsurface Weight', 1.0)
    mat._set(b, 'Subsurface Radius', (0.9, 0.55, 0.38))
    mat._set(b, 'Subsurface Scale', 15.0)            # µm: le ghiandole fanno passare poca luce
    mat._set(b, 'Roughness', 0.45)
    mat._set(b, 'IOR', 1.4)
    mat._set(b, 'Coat Weight', 0.3)
    mat._set(b, 'Coat Roughness', 0.15)
    bump = N.new('ShaderNodeBump')
    bump.location = (0, -200)
    bump.inputs['Strength'].default_value = 0.04
    bump.inputs['Distance'].default_value = 2.0
    nt.links.new(gr.outputs['Result'], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], b.inputs['Normal'])
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    m.diffuse_color = (0.3, 0.18, 0.08, 1.0)
    return m


def mat_math(nt, op, a, b, loc):
    n = nt.nodes.new('ShaderNodeMath')
    n.operation = op
    n.location = loc
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    return n.outputs[0]


def make_materials():
    return {
        'corpo': materiale_corpo(),
        # coda: traslucida e rosata, con il bordo che brilla e strie trasversali (fasci muscolari), come nel video
        # a 2:18. Il volume è uniforme: una trama nel volume resterebbe ferma mentre la coda si piega.
        'coda': mat.tissue('cercaria · coda', density=0.0042, color=(0.98, 0.74, 0.72), roughness=0.4, gloss=0.08,
                           absorption=(0.997, 0.95, 0.95), rim=(0.022, (1.0, 0.82, 0.8), 0.5), strie=(15.0, 0.55)),
        'asse': mat.organ('cercaria · fascio assiale della coda', density=0.006, color=(0.99, 0.9, 0.88),
                          absorption=(0.98, 0.95, 0.94)),
        'tegumento': mat.tissue('cercaria · tegumento', density=0.003, color=(0.95, 0.85, 0.75),
                                absorption=(0.95, 0.88, 0.8), roughness=0.3, gloss=0.15,
                                rim=(0.02, (1.0, 0.9, 0.8), 0.5)),
        'papille': mat.organ('cercaria · papille', density=0.02, color=(0.95, 0.93, 0.9),
                             absorption=(0.9, 0.86, 0.82)),
    }
