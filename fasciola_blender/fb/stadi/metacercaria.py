"""Metacercaria: cisti sferica con la giovane ripiegata dentro.

Dal video di riferimento (Bennett & Barlow 2021, 2:35–3:11): la cercaria si arrotonda in una sfera bruno scura,
con il bordo più chiaro e un alone sfrangiato chiaro attorno, e lascia la coda; dopo la digestione il guscio
esterno scuro si apre come un cappuccio e libera una sfera trasparente a parete spessa e doppia (due anelli
chiari), con dentro la giovane ripiegata e piena di granuli rotondi rifrangenti, in due fasce; la giovane esce da
un'apertura e lascia la cisti vuota.

Dati: la parete esterna della cisti si forma dai granuli secreti dal tegumento di tutto il corpo tranne la ventosa
ventrale; quasi tutti i granuli diventano fibrille che formano lo spesso strato esterno spugnoso; a cisti finita la
metacercaria giace libera nella cisti interna; il tappo ventrale è formato dalla ventosa ventrale (Køie et al.
1977); parete esterna color cuoio ("tan-colored") e parete interna distinte (Han Hsu 1986); in F. gigantica lo
strato più esterno è ruvido con solchi irregolari (Mohamed et al. 1999).

Stime mie: diametro del guscio scuro 230 µm, alone fino a 290 µm (le fonti divulgative danno ~0,2 mm per la
metacercaria); cisti interna 190 µm con parete di 10 µm in due strati; tappo di ~50 µm; la giovane dentro è la
stessa del modello "giovane", ridotta all'80 % e ripiegata a spirale.

Origine al centro della sfera; il tappo, da cui esce la giovane, è in basso (-Z): proprietà 'tappo' della radice.
"""
import numpy as np

from .. import core, mat
from . import giovane as GI

APERTURA = 0.09   # raggio dell'apertura / dimensione dell'oggetto: profondità di campo (vedi anima_stadi.fuoco)

R_OUT = 115.0          # guscio scuro
R_HALO = 145.0         # alone fibroso
LUCI = {'back': 3.0, 'front': 2.5}   # guscio opaco: serve luce dal davanti
R_IN = 95.0            # cisti interna (raggio esterno)
WALL = (4.5, 2.5, 3.0)  # strato esterno, intercapedine, strato interno (µm)


def curl_objects(root, base, length, curl, skip=('forma',)):
    """Incurva nel piano X-Y (come il modificatore "Flessione a onda" con il solo Ricciolo) le mesh sotto root:
    la piega parte da y = base e va verso -y per length µm."""
    k = curl / length
    for ob in root.children_recursive:
        if ob.type != 'MESH' or any(s in ob.name for s in skip):
            continue
        me = ob.data
        n = len(me.vertices)
        V = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get('co', V)
        V = V.reshape(-1, 3)
        u = np.clip(base - V[:, 1], 0, length)
        th = k * u
        X = (1 - np.cos(th)) / k
        Y = base - np.sin(th) / k
        x = V[:, 0]
        W = np.stack([X + x * np.cos(th), Y + x * np.sin(th), V[:, 2]], -1)
        W[V[:, 1] > base] = V[V[:, 1] > base]
        me.vertices.foreach_set('co', W.reshape(-1).astype(np.float32))
        me.update()


def mesh_bounds(root, skip=('forma',)):
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for ob in root.children_recursive:
        if ob.type != 'MESH' or any(s in ob.name for s in skip):
            continue
        n = len(ob.data.vertices)
        V = np.empty(n * 3)
        ob.data.vertices.foreach_get('co', V)
        V = V.reshape(-1, 3)
        lo = np.minimum(lo, V.min(0))
        hi = np.maximum(hi, V.max(0))
    return lo, hi


def lumpy_sphere(r, rng, amp, spacing, nu=96, nv=128):
    V, F = core.uv_ellipsoid((0, 0, 0), (r, r, r), nu=nu, nv=nv)
    V = core.surface_bumps(V, F, rng, spacing=spacing, amp=amp, sharp=1.5)
    return V, F


def inner_cyst():
    """Due gusci concentrici sottili (la parete doppia che nel video fa due anelli chiari), uniti dal tappo."""
    r0 = R_IN
    r1 = r0 - WALL[0]
    r2 = r1 - WALL[1]
    r3 = r2 - WALL[2]
    parts = []
    for ro, ri in ((r0, r1), (r2, r3)):
        Vo, Fo = core.uv_ellipsoid((0, 0, 0), (ro, ro, ro), nu=72, nv=96)
        Vi, Fi = core.uv_ellipsoid((0, 0, 0), (ri, ri, ri), nu=72, nv=96)
        parts += [(Vo, Fo), (Vi, [list(f)[::-1] for f in Fi])]   # guscio interno con le normali verso dentro
    # tappo: lente appena sporgente in basso
    Vp, Fp = core.uv_ellipsoid((0, 0, -r0 + 5.0), (26.0, 26.0, 9.0), nu=16, nv=24)
    parts.append((Vp, Fp))
    return core.join_arrays(parts)


def build(coll, parent=None, seed=23, materials=None, name='Metacercaria', juvenile=True):
    rng = np.random.default_rng(seed)
    M = materials or make_materials()
    root = core.empty(name, coll, parent=parent, size=100)
    V, F = lumpy_sphere(R_OUT, rng, amp=0.8, spacing=16.0)
    core.mesh_object('metacercaria · parete esterna', V, F, coll, parent=root, material=M['esterna'])
    V, F = core.uv_ellipsoid((0, 0, 0), (R_HALO, R_HALO, R_HALO), nu=48, nv=64)
    core.mesh_object('metacercaria · parete esterna · alone fibroso', V, F, coll, parent=root, material=M['alone'])
    parts = [lumpy_sphere(R_OUT + dr, rng, amp=amp, spacing=12.0, nu=64, nv=96)
             for dr, amp in ((5.0, 2.0), (12.0, 3.0), (20.0, 4.0))]       # tre veli: alone sfumato verso fuori
    V, F = core.join_arrays(parts)
    core.mesh_object('metacercaria · parete esterna · velo', V, F, coll, parent=root, material=M['velo'])
    V, F = inner_cyst()
    core.mesh_object('metacercaria · cisti interna e tappo', V, F, coll, parent=root, material=M['interna'])
    root['diametro_um'] = 2 * R_OUT
    root['raggio_interno_um'] = R_IN
    root['tappo'] = (0.0, 0.0, -R_IN)
    if not juvenile:
        return root
    jr, leaf = GI.build(coll, parent=root, spines=False, name='metacercaria · giovane')
    # ripiegata: si piega la mesh (non il modificatore, che resta per l'animazione) in un ricciolo stretto
    curl_objects(jr, GI.L / 2, GI.L, 5.0)
    lo, hi = mesh_bounds(jr)
    ctr = 0.5 * (lo + hi)
    s = 0.8
    Rz = core.rot_axis((0, 0, 1), 0.5)
    core.set_transform(jr, Rz, -s * (Rz @ ctr), s)
    return root


def make_materials():
    return {
        'esterna': materiale_guscio(),
        'alone': materiale_alone(),
        'velo': materiale_velo(),
        'interna': mat.tissue('metacercaria · cisti interna', density=0.0035, color=(0.97, 0.93, 0.8),
                              absorption=(0.95, 0.9, 0.76), roughness=0.06, gloss=0.25,
                              rim=(0.005, (0.97, 0.94, 0.84), 0.5)),   # 8 superfici: velo lattiginoso se è più forte
    }


def materiale_guscio(name='metacercaria · parete esterna'):
    """Guscio esterno opaco bruno scuro, a chiazze, con bordo appena più chiaro (diffusione sotto la superficie)."""
    m, nt, out = mat._new(name)
    N = nt.nodes
    tc = N.new('ShaderNodeTexCoord')
    tc.location = (-1100, 0)
    mp = N.new('ShaderNodeMapping')
    mp.location = (-900, 0)
    mp.inputs['Scale'].default_value = (1 / 30.0,) * 3
    nt.links.new(tc.outputs['Object'], mp.inputs['Vector'])
    nz = N.new('ShaderNodeTexNoise')
    nz.location = (-700, 0)
    nz.inputs['Detail'].default_value = 3.0
    nt.links.new(mp.outputs['Vector'], nz.inputs['Vector'])
    ramp = N.new('ShaderNodeValToRGB')
    ramp.location = (-500, 0)
    el = ramp.color_ramp.elements
    el[0].position, el[0].color = 0.2, (0.12, 0.075, 0.04, 1)
    el[1].position, el[1].color = 0.8, (0.22, 0.145, 0.08, 1)
    nt.links.new(nz.outputs['Fac'], ramp.inputs['Fac'])
    b = N.new('ShaderNodeBsdfPrincipled')
    b.location = (0, 0)
    nt.links.new(ramp.outputs['Color'], b.inputs['Base Color'])
    mat._set(b, 'Subsurface Weight', 1.0)
    mat._set(b, 'Subsurface Radius', (0.9, 0.55, 0.35))
    mat._set(b, 'Subsurface Scale', 12.0)
    mat._set(b, 'Roughness', 0.65)
    mat._set(b, 'Coat Weight', 0.0)
    bump = N.new('ShaderNodeBump')
    bump.location = (-200, -300)
    bump.inputs['Strength'].default_value = 0.1
    bump.inputs['Distance'].default_value = 3.0
    nt.links.new(nz.outputs['Fac'], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], b.inputs['Normal'])
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    m.diffuse_color = (0.1, 0.06, 0.03, 1.0)
    return m


def materiale_alone(name='metacercaria · alone fibroso', densita=0.014):
    """Alone di fibrille attorno al guscio: volume chiaro, rado, a striature radiali (rumore sulla direzione), che
    si dirada verso l'esterno. La superficie è del tutto trasparente."""
    m, nt, out = mat._new(name)
    N = nt.nodes
    tc = N.new('ShaderNodeTexCoord')
    tc.location = (-1300, 0)
    ln = N.new('ShaderNodeVectorMath')
    ln.operation = 'LENGTH'
    ln.location = (-1100, 200)
    nt.links.new(tc.outputs['Object'], ln.inputs[0])
    fall = N.new('ShaderNodeMapRange')
    fall.location = (-900, 200)
    fall.inputs['From Min'].default_value = R_OUT - 2.0
    fall.inputs['From Max'].default_value = R_HALO
    fall.inputs['To Min'].default_value = 1.0
    fall.inputs['To Max'].default_value = 0.0
    nt.links.new(ln.outputs['Value'], fall.inputs['Value'])
    sq = N.new('ShaderNodeMath')
    sq.operation = 'POWER'
    sq.location = (-700, 200)
    sq.inputs[1].default_value = 1.3
    nt.links.new(fall.outputs['Result'], sq.inputs[0])
    nrm = N.new('ShaderNodeVectorMath')
    nrm.operation = 'NORMALIZE'
    nrm.location = (-1100, -100)
    nt.links.new(tc.outputs['Object'], nrm.inputs[0])
    mp = N.new('ShaderNodeMapping')
    mp.location = (-900, -100)
    mp.inputs['Scale'].default_value = (38.0,) * 3
    nt.links.new(nrm.outputs['Vector'], mp.inputs['Vector'])
    nz = N.new('ShaderNodeTexNoise')
    nz.location = (-700, -100)
    nz.inputs['Detail'].default_value = 4.0
    nz.inputs['Roughness'].default_value = 0.6
    nt.links.new(mp.outputs['Vector'], nz.inputs['Vector'])
    fib = N.new('ShaderNodeMapRange')
    fib.location = (-500, -100)
    fib.inputs['From Min'].default_value = 0.52
    fib.inputs['From Max'].default_value = 0.66
    nt.links.new(nz.outputs['Fac'], fib.inputs['Value'])
    mul = N.new('ShaderNodeMath')
    mul.operation = 'MULTIPLY'
    mul.location = (-300, 0)
    nt.links.new(sq.outputs[0], mul.inputs[0])
    nt.links.new(fib.outputs['Result'], mul.inputs[1])
    mul2 = N.new('ShaderNodeMath')
    mul2.operation = 'MULTIPLY'
    mul2.location = (-150, 0)
    mul2.inputs[1].default_value = densita
    nt.links.new(mul.outputs[0], mul2.inputs[0])
    v = N.new('ShaderNodeVolumePrincipled')
    v.location = (100, -200)
    mat._set(v, 'Color', (0.96, 0.9, 0.74, 1.0))
    mat._set(v, 'Absorption Color', (0.92, 0.85, 0.66, 1.0))
    mat._set(v, 'Anisotropy', 0.5)
    nt.links.new(mul2.outputs[0], v.inputs['Density'])
    nt.links.new(v.outputs['Volume'], out.inputs['Volume'])
    tr = N.new('ShaderNodeBsdfTransparent')
    tr.location = (100, 100)
    nt.links.new(tr.outputs[0], out.inputs['Surface'])
    m.diffuse_color = (0.9, 0.85, 0.7, 0.3)
    return m


def materiale_velo(name='metacercaria · velo di fibrille'):
    """Strato di fibrille appena fuori dal guscio: trasparente di fronte, chiaro di taglio (cammino ∝ 1/cos),
    come l'anello chiaro attorno alla cisti nel video."""
    m, nt, out = mat._new(name)
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    tr.location = (-200, 200)
    srf = mat._rim(nt, tr.outputs[0], 0.008, (0.97, 0.9, 0.72), 0.4)
    nt.links.new(srf, out.inputs['Surface'])
    m.diffuse_color = (0.95, 0.9, 0.75, 0.3)
    return m
