"""Strumenti geometrici comuni: mesh da array, superfici a sezioni (loft), tubi, nuvole di punti per le istanze,
rimeshatura a voxel e levigatura.

Unità: 1 unità di Blender = 1 µm. Convenzione degli assi per ogni organismo: +Y anteriore, +Z dorsale, X laterale.
"""
import math

import bpy
import numpy as np


# ----------------------------------------------------------------------------- oggetti e collezioni
def collection(name, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c


def link(ob, coll):
    coll.objects.link(ob)
    return ob


def empty(name, coll, parent=None, size=10.0):
    ob = bpy.data.objects.new(name, None)
    ob.empty_display_size = size
    ob.empty_display_type = 'PLAIN_AXES'
    link(ob, coll)
    if parent is not None:
        ob.parent = parent
    return ob


def signed_volume(verts, faces):
    """Volume con segno (positivo se le facce sono orientate verso l'esterno)."""
    V = np.asarray(verts, dtype=np.float64)
    tri = []
    for f in faces:
        for k in range(1, len(f) - 1):
            tri.append((f[0], f[k], f[k + 1]))
    if not tri:
        return 0.0
    t = np.asarray(tri)
    a, b, c = V[t[:, 0]], V[t[:, 1]], V[t[:, 2]]
    return float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6.0)


def new_mesh(name, verts, faces, smooth=True, orient=True, riposo=False):
    """Mesh da array. Con orient=True le facce vengono girate verso l'esterno: per i volumi di Cycles conta
    (con le normali rovesciate l'interno di un organo diventerebbe l'esterno)."""
    verts = np.asarray(verts, dtype=np.float64)
    me = bpy.data.meshes.new(name)
    faces = [list(map(int, f)) for f in faces]
    if orient and faces:
        c = verts.mean(0)
        if signed_volume(verts - c, faces) < 0:
            faces = [f[::-1] for f in faces]
    me.from_pydata(verts.tolist(), [], faces)
    me.validate(clean_customdata=False)
    me.update()
    if smooth and len(me.polygons):
        me.shade_smooth()
    # posizione a riposo (vedi gn._riposo): coordinate per le trame di superficie che seguono le deformazioni.
    # Solo dove serve (i modificatori che deformano la salvano comunque): pesa sul file.
    if riposo and len(me.vertices):
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get('co', co)
        a = me.attributes.new('riposo', 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set('vector', co)
    return me


def mesh_object(name, verts, faces, coll, parent=None, smooth=True, material=None, riposo=False):
    me = new_mesh(name, verts, faces, smooth=smooth, riposo=riposo)
    ob = bpy.data.objects.new(name, me)
    link(ob, coll)
    if parent is not None:
        ob.parent = parent
    if material is not None:
        me.materials.append(material)
    return ob


def set_attr(me, name, values, domain='POINT'):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        a = me.attributes.get(name) or me.attributes.new(name, 'FLOAT', domain)
        a.data.foreach_set('value', values.ravel())
    else:
        a = me.attributes.get(name) or me.attributes.new(name, 'FLOAT_VECTOR', domain)
        a.data.foreach_set('vector', values.ravel())
    return a


def mesh_arrays(me):
    v = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get('co', v)
    v = v.reshape(-1, 3)
    me.calc_loop_triangles()
    t = np.zeros(len(me.loop_triangles) * 3, dtype=np.int64)
    me.loop_triangles.foreach_get('vertices', t)
    return v, t.reshape(-1, 3)


def join_arrays(parts):
    """parts: lista di (verts, faces) → un'unica coppia."""
    V, F, off = [], [], 0
    for v, f in parts:
        V.append(np.asarray(v, dtype=np.float64))
        F.extend([[i + off for i in face] for face in f])
        off += len(v)
    return np.concatenate(V), F


def apply_modifiers(ob):
    """Sostituisce la mesh dell'oggetto con quella valutata (modificatori applicati), senza operatori."""
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = ob.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev)
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    me.name = old.name
    mats = list(old.materials)
    if not len(me.materials):
        for m in mats:
            me.materials.append(m)
    bpy.data.meshes.remove(old)
    return ob


def remesh(ob, voxel, smooth=0, smooth_factor=0.5, decimate=None):
    """Unione a voxel (tubi che si incrociano diventano una superficie sola), poi levigatura e riduzione."""
    m = ob.modifiers.new('voxel', 'REMESH')
    m.mode = 'VOXEL'
    m.voxel_size = voxel
    m.adaptivity = 0.0
    m.use_smooth_shade = True
    if smooth:
        s = ob.modifiers.new('liscio', 'LAPLACIANSMOOTH')
        s.iterations = smooth
        s.lambda_factor = smooth_factor
        s.use_volume_preserve = True
    if decimate:
        d = ob.modifiers.new('riduci', 'DECIMATE')
        d.ratio = decimate
    apply_modifiers(ob)
    ob.data.shade_smooth()
    return ob


def subsurf(ob, levels=1, render_levels=2):
    m = ob.modifiers.new('suddivisione', 'SUBSURF')
    m.levels = levels
    m.render_levels = render_levels
    m.quality = 3
    return m


# ----------------------------------------------------------------------------- superfici a sezioni
def cos_spacing(n, a=0.0, b=1.0):
    t = np.linspace(0, 1, n)
    return a + (b - a) * (0.5 - 0.5 * np.cos(np.pi * t))


def loft_grid(P, pole0=True, pole1=True):
    """P: (nu, nv, 3), anelli chiusi. Se pole0/pole1, il primo/l'ultimo anello è collassato in un polo.
    Restituisce vertici e facce (quadrilateri, ventagli di triangoli ai poli)."""
    nu, nv, _ = P.shape
    rings = P[(1 if pole0 else 0):(nu - 1 if pole1 else nu)]
    nr = len(rings)
    V = [rings.reshape(-1, 3)]
    off = 0
    if pole0:
        V.insert(0, P[0].mean(0)[None])
        off = 1
    if pole1:
        V.append(P[-1].mean(0)[None])
    V = np.concatenate(V)
    F = []

    def idx(i, j):
        return off + i * nv + (j % nv)
    if pole0:
        for j in range(nv):
            F.append([0, idx(0, j + 1), idx(0, j)])
    for i in range(nr - 1):
        for j in range(nv):
            F.append([idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)])
    if pole1:
        last = len(V) - 1
        for j in range(nv):
            F.append([idx(nr - 1, j), idx(nr - 1, j + 1), last])
    return V, F


def uv_ellipsoid(center, radii, R=None, nu=24, nv=32):
    """Ellissoide come mesh (asse lungo = Y locale)."""
    s = cos_spacing(nu)
    th = (s * np.pi)[:, None]
    phi = np.linspace(0, 2 * np.pi, nv, endpoint=False)[None, :]
    x = radii[0] * np.sin(th) * np.cos(phi)
    z = radii[2] * np.sin(th) * np.sin(phi)
    y = -radii[1] * np.cos(th) * np.ones_like(phi)
    P = np.stack([x, y, z], -1)
    if R is not None:
        P = P @ np.asarray(R).T
    P = P + np.asarray(center)
    return loft_grid(P)


def loft_open(P, close_v=True):
    """Griglia senza poli (tubo aperto o nastro)."""
    nu, nv, _ = P.shape
    V = P.reshape(-1, 3)
    F = []
    jn = nv if close_v else nv - 1
    for i in range(nu - 1):
        for j in range(jn):
            a = i * nv + j
            b = i * nv + (j + 1) % nv
            F.append([a, b, b + nv, a + nv])
    return V, F


def body_of_revolution(length, half_w, half_h, nu=96, nv=64, y0=None, bend=None, flat_ventral=0.0,
                       exponent=2.0):
    """Corpo allungato lungo Y con sezione ellittica (semiassi half_w(s) in X, half_h(s) in Z).
    s ∈ [0,1] dalla punta posteriore (s=0) all'anteriore (s=1). half_w, half_h: funzioni di s (array).
    bend(s) → (dx, dz) spostamento dell'asse. flat_ventral appiattisce il lato ventrale (0..1).
    exponent: 2 = ellisse, >2 sezione più squadrata (superellisse)."""
    s = cos_spacing(nu)
    y = (s - 0.5) * length if y0 is None else y0 + s * length
    phi = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    c, sn = np.cos(phi), np.sin(phi)
    e = 2.0 / exponent
    cx = np.sign(c) * np.abs(c) ** e
    sz = np.sign(sn) * np.abs(sn) ** e
    hw = np.asarray(half_w(s))[:, None]
    hh = np.asarray(half_h(s))[:, None]
    zf = np.where(sz < 0, 1.0 - flat_ventral, 1.0)
    X = hw * cx[None, :]
    Z = hh * sz[None, :] * zf[None, :]
    Y = np.broadcast_to(y[:, None], X.shape)
    if bend is not None:
        dx, dz = bend(s)
        X = X + np.asarray(dx)[:, None]
        Z = Z + np.asarray(dz)[:, None]
    P = np.stack([X, Y, Z], -1)
    return loft_grid(P), s, phi


def round_profile(s, p0=0.5, p1=0.5):
    """Profilo che va a zero come una calotta alle due estremità (s=0, s=1)."""
    s = np.clip(np.asarray(s, dtype=np.float64), 0, 1)
    a = np.clip(s / max(p0, 1e-6), 0, 1)
    b = np.clip((1 - s) / max(p1, 1e-6), 0, 1)
    return np.sqrt(np.clip(1 - (1 - a) ** 2, 0, 1)) * np.sqrt(np.clip(1 - (1 - b) ** 2, 0, 1))


# ----------------------------------------------------------------------------- tubi
def frames_along(P):
    P = np.asarray(P, dtype=np.float64)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    a = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N = np.zeros_like(T)
    n = np.cross(T[0], a)
    N[0] = n / np.linalg.norm(n)
    for i in range(1, len(P)):
        v = N[i - 1] - np.dot(N[i - 1], T[i]) * T[i]
        ln = np.linalg.norm(v)
        N[i] = v / ln if ln > 1e-9 else N[i - 1]
    B = np.cross(T, N)
    return T, N, B


def tube(P, R, nv=12, caps=True, cap_rings=4):
    """Tubo lungo i punti P (n,3) con raggi R (n,). Calotte emisferiche alle estremità."""
    P = np.asarray(P, dtype=np.float64)
    R = np.broadcast_to(np.asarray(R, dtype=np.float64), (len(P),)).copy()
    T, N, B = frames_along(P)
    th = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    rings_P, rings_R, rings_N, rings_B = [], [], [], []
    if caps:
        for k in range(cap_rings, 0, -1):
            a = 0.5 * np.pi * k / (cap_rings + 1)
            rings_P.append(P[0] - T[0] * R[0] * math.sin(a))
            rings_R.append(R[0] * math.cos(a))
            rings_N.append(N[0])
            rings_B.append(B[0])
    for i in range(len(P)):
        rings_P.append(P[i])
        rings_R.append(R[i])
        rings_N.append(N[i])
        rings_B.append(B[i])
    if caps:
        for k in range(1, cap_rings + 1):
            a = 0.5 * np.pi * k / (cap_rings + 1)
            rings_P.append(P[-1] + T[-1] * R[-1] * math.sin(a))
            rings_R.append(R[-1] * math.cos(a))
            rings_N.append(N[-1])
            rings_B.append(B[-1])
    RP = np.array(rings_P)
    RR = np.array(rings_R)[:, None, None]
    RN = np.array(rings_N)[:, None, :]
    RB = np.array(rings_B)[:, None, :]
    ring = RP[:, None, :] + RR * (np.cos(th)[None, :, None] * RN + np.sin(th)[None, :, None] * RB)
    if not caps:
        return loft_open(ring)
    tip0 = P[0] - T[0] * R[0]
    tip1 = P[-1] + T[-1] * R[-1]
    full = np.concatenate([np.repeat(tip0[None, None], ring.shape[1], 1), ring,
                           np.repeat(tip1[None, None], ring.shape[1], 1)])
    return loft_grid(full)


def smooth_path(P, n_out=None, iters=0):
    """Ricampiona un percorso a passo uniforme con una spline di Catmull-Rom."""
    P = np.asarray(P, dtype=np.float64)
    if len(P) < 3:
        return P
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    L = d[-1]
    n_out = n_out or max(4, int(len(P) * 4))
    t = np.linspace(0, L, n_out)
    out = np.zeros((n_out, 3))
    Pp = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    dp = np.r_[d[0] - (d[1] - d[0]), d, d[-1] + (d[-1] - d[-2])]
    for k, tk in enumerate(t):
        i = np.clip(np.searchsorted(d, tk) - 1, 0, len(P) - 2)
        u = (tk - d[i]) / max(d[i + 1] - d[i], 1e-9)
        p0, p1, p2, p3 = Pp[i], Pp[i + 1], Pp[i + 2], Pp[i + 3]
        out[k] = 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u +
                        (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)
    return out


# ----------------------------------------------------------------------------- nuvole di punti per le istanze
def point_cloud(name, coll, P, parent=None, **attrs):
    """Mesh di soli vertici (Cycles non li disegna): servono da punti per le istanze dei nodi geometria.
    attrs: nome → array (n,) o (n,3)."""
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(P))
    me.vertices.foreach_set('co', np.asarray(P, dtype=np.float32).ravel())
    for k, v in attrs.items():
        set_attr(me, k, v)
    me.update()
    ob = bpy.data.objects.new(name, me)
    link(ob, coll)
    if parent is not None:
        ob.parent = parent
    return ob


def euler_from_frame(Z, Y):
    """Angoli di Eulero XYZ della rotazione che porta l'asse locale Z su Z e Y (ortogonalizzato) su Y."""
    Z = np.asarray(Z, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    Z = Z / (np.linalg.norm(Z, axis=-1, keepdims=True) + 1e-12)
    Y = Y - np.sum(Y * Z, -1, keepdims=True) * Z
    Y = Y / (np.linalg.norm(Y, axis=-1, keepdims=True) + 1e-12)
    X = np.cross(Y, Z)
    M = np.stack([X, Y, Z], -1)          # colonne = assi locali in coordinate del mondo
    # M = Rz @ Ry @ Rx  (ordine XYZ di Blender)
    sy = -M[..., 2, 0]
    ry = np.arcsin(np.clip(sy, -1, 1))
    rx = np.arctan2(M[..., 2, 1], M[..., 2, 2])
    rz = np.arctan2(M[..., 1, 0], M[..., 0, 0])
    return np.stack([rx, ry, rz], -1)


def poisson_disk(sample_fn, n_target, r_min, rng, max_tries=60000):
    """Campionamento a disco di Poisson (semplice, per poche migliaia di punti)."""
    pts = []
    tries = 0
    while len(pts) < n_target and tries < max_tries:
        tries += 1
        p = sample_fn(rng)
        if p is None:
            continue
        if pts:
            d = np.linalg.norm(np.asarray(pts) - p, axis=1)
            if d.min() < r_min:
                continue
        pts.append(p)
    return np.asarray(pts)


def relax_in_ellipsoid(P, semi, iters=40, step=0.25, r=None):
    """Rilassamento di Lloyd approssimato: i punti si respingono e restano nell'ellissoide."""
    P = np.asarray(P, dtype=np.float64).copy()
    semi = np.asarray(semi, dtype=np.float64)
    n = len(P)
    r = r or (np.prod(semi) * 4.19 / n) ** (1 / 3)
    for _ in range(iters):
        D = P[:, None, :] - P[None, :, :]
        d = np.linalg.norm(D, axis=-1) + np.eye(n) * 1e9
        f = np.clip(1.4 * r - d, 0, None)[:, :, None] * D / d[:, :, None]
        P += step * f.sum(1)
        q = P / semi
        nq = np.linalg.norm(q, axis=1)
        out = nq > 0.92
        P[out] *= (0.92 / nq[out])[:, None]
    return P


def membrane_layer(ob, thickness, material, name=None):
    """Copia collegata dell'oggetto (stessa mesh) ridotta a uno strato sottile sotto la superficie, con un
    materiale proprio: il tegumento o l'epidermide, più densi del tessuto interno."""
    lay = bpy.data.objects.new(name or (ob.name + ' · membrana'), ob.data)
    for c in ob.users_collection:
        c.objects.link(lay)
    lay.parent = ob.parent
    lay.matrix_parent_inverse = ob.matrix_parent_inverse.copy()
    lay.location = ob.location
    lay.rotation_euler = ob.rotation_euler
    lay.scale = ob.scale
    if not lay.material_slots:
        ob.data.materials.append(None)
    for slot in lay.material_slots:
        slot.link = 'OBJECT'
        slot.material = material
    m = lay.modifiers.new('strato', 'SOLIDIFY')
    m.thickness = thickness
    m.offset = -1.0
    m.use_even_offset = True
    m.use_rim = True
    m.use_quality_normals = True
    return lay


def torus_mesh(center, R, r, nu=40, nv=16, Rm=None):
    """Toro chiuso nel piano XY locale (asse Z), con raggio maggiore R e minore r."""
    a = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    b = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    A, B = np.meshgrid(a, b, indexing='ij')
    P = np.stack([(R + r * np.cos(B)) * np.cos(A), (R + r * np.cos(B)) * np.sin(A), r * np.sin(B)], -1)
    P = P.reshape(-1, 3)
    if Rm is not None:
        P = P @ np.asarray(Rm).T
    P = P + np.asarray(center)
    F = []
    for i in range(nu):
        for j in range(nv):
            i2, j2 = (i + 1) % nu, (j + 1) % nv
            F.append([i * nv + j, i2 * nv + j, i2 * nv + j2, i * nv + j2])
    return P, F


def vertex_normals(V, F):
    """Normali ai vertici (media pesata per area delle facce triangolari o quadrate)."""
    V = np.asarray(V, dtype=np.float64)
    n = np.zeros_like(V)
    groups = {}
    for f in F:
        groups.setdefault(len(f), []).append(f)
    for m, fs in groups.items():
        Fa = np.asarray(fs, dtype=np.int64)
        for k in range(1, m - 1):
            a, b, c = V[Fa[:, 0]], V[Fa[:, k]], V[Fa[:, k + 1]]
            fn = np.cross(b - a, c - a)
            for j in (0, k, k + 1):
                np.add.at(n, Fa[:, j], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return n


def surface_bumps(V, F, rng, spacing, amp, sharp=2.0, normals=None):
    """Rilievo a cupole sparse (cellule sotto il tegumento): centri a distanza ~spacing sulla superficie, ogni
    cupola alta amp·(0,6–1,0) e larga ~0,6·spacing. Restituisce i vertici spostati lungo le normali."""
    from scipy.spatial import cKDTree
    V = np.asarray(V, dtype=np.float64)
    n = vertex_normals(V, F) if normals is None else normals
    order = rng.permutation(len(V))
    pts = []
    tree, n_tree = None, 0
    for i in order:
        p = V[i]
        if tree is not None and tree.query(p)[0] < spacing:
            continue
        if len(pts) > n_tree and np.min(np.linalg.norm(np.asarray(pts[n_tree:]) - p, axis=1)) < spacing:
            continue
        pts.append(p)
        if len(pts) - n_tree >= 64:
            tree, n_tree = cKDTree(np.asarray(pts)), len(pts)
    pts = np.asarray(pts)
    h = rng.uniform(0.6, 1.0, len(pts))
    d, j = cKDTree(pts).query(V)
    r = 0.6 * spacing
    b = amp * h[j] * np.clip(1 - (d / r) ** 2, 0, 1) ** sharp
    return V + n * b[:, None]


def xform(V, R=None, t=(0.0, 0.0, 0.0), s=1.0):
    """Vertici scalati di s, ruotati con la matrice R (3×3) e traslati di t."""
    V = np.asarray(V, dtype=np.float64) * s
    if R is not None:
        V = V @ np.asarray(R, dtype=np.float64).T
    return V + np.asarray(t, dtype=np.float64)


def rot_between(a, b):
    """Matrice che porta la direzione a sulla direzione b."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        p = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        v = np.cross(a, p)
        v /= np.linalg.norm(v)
        return 2 * np.outer(v, v) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def rot_axis(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def linked_copy_tree(root, name, coll, skip=()):
    """Copia della gerarchia sotto root con i dati condivisi (mesh collegate): stessa geometria, posa e
    modificatori propri (i valori degli ingressi dei modificatori a nodi vengono copiati)."""
    from . import gn
    new_root = empty(name, coll, parent=root.parent, size=root.empty_display_size)
    new_root.matrix_basis = root.matrix_basis.copy()
    for k in root.keys():
        new_root[k] = root[k]

    def copy_children(src, dst):
        for ch in src.children:
            if any(s in ch.name for s in skip):
                continue
            ob = bpy.data.objects.new(ch.name.split('.')[0] + ' · ' + name, ch.data)
            link(ob, coll)
            ob.parent = dst
            ob.matrix_basis = ch.matrix_basis.copy()
            ob.hide_render = ch.hide_render
            for m in ch.modifiers:
                if m.type != 'NODES':
                    continue
                m2 = ob.modifiers.new(m.name, 'NODES')
                m2.node_group = m.node_group
                for it in m.node_group.interface.items_tree:
                    if getattr(it, 'in_out', None) == 'INPUT' and it.socket_type != 'NodeSocketGeometry':
                        try:
                            gn.set_input(m2, it.name, gn.get_input(m, it.name))
                        except Exception:
                            pass
            copy_children(ch, ob)
    copy_children(root, new_root)
    return new_root


def set_transform(ob, R=None, t=(0.0, 0.0, 0.0), s=1.0):
    """Posa locale dell'oggetto: rotazione R (3×3), traslazione t, scala uniforme s."""
    from mathutils import Matrix
    M = Matrix.Translation(t)
    if R is not None:
        M = M @ Matrix([list(map(float, r)) for r in np.asarray(R)]).to_4x4()
    ob.matrix_basis = M @ Matrix.Scale(float(s), 4)


def frame_from(y_axis, z_hint=(0.0, 0.0, 1.0)):
    """Matrice di rotazione con l'asse Y locale lungo y_axis e Z il più vicino possibile a z_hint."""
    y = np.asarray(y_axis, dtype=np.float64)
    y /= np.linalg.norm(y)
    z = np.asarray(z_hint, dtype=np.float64)
    z = z - (z @ y) * y
    if np.linalg.norm(z) < 1e-6:
        z = np.array([1.0, 0, 0]) - y[0] * y
    z /= np.linalg.norm(z)
    x = np.cross(y, z)
    return np.stack([x, y, z], 1)


def alleggerisci(objs, max_facce=300000, verbose=True):
    """Semplifica (Decimate, collasso degli spigoli) le mesh con più di max_facce facce, una volta per mesh: le
    copie che condividono la mesh ricevono quella nuova. Le superfici di marching cubes hanno triangoli di 1 µm
    anche dove la forma è liscia: dimezzarle più volte non cambia l'aspetto ma riduce molto il file.
    Salta gli oggetti con modificatori (onde, istanze), che si calcolano al momento."""
    fatte = set()
    for ob in list(objs):
        if ob.type != 'MESH' or len(ob.modifiers) or ob.data.name in fatte:
            continue
        me = ob.data
        n = len(me.polygons)
        if n <= max_facce:
            continue
        mod = ob.modifiers.new('alleggerisci', 'DECIMATE')
        mod.decimate_type = 'COLLAPSE'
        mod.ratio = max_facce / n
        dg = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        nuova = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
        ob.modifiers.remove(mod)
        nome = me.name
        for o in bpy.data.objects:
            if o.data == me:
                o.data = nuova
        bpy.data.meshes.remove(me)
        nuova.name = nome
        fatte.add(nome)
        if verbose:
            print('  %-45s %8d -> %8d facce' % (nome, n, len(nuova.polygons)), flush=True)
