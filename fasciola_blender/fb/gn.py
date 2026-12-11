"""Gruppi di nodi geometria.

"Istanze su punti": mette una copia di un oggetto su ogni vertice di una nuvola di punti. Ogni punto porta gli
attributi rot (angoli di Eulero XYZ), scl (scala) e, se serve, ph (fase dell'oscillazione). Con Ampiezza > 0 le
copie oscillano attorno al proprio asse X locale (ciglia che battono, spine che seguono la pelle).
"""
import math

import bpy


def _sock(ng, name, kind, in_out='INPUT', default=None, minv=None, maxv=None):
    s = ng.interface.new_socket(name, in_out=in_out, socket_type=kind)
    if default is not None and hasattr(s, 'default_value'):
        s.default_value = default
    if minv is not None and hasattr(s, 'min_value'):
        s.min_value = minv
    if maxv is not None and hasattr(s, 'max_value'):
        s.max_value = maxv
    return s


def instancer():
    name = 'Istanze su punti'
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    _sock(ng, 'Geometry', 'NodeSocketGeometry')
    _sock(ng, 'Oggetto', 'NodeSocketObject')
    _sock(ng, 'Scala', 'NodeSocketFloat', default=1.0, minv=0.0)
    _sock(ng, 'Ampiezza', 'NodeSocketFloat', default=0.0)
    _sock(ng, 'Frequenza', 'NodeSocketFloat', default=1.0)
    _sock(ng, 'Geometry', 'NodeSocketGeometry', in_out='OUTPUT')
    N = ng.nodes
    L = ng.links
    gi = N.new('NodeGroupInput')
    gi.location = (-1200, 0)
    go = N.new('NodeGroupOutput')
    go.location = (600, 0)

    rot = N.new('GeometryNodeInputNamedAttribute')
    rot.data_type = 'FLOAT_VECTOR'
    rot.inputs['Name'].default_value = 'rot'
    rot.location = (-1000, -200)
    e2r = N.new('FunctionNodeEulerToRotation')
    e2r.location = (-800, -200)
    L.new(rot.outputs['Attribute'], e2r.inputs['Euler'])

    ph = N.new('GeometryNodeInputNamedAttribute')
    ph.data_type = 'FLOAT'
    ph.inputs['Name'].default_value = 'ph'
    ph.location = (-1000, -450)
    tm = N.new('GeometryNodeInputSceneTime')
    tm.location = (-1000, -600)
    # angolo = Ampiezza * sin(2π f t + ph)
    m1 = N.new('ShaderNodeMath')
    m1.operation = 'MULTIPLY'
    m1.location = (-800, -600)
    L.new(tm.outputs['Seconds'], m1.inputs[0])
    L.new(gi.outputs['Frequenza'], m1.inputs[1])
    m2 = N.new('ShaderNodeMath')
    m2.operation = 'MULTIPLY_ADD'
    m2.location = (-650, -600)
    L.new(m1.outputs['Value'], m2.inputs[0])
    m2.inputs[1].default_value = 2 * math.pi
    L.new(ph.outputs['Attribute'], m2.inputs[2])
    m3 = N.new('ShaderNodeMath')
    m3.operation = 'SINE'
    m3.location = (-500, -600)
    L.new(m2.outputs['Value'], m3.inputs[0])
    m4 = N.new('ShaderNodeMath')
    m4.operation = 'MULTIPLY'
    m4.location = (-350, -600)
    L.new(m3.outputs['Value'], m4.inputs[0])
    L.new(gi.outputs['Ampiezza'], m4.inputs[1])
    cx = N.new('ShaderNodeCombineXYZ')
    cx.location = (-200, -600)
    L.new(m4.outputs['Value'], cx.inputs['X'])
    sw = N.new('FunctionNodeEulerToRotation')
    sw.location = (-50, -600)
    L.new(cx.outputs['Vector'], sw.inputs['Euler'])
    rr = N.new('FunctionNodeRotateRotation')
    rr.location = (100, -300)
    rr.rotation_space = 'LOCAL'
    L.new(e2r.outputs['Rotation'], rr.inputs['Rotation'])
    L.new(sw.outputs['Rotation'], rr.inputs['Rotate By'])

    scl = N.new('GeometryNodeInputNamedAttribute')
    scl.data_type = 'FLOAT'
    scl.inputs['Name'].default_value = 'scl'
    scl.location = (-1000, 250)
    ms = N.new('ShaderNodeMath')
    ms.operation = 'MULTIPLY'
    ms.location = (-800, 250)
    L.new(scl.outputs['Attribute'], ms.inputs[0])
    L.new(gi.outputs['Scala'], ms.inputs[1])

    oi = N.new('GeometryNodeObjectInfo')
    oi.location = (-800, 450)
    oi.transform_space = 'ORIGINAL'
    oi.inputs['As Instance'].default_value = True
    L.new(gi.outputs['Oggetto'], oi.inputs['Object'])

    ip = N.new('GeometryNodeInstanceOnPoints')
    ip.location = (350, 0)
    L.new(gi.outputs['Geometry'], ip.inputs['Points'])
    L.new(oi.outputs['Geometry'], ip.inputs['Instance'])
    L.new(rr.outputs['Rotation'], ip.inputs['Rotation'])
    L.new(ms.outputs['Value'], ip.inputs['Scale'])
    L.new(ip.outputs['Instances'], go.inputs['Geometry'])
    return ng


def socket_id(ng, name):
    for it in ng.interface.items_tree:
        if getattr(it, 'in_out', None) == 'INPUT' and it.name == name:
            return it.identifier
    raise KeyError(name)


def set_input(mod, name, value):
    """Valore di un ingresso del modificatore (Blender 5.x: mod.properties.inputs; 4.x: proprietà ID)."""
    ident = socket_id(mod.node_group, name)
    props = getattr(mod, 'properties', None)
    if props is not None and hasattr(props, 'inputs'):
        getattr(props.inputs, ident).value = value
    else:
        mod[ident] = value


def get_input(mod, name):
    ident = socket_id(mod.node_group, name)
    props = getattr(mod, 'properties', None)
    if props is not None and hasattr(props, 'inputs'):
        return getattr(props.inputs, ident).value
    return mod[ident]


def add_instancer(points_ob, inst_ob, scale=1.0, amp=0.0, freq=1.0):
    ng = instancer()
    m = points_ob.modifiers.new('istanze', 'NODES')
    m.node_group = ng
    set_input(m, 'Oggetto', inst_ob)
    set_input(m, 'Scala', scale)
    set_input(m, 'Ampiezza', amp)
    set_input(m, 'Frequenza', freq)
    return m


def _riposo(N, L, geo, x=-2000, y=-900):
    """Salva la posizione a riposo di ogni punto nell'attributo 'riposo' (solo se non c'è già, cioè al primo
    modificatore che deforma): i materiali di superficie la usano come coordinate, così le trame restano
    attaccate al tessuto quando il corpo si piega o si allunga invece di scorrergli sopra."""
    na = N.new('GeometryNodeInputNamedAttribute')
    na.location = (x, y)
    na.data_type = 'FLOAT_VECTOR'
    na.inputs['Name'].default_value = 'riposo'
    pos = N.new('GeometryNodeInputPosition')
    pos.location = (x, y - 150)
    sw = N.new('GeometryNodeSwitch')
    sw.location = (x + 200, y)
    sw.input_type = 'VECTOR'
    L.new(na.outputs['Exists'], sw.inputs['Switch'])
    L.new(pos.outputs['Position'], sw.inputs['False'])
    L.new(na.outputs['Attribute'], sw.inputs['True'])
    st = N.new('GeometryNodeStoreNamedAttribute')
    st.location = (x + 400, y)
    st.data_type = 'FLOAT_VECTOR'
    st.domain = 'POINT'
    st.inputs['Name'].default_value = 'riposo'
    L.new(geo, st.inputs['Geometry'])
    L.new(sw.outputs['Output'], st.inputs['Value'])
    return st.outputs['Geometry']


# ----------------------------------------------------------------------------- flessione a onda (code, corpi)
def wave_bend(n_seg=96):
    """Piega un corpo allungato lungo il suo asse come una catena inestensibile: la curvatura è un'onda che corre
    dalla base verso la punta, con ampiezza crescente. L'asse va dalla quota Base verso -Y per Lunghezza µm; ogni
    sezione resta perpendicolare all'asse piegato (non è un semplice spostamento laterale). La piega è nel piano
    X-Y (laterale), come il battito della coda della cercaria.
    Angolo: ampiezza della curvatura in radianti (angolo massimo approssimativo); Fase: radianti; Velocità: rad/s,
    fa correre l'onda col tempo della scena (fase effettiva = Fase + Velocità · secondi; 2π·3 = tre battiti al
    secondo); Ricciolo: piega fissa totale in radianti (code arrotolate, vermi che si incurvano)."""
    name = 'Flessione a onda'
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    _sock(ng, 'Geometry', 'NodeSocketGeometry')
    _sock(ng, 'Base', 'NodeSocketFloat', default=0.0)
    _sock(ng, 'Lunghezza', 'NodeSocketFloat', default=100.0, minv=1e-3)
    _sock(ng, 'Angolo', 'NodeSocketFloat', default=0.6)
    _sock(ng, "Lunghezza d'onda", 'NodeSocketFloat', default=100.0, minv=1e-3)
    _sock(ng, 'Fase', 'NodeSocketFloat', default=0.0)
    _sock(ng, 'Velocità', 'NodeSocketFloat', default=0.0)
    _sock(ng, 'Ricciolo', 'NodeSocketFloat', default=0.0)
    _sock(ng, 'Inviluppo', 'NodeSocketFloat', default=0.25, minv=0.0, maxv=1.0)
    _sock(ng, 'Geometry', 'NodeSocketGeometry', in_out='OUTPUT')
    N = ng.nodes
    L = ng.links

    def node(kind, x, y, **props):
        n = N.new(kind)
        n.location = (x, y)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def math_(op, a, b=None, x=0, y=0, c=None):
        n = node('ShaderNodeMath', x, y, operation=op)
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    gi = node('NodeGroupInput', -2600, 0)
    go = node('NodeGroupOutput', 1400, 0)
    Base, Len = gi.outputs['Base'], gi.outputs['Lunghezza']

    # asse a riposo: segmento da (0, Base, 0) a (0, Base - Len, 0), diviso in n_seg tratti
    p0 = node('ShaderNodeCombineXYZ', -2300, 300)
    L.new(Base, p0.inputs['Y'])
    yend = math_('SUBTRACT', Base, Len, -2450, 150)
    p1 = node('ShaderNodeCombineXYZ', -2300, 150)
    L.new(yend, p1.inputs['Y'])
    line = node('GeometryNodeCurvePrimitiveLine', -2100, 250)
    L.new(p0.outputs['Vector'], line.inputs['Start'])
    L.new(p1.outputs['Vector'], line.inputs['End'])
    res = node('GeometryNodeResampleCurve', -1900, 250)
    res.inputs['Mode'].default_value = 'Count'
    res.inputs['Count'].default_value = n_seg + 1
    L.new(line.outputs['Curve'], res.inputs['Curve'])

    # curvatura nei punti dell'asse: k(u) = A·2π/λ · inv(u) · sin(Fase − 2π u/λ) + Ricciolo/Len
    idx = node('GeometryNodeInputIndex', -2300, -200)
    ds = math_('DIVIDE', Len, float(n_seg), -2300, -350)
    u = math_('MULTIPLY', idx.outputs['Index'], ds, -2100, -250)
    lam = gi.outputs["Lunghezza d'onda"]
    k = math_('DIVIDE', 2 * math.pi, lam, -2100, -450)
    ku = math_('MULTIPLY', u, k, -1950, -300)
    st = node('GeometryNodeInputSceneTime', -2300, -750)
    fase = math_('MULTIPLY_ADD', gi.outputs['Velocità'], st.outputs['Seconds'], -2100, -750, c=gi.outputs['Fase'])
    arg = math_('SUBTRACT', fase, ku, -1800, -300)
    sn = math_('SINE', arg, None, -1650, -300)
    frac = math_('DIVIDE', u, Len, -1950, -550)
    inv = node('ShaderNodeMix', -1800, -600)            # inviluppo: Inviluppo alla base, 1 in punta
    inv.data_type = 'FLOAT'
    L.new(frac, inv.inputs['Factor'])
    L.new(gi.outputs['Inviluppo'], inv.inputs[2])
    inv.inputs[3].default_value = 1.0
    amp = math_('MULTIPLY', gi.outputs['Angolo'], k, -1650, -450)
    kap = math_('MULTIPLY', sn, amp, -1500, -350)
    kap = math_('MULTIPLY', kap, inv.outputs['Result'], -1350, -350)
    curl = math_('DIVIDE', gi.outputs['Ricciolo'], Len, -1500, -600)
    kap = math_('ADD', kap, curl, -1200, -400)
    dth = math_('MULTIPLY', kap, ds, -1050, -400)
    acc = node('GeometryNodeAccumulateField', -900, -400, data_type='FLOAT', domain='POINT')
    L.new(dth, acc.inputs['Value'])
    th = acc.outputs['Trailing']                          # angolo nel punto i = somma dei tratti precedenti
    sx = math_('SINE', th, None, -700, -300)
    cy = math_('COSINE', th, None, -700, -450)
    ncy = math_('MULTIPLY', cy, -1.0, -550, -450)
    step = node('ShaderNodeCombineXYZ', -400, -350)
    L.new(sx, step.inputs['X'])
    L.new(ncy, step.inputs['Y'])
    stp = node('ShaderNodeVectorMath', -250, -350, operation='SCALE')
    L.new(step.outputs['Vector'], stp.inputs[0])
    L.new(ds, stp.inputs['Scale'])
    acc2 = node('GeometryNodeAccumulateField', -100, -350, data_type='FLOAT_VECTOR', domain='POINT')
    L.new(stp.outputs['Vector'], acc2.inputs['Value'])
    pos = node('ShaderNodeVectorMath', 50, -250, operation='ADD')
    L.new(acc2.outputs['Trailing'], pos.inputs[0])
    L.new(p0.outputs['Vector'], pos.inputs[1])
    sp_curve = node('GeometryNodeSetPosition', 200, 100)
    L.new(res.outputs['Curve'], sp_curve.inputs['Geometry'])
    L.new(pos.outputs['Vector'], sp_curve.inputs['Position'])

    # ogni vertice va nel punto dell'asse piegato alla sua distanza dalla base, con la sua sezione girata
    P = node('GeometryNodeInputPosition', -400, 600)
    sep = node('ShaderNodeSeparateXYZ', -250, 600)
    L.new(P.outputs['Position'], sep.inputs['Vector'])
    du = math_('SUBTRACT', Base, sep.outputs['Y'], -50, 700)
    du = math_('MINIMUM', du, Len, 100, 700)
    du = math_('MAXIMUM', du, 0.0, 250, 700)
    smp = node('GeometryNodeSampleCurve', 450, 450, mode='LENGTH', data_type='FLOAT')
    L.new(sp_curve.outputs['Geometry'], smp.inputs['Curves'])
    L.new(du, smp.inputs['Length'])
    st = node('ShaderNodeSeparateXYZ', 650, 350)
    L.new(smp.outputs['Tangent'], st.inputs['Vector'])
    nty = math_('MULTIPLY', st.outputs['Y'], -1.0, 800, 350)
    lat = node('ShaderNodeCombineXYZ', 950, 350)
    L.new(nty, lat.inputs['X'])
    L.new(st.outputs['X'], lat.inputs['Y'])
    latn = node('ShaderNodeVectorMath', 1050, 350, operation='NORMALIZE')
    L.new(lat.outputs['Vector'], latn.inputs[0])
    lx = node('ShaderNodeVectorMath', 1150, 450, operation='SCALE')
    L.new(latn.outputs['Vector'], lx.inputs[0])
    L.new(sep.outputs['X'], lx.inputs['Scale'])
    zz = node('ShaderNodeCombineXYZ', 950, 600)
    L.new(sep.outputs['Z'], zz.inputs['Z'])
    a1 = node('ShaderNodeVectorMath', 1150, 650, operation='ADD')
    L.new(smp.outputs['Position'], a1.inputs[0])
    L.new(zz.outputs['Vector'], a1.inputs[1])
    a2 = node('ShaderNodeVectorMath', 1250, 550, operation='ADD')
    L.new(a1.outputs['Vector'], a2.inputs[0])
    L.new(lx.outputs['Vector'], a2.inputs[1])
    sel = node('FunctionNodeCompare', 450, 800, data_type='FLOAT', operation='LESS_THAN')
    L.new(sep.outputs['Y'], sel.inputs['A'])
    L.new(Base, sel.inputs['B'])
    spm = node('GeometryNodeSetPosition', 1300, 100)
    L.new(_riposo(N, L, gi.outputs['Geometry']), spm.inputs['Geometry'])
    L.new(sel.outputs['Result'], spm.inputs['Selection'])
    L.new(a2.outputs['Vector'], spm.inputs['Position'])
    L.new(spm.outputs['Geometry'], go.inputs['Geometry'])
    return ng


def add_wave(ob, base, length, angle=0.6, wavelength=None, phase=0.0, curl=0.0, envelope=0.25, speed=0.0):
    m = ob.modifiers.new('onda', 'NODES')
    m.node_group = wave_bend()
    set_input(m, 'Base', base)
    set_input(m, 'Lunghezza', length)
    set_input(m, 'Angolo', angle)
    set_input(m, "Lunghezza d'onda", wavelength or length)
    set_input(m, 'Fase', phase)
    set_input(m, 'Velocità', speed)
    set_input(m, 'Ricciolo', curl)
    set_input(m, 'Inviluppo', envelope)
    return m


# ----------------------------------------------------------------------------- contrazioni (vermi, sacchi)
def body_deform():
    """Deforma un corpo allungato lungo Y senza piegarlo:
    - Peristalsi: la sezione (X, Z) si allarga e si stringe con un'onda lungo Y,
      fattore 1 + Peristalsi · sin(2π y / Passo − Fase peristalsi);
    - Allungamento: la parte davanti a Inizio allungamento (y > y0) si allunga di un fattore 1 + Allungamento
      (negativo: si accorcia), con un raccordo lungo Raccordo µm; la sezione cambia in modo da tenere il volume;
    - Increspatura: i margini laterali salgono e scendono di Increspatura µm con Onde onde attorno al Centro,
      che corrono con Fase increspatura; conta solo oltre il 40 % della Semilarghezza (margini dei vermi piatti).
    Le fasi si animano con le chiavi (nessun tempo interno)."""
    name = 'Contrazioni del corpo'
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    _sock(ng, 'Geometry', 'NodeSocketGeometry')
    _sock(ng, 'Peristalsi', 'NodeSocketFloat', default=0.0)
    _sock(ng, 'Passo', 'NodeSocketFloat', default=100.0, minv=1e-3)
    _sock(ng, 'Fase peristalsi', 'NodeSocketFloat', default=0.0)
    _sock(ng, 'Inizio allungamento', 'NodeSocketFloat', default=0.0)
    _sock(ng, 'Raccordo', 'NodeSocketFloat', default=10.0, minv=1e-3)
    _sock(ng, 'Allungamento', 'NodeSocketFloat', default=0.0, minv=-0.6)
    _sock(ng, 'Increspatura', 'NodeSocketFloat', default=0.0)
    _sock(ng, 'Onde', 'NodeSocketFloat', default=8.0)
    _sock(ng, 'Fase increspatura', 'NodeSocketFloat', default=0.0)
    _sock(ng, 'Centro', 'NodeSocketFloat', default=0.0)
    _sock(ng, 'Semilarghezza', 'NodeSocketFloat', default=100.0, minv=1e-3)
    _sock(ng, 'Geometry', 'NodeSocketGeometry', in_out='OUTPUT')
    N = ng.nodes
    L = ng.links

    def node(kind, x, y, **props):
        n = N.new(kind)
        n.location = (x, y)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def m(op, a, b=None, c=None, x=0, y=0):
        n = node('ShaderNodeMath', x, y, operation=op)
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    gi = node('NodeGroupInput', -1800, 0)
    go = node('NodeGroupOutput', 800, 0)
    g = gi.outputs
    P = node('GeometryNodeInputPosition', -1800, 500)
    sep = node('ShaderNodeSeparateXYZ', -1600, 500)
    L.new(P.outputs['Position'], sep.inputs['Vector'])
    X, Y, Z = sep.outputs['X'], sep.outputs['Y'], sep.outputs['Z']

    # peristalsi
    a = m('DIVIDE', Y, g['Passo'], x=-1400, y=300)
    a = m('MULTIPLY', a, 2 * math.pi, x=-1250, y=300)
    a = m('SUBTRACT', a, g['Fase peristalsi'], x=-1100, y=300)
    a = m('SINE', a, x=-950, y=300)
    fp = m('MULTIPLY_ADD', a, g['Peristalsi'], 1.0, x=-800, y=300)

    # allungamento della parte anteriore: xn = (y - y0) / d; w = smoothstep; spostamento e · d · ∫w
    xn = m('DIVIDE', m('SUBTRACT', Y, g['Inizio allungamento'], x=-1400, y=0), g['Raccordo'], x=-1250, y=0)
    xc = m('MINIMUM', m('MAXIMUM', xn, 0.0, x=-1100, y=0), 1.0, x=-950, y=0)
    x3 = m('POWER', xc, 3.0, x=-800, y=60)
    x4 = m('POWER', xc, 4.0, x=-800, y=-60)
    integ = m('MULTIPLY_ADD', x4, -0.5, x3, x=-650, y=0)
    oltre = m('MAXIMUM', m('SUBTRACT', xn, 1.0, x=-950, y=-150), 0.0, x=-800, y=-150)
    integ = m('ADD', integ, oltre, x=-500, y=0)
    dy = m('MULTIPLY', m('MULTIPLY', integ, g['Raccordo'], x=-350, y=0), g['Allungamento'], x=-200, y=0)
    w = m('MULTIPLY', m('MULTIPLY', xc, xc, x=-650, y=-250), m('MULTIPLY_ADD', xc, -2.0, 3.0, x=-650, y=-350),
          x=-500, y=-300)
    st = m('MULTIPLY_ADD', w, g['Allungamento'], 1.0, x=-350, y=-300)
    st = m('INVERSE_SQRT', m('MAXIMUM', st, 0.2, x=-200, y=-300), x=-50, y=-300)
    rad = m('MULTIPLY', fp, st, x=100, y=200)

    # increspatura dei margini
    th = m('ARCTAN2', X, m('SUBTRACT', Y, g['Centro'], x=-1400, y=-600), x=-1250, y=-600)
    s = m('SINE', m('SUBTRACT', m('MULTIPLY', th, g['Onde'], x=-1100, y=-600), g['Fase increspatura'],
                    x=-950, y=-600), x=-800, y=-600)
    q = m('DIVIDE', m('ABSOLUTE', X, x=-1100, y=-800), g['Semilarghezza'], x=-950, y=-800)
    q = m('MINIMUM', m('MAXIMUM', m('DIVIDE', m('SUBTRACT', q, 0.4, x=-800, y=-800), 0.6, x=-650, y=-800),
                       0.0, x=-500, y=-800), 1.0, x=-350, y=-800)
    q = m('MULTIPLY', m('MULTIPLY', q, q, x=-200, y=-800), m('MULTIPLY_ADD', q, -2.0, 3.0, x=-200, y=-900),
          x=-50, y=-850)
    dz = m('MULTIPLY', m('MULTIPLY', s, q, x=100, y=-700), g['Increspatura'], x=250, y=-700)

    nx = m('MULTIPLY', X, rad, x=300, y=300)
    ny = m('ADD', Y, dy, x=300, y=100)
    nz = m('MULTIPLY_ADD', Z, rad, dz, x=400, y=-300)
    cmb = node('ShaderNodeCombineXYZ', 550, 200)
    L.new(nx, cmb.inputs['X'])
    L.new(ny, cmb.inputs['Y'])
    L.new(nz, cmb.inputs['Z'])
    sp = node('GeometryNodeSetPosition', 650, 0)
    L.new(_riposo(N, L, gi.outputs['Geometry']), sp.inputs['Geometry'])
    L.new(cmb.outputs['Vector'], sp.inputs['Position'])
    L.new(sp.outputs['Geometry'], go.inputs['Geometry'])
    return ng


def add_deform(ob, first=True, **inputs):
    """Aggiunge il modificatore 'contrazioni' (prima degli altri, se first) e ne imposta gli ingressi."""
    mo = ob.modifiers.new('contrazioni', 'NODES')
    mo.node_group = body_deform()
    for k, v in inputs.items():
        set_input(mo, k, v)
    if first and len(ob.modifiers) > 1:
        ob.modifiers.move(len(ob.modifiers) - 1, 0)
    return mo


def poro():
    """Apre un poro nella parete di un sacco: i punti attorno all'asse del poro (centro C, direzione N, nel sistema
    dell'oggetto) si spostano di lato, nel piano perpendicolare a N, dalla distanza r all'asse a sqrt(r² + R²):
    nasce un foro di raggio Raggio con il bordo raccolto attorno, e le due facce della parete si aprono insieme.
    L'effetto cala lontano dal poro: di lato con exp(-(r / 4R)²), lungo N con exp(-(dn / Profondità)²). Con Raggio 0
    non cambia nulla. Il raggio si anima con le chiavi."""
    name = 'Poro che si apre'
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    _sock(ng, 'Geometry', 'NodeSocketGeometry')
    for k in ('Cx', 'Cy', 'Cz', 'Nx', 'Ny'):
        _sock(ng, k, 'NodeSocketFloat', default=0.0)
    _sock(ng, 'Nz', 'NodeSocketFloat', default=1.0)
    _sock(ng, 'Raggio', 'NodeSocketFloat', default=0.0, minv=0.0)
    _sock(ng, 'Profondità', 'NodeSocketFloat', default=50.0, minv=1e-3)
    _sock(ng, 'Geometry', 'NodeSocketGeometry', in_out='OUTPUT')
    N = ng.nodes
    L = ng.links

    def node(kind, x, y, **props):
        n = N.new(kind)
        n.location = (x, y)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def m(op, a, b=None, c=None, x=0, y=0):
        n = node('ShaderNodeMath', x, y, operation=op)
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    gi = node('NodeGroupInput', -1800, 0)
    go = node('NodeGroupOutput', 900, 0)
    g = gi.outputs
    P = node('GeometryNodeInputPosition', -1800, 500)
    sep = node('ShaderNodeSeparateXYZ', -1600, 500)
    L.new(P.outputs['Position'], sep.inputs['Vector'])
    dx = m('SUBTRACT', sep.outputs['X'], g['Cx'], x=-1400, y=600)
    dy = m('SUBTRACT', sep.outputs['Y'], g['Cy'], x=-1400, y=450)
    dz = m('SUBTRACT', sep.outputs['Z'], g['Cz'], x=-1400, y=300)
    dn = m('ADD', m('MULTIPLY', dx, g['Nx'], x=-1250, y=600),
           m('ADD', m('MULTIPLY', dy, g['Ny'], x=-1250, y=450), m('MULTIPLY', dz, g['Nz'], x=-1250, y=300),
             x=-1100, y=400), x=-950, y=500)
    tx = m('MULTIPLY_ADD', dn, m('MULTIPLY', g['Nx'], -1.0, x=-950, y=700), dx, x=-800, y=650)
    ty = m('MULTIPLY_ADD', dn, m('MULTIPLY', g['Ny'], -1.0, x=-950, y=350), dy, x=-800, y=450)
    tz = m('MULTIPLY_ADD', dn, m('MULTIPLY', g['Nz'], -1.0, x=-950, y=200), dz, x=-800, y=250)
    r2 = m('ADD', m('MULTIPLY', tx, tx, x=-650, y=650),
           m('ADD', m('MULTIPLY', ty, ty, x=-650, y=450), m('MULTIPLY', tz, tz, x=-650, y=250), x=-500, y=350),
           x=-350, y=500)
    r = m('SQRT', r2, x=-200, y=500)
    R = g['Raggio']
    nuovo = m('SQRT', m('MULTIPLY_ADD', R, R, r2, x=-200, y=300), x=-50, y=300)
    k = m('DIVIDE', m('SUBTRACT', nuovo, r, x=100, y=300), m('MAXIMUM', r, 1e-3, x=100, y=150), x=250, y=250)
    lat = m('DIVIDE', r, m('MULTIPLY_ADD', R, 4.0, 1e-3, x=-50, y=0), x=100, y=0)
    lon = m('DIVIDE', dn, g['Profondità'], x=100, y=-150)
    ga = m('EXPONENT', m('MULTIPLY', m('ADD', m('MULTIPLY', lat, lat, x=250, y=0), m('MULTIPLY', lon, lon, x=250, y=-150),
                                       x=400, y=-50), -1.0, x=550, y=-50), x=700, y=-50)
    f = m('MULTIPLY', k, ga, x=700, y=200)
    cmb = node('ShaderNodeCombineXYZ', 750, 450)
    L.new(m('MULTIPLY', tx, f, x=600, y=650), cmb.inputs['X'])
    L.new(m('MULTIPLY', ty, f, x=600, y=500), cmb.inputs['Y'])
    L.new(m('MULTIPLY', tz, f, x=600, y=350), cmb.inputs['Z'])
    sp = node('GeometryNodeSetPosition', 850, 0)
    L.new(gi.outputs['Geometry'], sp.inputs['Geometry'])
    L.new(cmb.outputs['Vector'], sp.inputs['Offset'])
    L.new(sp.outputs['Geometry'], go.inputs['Geometry'])
    return ng


def add_poro(ob, centro, normale, profondita=50.0):
    """Aggiunge il modificatore 'poro' (in fondo alla pila) con centro e direzione nel sistema dell'oggetto."""
    mo = ob.modifiers.new('poro', 'NODES')
    mo.node_group = poro()
    n = [float(v) for v in normale]
    ln = math.sqrt(sum(v * v for v in n)) or 1.0
    for k, v in zip(('Cx', 'Cy', 'Cz', 'Nx', 'Ny', 'Nz'), list(centro) + [v / ln for v in n]):
        set_input(mo, k, float(v))
    set_input(mo, 'Profondità', float(profondita))
    set_input(mo, 'Raggio', 0.0)
    return mo
