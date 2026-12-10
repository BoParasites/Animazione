"""Materiali Cycles (funzionano anche in EEVEE, con resa più povera dei volumi).

Il tessuto vivo di questi stadi è quasi trasparente: superficie rifrangente (indice ~1,38) più un volume che
diffonde poco. Gli organi interni sono solo volume (nessuna superficie), così si vedono attraverso il corpo senza
rifrazioni doppie. Densità in 1/µm: una densità d su uno spessore s dà una profondità ottica d·s.
"""
import bpy

# Gli organismi sono in acqua: conta l'indice relativo (tessuto ~1,38 / acqua 1,333 ≈ 1,04), quindi i riflessi
# sono deboli tranne di taglio. Gli indici passati alle funzioni sono assoluti; qui si dividono per l'acqua.
WATER = 1.333


def _set(node, name, value):
    s = node.inputs.get(name)
    if s is not None:
        s.default_value = value
    return s


def _new(name):
    m = bpy.data.materials.get(name)
    if m is not None:
        bpy.data.materials.remove(m)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    out.location = (600, 0)
    out.target = 'ALL'
    return m, nt, out


def rgb(c, a=1.0):
    return (c[0], c[1], c[2], a)


def _granules(nt, scale_um, contrast, loc=(-600, -300), offset=0.0):
    """Maschera di granuli (Voronoi in coordinate dell'oggetto, in µm): 1 vicino al centro dei granuli."""
    tc = nt.nodes.new('ShaderNodeTexCoord')
    tc.location = (loc[0] - 400, loc[1])
    mp = nt.nodes.new('ShaderNodeMapping')
    mp.location = (loc[0] - 200, loc[1])
    k = 1.0 / scale_um
    mp.inputs['Scale'].default_value = (k, k, k)
    mp.inputs['Location'].default_value = (offset, offset * 0.7, offset * 0.3)
    nt.links.new(tc.outputs['Object'], mp.inputs['Vector'])
    vo = nt.nodes.new('ShaderNodeTexVoronoi')
    vo.location = loc
    vo.feature = 'F1'
    vo.distance = 'EUCLIDEAN'
    _set(vo, 'Randomness', 1.0)
    nt.links.new(mp.outputs['Vector'], vo.inputs['Vector'])
    mr = nt.nodes.new('ShaderNodeMapRange')
    mr.location = (loc[0] + 200, loc[1])
    mr.inputs['From Min'].default_value = 0.0
    mr.inputs['From Max'].default_value = 0.45
    mr.inputs['To Min'].default_value = contrast
    mr.inputs['To Max'].default_value = 0.0
    nt.links.new(vo.outputs['Distance'], mr.inputs['Value'])
    return mr.outputs['Result']


def _cells(nt, size_um, floor, loc=(-600, 200), offset=0.0):
    """Trama di cellule accostate (Voronoi, distanza dal bordo): 1 dentro le cellule, floor sulle pareti."""
    tc = nt.nodes.new('ShaderNodeTexCoord')
    tc.location = (loc[0] - 400, loc[1])
    mp = nt.nodes.new('ShaderNodeMapping')
    mp.location = (loc[0] - 200, loc[1])
    k = 1.0 / size_um
    mp.inputs['Scale'].default_value = (k, k, k)
    mp.inputs['Location'].default_value = (offset, -offset, 0.5 * offset)
    nt.links.new(tc.outputs['Object'], mp.inputs['Vector'])
    vo = nt.nodes.new('ShaderNodeTexVoronoi')
    vo.location = loc
    vo.feature = 'DISTANCE_TO_EDGE'
    nt.links.new(mp.outputs['Vector'], vo.inputs['Vector'])
    mr = nt.nodes.new('ShaderNodeMapRange')
    mr.location = (loc[0] + 200, loc[1])
    mr.inputs['From Min'].default_value = 0.0
    mr.inputs['From Max'].default_value = 0.12
    mr.inputs['To Min'].default_value = floor
    mr.inputs['To Max'].default_value = 1.0
    nt.links.new(vo.outputs['Distance'], mr.inputs['Value'])
    return mr.outputs['Result']


def _mottle(nt, size_um, amount, loc=(-600, 600), offset=0.0):
    """Chiazze a scala cellulare: ogni cella di Voronoi ha una densità a caso in [1-amount, 1+amount]."""
    tc = nt.nodes.new('ShaderNodeTexCoord')
    tc.location = (loc[0] - 400, loc[1])
    mp = nt.nodes.new('ShaderNodeMapping')
    mp.location = (loc[0] - 200, loc[1])
    k = 1.0 / size_um
    mp.inputs['Scale'].default_value = (k, k, k)
    mp.inputs['Location'].default_value = (0.37 * offset, 1.1 * offset, -offset)
    nt.links.new(tc.outputs['Object'], mp.inputs['Vector'])
    vo = nt.nodes.new('ShaderNodeTexVoronoi')
    vo.location = loc
    vo.feature = 'F1'
    nt.links.new(mp.outputs['Vector'], vo.inputs['Vector'])
    sep = nt.nodes.new('ShaderNodeSeparateColor')
    sep.location = (loc[0] + 180, loc[1])
    nt.links.new(vo.outputs['Color'], sep.inputs['Color'])
    mr = nt.nodes.new('ShaderNodeMapRange')
    mr.location = (loc[0] + 360, loc[1])
    mr.inputs['To Min'].default_value = 1.0 - amount
    mr.inputs['To Max'].default_value = 1.0 + amount
    nt.links.new(sep.outputs[0], mr.inputs['Value'])
    return mr.outputs['Result']


def _density(nt, vol, density, granules=None, cells=None, offset=0.0, mottle=None):
    """Densità del volume: costante, oppure modulata da granuli (granules=(µm, contrasto)), da una trama di
    cellule (cells=(µm, densità relativa sulle pareti)) e da chiazze (mottle=(µm, ampiezza))."""
    src = None
    if granules:
        g = _granules(nt, granules[0], granules[1], offset=offset)
        mul = nt.nodes.new('ShaderNodeMath')
        mul.location = (0, -300)
        mul.operation = 'MULTIPLY_ADD'
        nt.links.new(g, mul.inputs[0])
        mul.inputs[1].default_value = density
        mul.inputs[2].default_value = density
        src = mul.outputs['Value']
    if cells:
        c = _cells(nt, cells[0], cells[1], offset=offset + 1.3)
        mul = nt.nodes.new('ShaderNodeMath')
        mul.location = (0, -100)
        mul.operation = 'MULTIPLY'
        nt.links.new(c, mul.inputs[0])
        if src is None:
            mul.inputs[1].default_value = density
        else:
            nt.links.new(src, mul.inputs[1])
        src = mul.outputs['Value']
    if mottle:
        c = _mottle(nt, mottle[0], mottle[1], offset=offset + 2.1)
        mul = nt.nodes.new('ShaderNodeMath')
        mul.location = (0, 100)
        mul.operation = 'MULTIPLY'
        nt.links.new(c, mul.inputs[0])
        if src is None:
            mul.inputs[1].default_value = density
        else:
            nt.links.new(src, mul.inputs[1])
        src = mul.outputs['Value']
    if src is None:
        _set(vol, 'Density', density)
    else:
        nt.links.new(src, vol.inputs['Density'])


def _clear_surface(nt, tint=(1, 1, 1), ior=1.38, roughness=0.2, gloss=1.0, scatter=0.0,
                   scatter_color=(1, 1, 1), loc=(0, 200)):
    """Superficie che lascia passare la luce senza deviarla (anche le ombre: l'interno resta illuminato) e
    riflette secondo Fresnel: bordi lucidi controluce, come il contorno brillante in campo scuro."""
    x, y = loc
    fr = nt.nodes.new('ShaderNodeFresnel')
    fr.location = (x - 400, y + 150)
    fr.inputs['IOR'].default_value = max(1.001, ior / WATER)
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    tr.location = (x - 400, y)
    tr.inputs['Color'].default_value = rgb(tint)
    gl = nt.nodes.new('ShaderNodeBsdfGlossy')
    gl.location = (x - 400, y - 150)
    gl.inputs['Roughness'].default_value = roughness
    gl.inputs['Color'].default_value = (gloss, gloss, gloss, 1)
    mx = nt.nodes.new('ShaderNodeMixShader')
    mx.location = (x - 150, y)
    nt.links.new(fr.outputs['Fac'], mx.inputs['Fac'])
    nt.links.new(tr.outputs['BSDF'], mx.inputs[1])
    nt.links.new(gl.outputs['BSDF'], mx.inputs[2])
    out = mx.outputs['Shader']
    if scatter > 0:
        df = nt.nodes.new('ShaderNodeBsdfTranslucent')
        df.location = (x - 150, y - 200)
        df.inputs['Color'].default_value = rgb(scatter_color)
        m2 = nt.nodes.new('ShaderNodeMixShader')
        m2.location = (x + 50, y)
        m2.inputs['Fac'].default_value = scatter
        nt.links.new(out, m2.inputs[1])
        nt.links.new(df.outputs['BSDF'], m2.inputs[2])
        out = m2.outputs['Shader']
    return out


def riposo(nt, loc=(-1100, 0)):
    """Coordinate dell'oggetto a riposo (attributo 'riposo', vedi gn._riposo): per le trame di superficie dei
    corpi che si deformano. Nei volumi non c'è: lì restano le coordinate dell'oggetto."""
    a = nt.nodes.new('ShaderNodeAttribute')
    a.location = loc
    a.attribute_type = 'GEOMETRY'
    a.attribute_name = 'riposo'
    return a.outputs['Vector']


def bande(nt, periodo, contrasto, asse='Y', loc=(-300, 700)):
    """Strie trasversali (muscoli della coda, anelli): 1 - contrasto · (½ + ½ sin(2π·coord/periodo))², sulle
    coordinate a riposo."""
    x, y = loc
    sp = nt.nodes.new('ShaderNodeSeparateXYZ')
    sp.location = (x - 600, y)
    nt.links.new(riposo(nt, (x - 800, y)), sp.inputs['Vector'])
    m1 = nt.nodes.new('ShaderNodeMath')
    m1.operation = 'MULTIPLY'
    m1.location = (x - 450, y)
    nt.links.new(sp.outputs[asse], m1.inputs[0])
    m1.inputs[1].default_value = 2 * 3.141592653589793 / periodo
    s1 = nt.nodes.new('ShaderNodeMath')
    s1.operation = 'SINE'
    s1.location = (x - 300, y)
    nt.links.new(m1.outputs[0], s1.inputs[0])
    m2 = nt.nodes.new('ShaderNodeMath')
    m2.operation = 'MULTIPLY_ADD'
    m2.location = (x - 150, y)
    nt.links.new(s1.outputs[0], m2.inputs[0])
    m2.inputs[1].default_value = 0.5
    m2.inputs[2].default_value = 0.5
    p2 = nt.nodes.new('ShaderNodeMath')
    p2.operation = 'POWER'
    p2.location = (x, y)
    nt.links.new(m2.outputs[0], p2.inputs[0])
    p2.inputs[1].default_value = 2.0
    m3 = nt.nodes.new('ShaderNodeMath')
    m3.operation = 'MULTIPLY_ADD'
    m3.location = (x + 150, y)
    nt.links.new(p2.outputs[0], m3.inputs[0])
    m3.inputs[1].default_value = -contrasto
    m3.inputs[2].default_value = 1.0
    return m3.outputs[0]


def _rim(nt, base, strength, color, wmax=0.35, loc=(250, 350), fattore=None):
    """Strato sottile che diffonde (tegumento): visto di taglio lo attraversa un cammino più lungo (∝ 1/cos),
    quindi i contorni si illuminano. Mescola una diffusione traslucida con peso strength/|cos|."""
    x, y = loc
    geo = nt.nodes.new('ShaderNodeNewGeometry')
    geo.location = (x - 600, y)
    dot = nt.nodes.new('ShaderNodeVectorMath')
    dot.operation = 'DOT_PRODUCT'
    dot.location = (x - 420, y)
    nt.links.new(geo.outputs['Normal'], dot.inputs[0])
    nt.links.new(geo.outputs['Incoming'], dot.inputs[1])
    ab = nt.nodes.new('ShaderNodeMath')
    ab.operation = 'ABSOLUTE'
    ab.location = (x - 260, y)
    nt.links.new(dot.outputs['Value'], ab.inputs[0])
    mx = nt.nodes.new('ShaderNodeMath')
    mx.operation = 'MAXIMUM'
    mx.location = (x - 120, y)
    nt.links.new(ab.outputs['Value'], mx.inputs[0])
    mx.inputs[1].default_value = 0.04
    dv = nt.nodes.new('ShaderNodeMath')
    dv.operation = 'DIVIDE'
    dv.location = (x + 20, y)
    dv.inputs[0].default_value = strength
    nt.links.new(mx.outputs['Value'], dv.inputs[1])
    mn = nt.nodes.new('ShaderNodeMath')
    mn.operation = 'MINIMUM'
    mn.location = (x + 160, y)
    nt.links.new(dv.outputs['Value'], mn.inputs[0])
    mn.inputs[1].default_value = wmax
    if fattore is not None:
        fm = nt.nodes.new('ShaderNodeMath')
        fm.operation = 'MULTIPLY'
        fm.location = (x + 250, y + 120)
        nt.links.new(mn.outputs['Value'], fm.inputs[0])
        nt.links.new(fattore, fm.inputs[1])
        mn = fm
    tl = nt.nodes.new('ShaderNodeBsdfTranslucent')
    tl.location = (x + 160, y - 150)
    tl.inputs['Color'].default_value = rgb(color)
    ms = nt.nodes.new('ShaderNodeMixShader')
    ms.location = (x + 330, y - 50)
    nt.links.new(mn.outputs['Value'], ms.inputs['Fac'])
    nt.links.new(base, ms.inputs[1])
    nt.links.new(tl.outputs['BSDF'], ms.inputs[2])
    return ms.outputs['Shader']


def tissue(name, surface_tint=(1.0, 1.0, 1.0), ior=1.38, roughness=0.18, density=0.004,
           color=(0.85, 0.82, 0.75), absorption=(0.8, 0.7, 0.55), anisotropy=0.55, granules=None,
           gloss=1.0, emission=None, coat=None, rim=None, cells=None, mottle=None, strie=None):
    """Corpo: superficie trasparente con riflessi + volume che diffonde. granules=(µm, contrasto).
    rim=(forza, colore[, peso massimo]): tegumento che si illumina di taglio (vedi _rim).
    strie=(periodo µm, contrasto): il bordo luminoso è interrotto da strie trasversali (vedi bande)."""
    m, nt, out = _new(name)
    srf = _clear_surface(nt, tint=surface_tint, ior=ior, roughness=roughness, gloss=gloss)
    if rim:
        fat = bande(nt, strie[0], strie[1]) if strie else None
        srf = _rim(nt, srf, rim[0], rim[1], *rim[2:3], fattore=fat)
    nt.links.new(srf, out.inputs['Surface'])
    v = nt.nodes.new('ShaderNodeVolumePrincipled')
    v.location = (200, -250)
    _set(v, 'Color', rgb(color))
    _set(v, 'Absorption Color', rgb(absorption))
    _set(v, 'Anisotropy', anisotropy)
    if emission:
        _set(v, 'Emission Color', rgb(emission[0]))
        _set(v, 'Emission Strength', emission[1])
    _density(nt, v, density, granules, cells, mottle=mottle)
    nt.links.new(v.outputs['Volume'], out.inputs['Volume'])
    m.diffuse_color = rgb(color)
    return m


def organ(name, density=0.03, color=(0.9, 0.85, 0.7), absorption=(0.6, 0.45, 0.3), anisotropy=0.4,
          granules=None, emission=None, cells=None, mottle=None):
    """Organo interno: solo volume. granules=(µm, contrasto); cells=(µm, densità relativa sulle pareti)."""
    m, nt, out = _new(name)
    v = nt.nodes.new('ShaderNodeVolumePrincipled')
    v.location = (200, -200)
    _set(v, 'Color', rgb(color))
    _set(v, 'Absorption Color', rgb(absorption))
    _set(v, 'Anisotropy', anisotropy)
    if emission:
        _set(v, 'Emission Color', rgb(emission[0]))
        _set(v, 'Emission Strength', emission[1])
    _density(nt, v, density, granules, cells, offset=3.7, mottle=mottle)
    nt.links.new(v.outputs['Volume'], out.inputs['Volume'])
    m.diffuse_color = rgb(color)
    return m


def glassy(name, tint=(0.95, 0.9, 0.75), ior=1.45, roughness=0.1, absorption=None, density=0.0, coat=None,
           gloss=1.0):
    """Parete sottile trasparente e colorata (guscio dell'uovo, cisti interna): filtra la luce che la attraversa."""
    m, nt, out = _new(name)
    srf = _clear_surface(nt, tint=tint, ior=ior, roughness=roughness, gloss=gloss)
    nt.links.new(srf, out.inputs['Surface'])
    if absorption is not None and density > 0:
        v = nt.nodes.new('ShaderNodeVolumeAbsorption')
        v.location = (200, -200)
        _set(v, 'Color', rgb(absorption))
        _set(v, 'Density', density)
        nt.links.new(v.outputs['Volume'], out.inputs['Volume'])
    m.diffuse_color = rgb(tint)
    return m


def pigment(name, color=(0.06, 0.035, 0.02), roughness=0.55):
    """Pigmento opaco (macchie oculari)."""
    m, nt, out = _new(name)
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    b.location = (200, 200)
    _set(b, 'Base Color', rgb(color))
    _set(b, 'Roughness', roughness)
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    m.diffuse_color = rgb(color)
    return m


def translucent(name, color=(0.9, 0.9, 0.85), scatter=0.12, roughness=0.3, ior=1.4, tint=(1, 1, 1), gloss=1.0):
    """Strutture sottili (ciglia, spine): quasi trasparenti, con riflessi e un po' di diffusione."""
    m, nt, out = _new(name)
    srf = _clear_surface(nt, tint=tint, ior=ior, roughness=roughness, scatter=scatter, scatter_color=color,
                         gloss=gloss)
    nt.links.new(srf, out.inputs['Surface'])
    m.diffuse_color = rgb(color)
    return m


def membrane(name, density=0.03, color=(0.95, 0.95, 0.92), absorption=(0.9, 0.88, 0.85), anisotropy=0.6):
    """Strato superficiale più denso (tegumento, epidermide): fa brillare il contorno visto di taglio."""
    return organ(name, density=density, color=color, absorption=absorption, anisotropy=anisotropy)


def wet_tissue(name, color=(0.62, 0.55, 0.46), sss_radius=(400.0, 250.0, 150.0), sss_scale=1.0,
               roughness=0.35, coat=0.6, ior=1.38):
    """Tessuto spesso visto a occhio nudo (adulto): diffusione sotto la superficie e velo bagnato."""
    m, nt, out = _new(name)
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    b.location = (200, 200)
    _set(b, 'Base Color', rgb(color))
    _set(b, 'Subsurface Weight', 1.0)
    _set(b, 'Subsurface Radius', sss_radius)
    _set(b, 'Subsurface Scale', sss_scale)
    _set(b, 'Roughness', roughness)
    _set(b, 'IOR', ior)
    _set(b, 'Coat Weight', coat)
    _set(b, 'Coat Roughness', 0.05)
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    m.diffuse_color = rgb(color)
    return m
