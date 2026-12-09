"""Materiali Cycles (funzionano anche in EEVEE, con resa più povera dei volumi).

Il tessuto vivo di questi stadi è quasi trasparente: superficie rifrangente (indice ~1,38) più un volume che
diffonde poco. Gli organi interni sono solo volume (nessuna superficie), così si vedono attraverso il corpo senza
rifrazioni doppie. Densità in 1/µm: una densità d su uno spessore s dà una profondità ottica d·s.
"""
import bpy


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


def tissue(name, surface_tint=(0.95, 0.93, 0.88), ior=1.38, roughness=0.25, density=0.004,
           color=(0.85, 0.82, 0.75), absorption=(0.8, 0.7, 0.55), anisotropy=0.55, granules=None,
           coat=0.2, emission=None):
    """Corpo: superficie rifrangente + volume. granules=(dimensione µm, contrasto) aggiunge granulosità."""
    m, nt, out = _new(name)
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    b.location = (200, 200)
    _set(b, 'Base Color', rgb(surface_tint))
    _set(b, 'Transmission Weight', 1.0)
    _set(b, 'Roughness', roughness)
    _set(b, 'IOR', ior)
    _set(b, 'Coat Weight', coat)
    _set(b, 'Coat Roughness', 0.08)
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    v = nt.nodes.new('ShaderNodeVolumePrincipled')
    v.location = (200, -250)
    _set(v, 'Color', rgb(color))
    _set(v, 'Absorption Color', rgb(absorption))
    _set(v, 'Anisotropy', anisotropy)
    if emission:
        _set(v, 'Emission Color', rgb(emission[0]))
        _set(v, 'Emission Strength', emission[1])
    if granules:
        g = _granules(nt, granules[0], granules[1])
        mul = nt.nodes.new('ShaderNodeMath')
        mul.location = (0, -300)
        mul.operation = 'MULTIPLY_ADD'
        nt.links.new(g, mul.inputs[0])
        mul.inputs[1].default_value = density
        mul.inputs[2].default_value = density
        nt.links.new(mul.outputs['Value'], v.inputs['Density'])
    else:
        _set(v, 'Density', density)
    nt.links.new(v.outputs['Volume'], out.inputs['Volume'])
    m.diffuse_color = rgb(color)
    return m


def organ(name, density=0.03, color=(0.9, 0.85, 0.7), absorption=(0.6, 0.45, 0.3), anisotropy=0.4,
          granules=None, emission=None):
    """Organo interno: solo volume."""
    m, nt, out = _new(name)
    v = nt.nodes.new('ShaderNodeVolumePrincipled')
    v.location = (200, -200)
    _set(v, 'Color', rgb(color))
    _set(v, 'Absorption Color', rgb(absorption))
    _set(v, 'Anisotropy', anisotropy)
    if emission:
        _set(v, 'Emission Color', rgb(emission[0]))
        _set(v, 'Emission Strength', emission[1])
    if granules:
        g = _granules(nt, granules[0], granules[1], offset=3.7)
        mul = nt.nodes.new('ShaderNodeMath')
        mul.location = (0, -300)
        mul.operation = 'MULTIPLY_ADD'
        nt.links.new(g, mul.inputs[0])
        mul.inputs[1].default_value = density
        mul.inputs[2].default_value = density
        nt.links.new(mul.outputs['Value'], v.inputs['Density'])
    else:
        _set(v, 'Density', density)
    nt.links.new(v.outputs['Volume'], out.inputs['Volume'])
    m.diffuse_color = rgb(color)
    return m


def glassy(name, tint=(0.95, 0.9, 0.75), ior=1.45, roughness=0.1, absorption=None, density=0.0, coat=0.0):
    """Superficie trasparente colorata (guscio dell'uovo, parete della cisti interna, spine)."""
    m, nt, out = _new(name)
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    b.location = (200, 200)
    _set(b, 'Base Color', rgb(tint))
    _set(b, 'Transmission Weight', 1.0)
    _set(b, 'Roughness', roughness)
    _set(b, 'IOR', ior)
    _set(b, 'Coat Weight', coat)
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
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


def translucent(name, color=(0.9, 0.9, 0.85), transmission=0.6, roughness=0.35, ior=1.4):
    """Strutture sottili (ciglia, spine piccole): in parte trasparenti, diffondono la luce di taglio."""
    m, nt, out = _new(name)
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    b.location = (200, 200)
    _set(b, 'Base Color', rgb(color))
    _set(b, 'Transmission Weight', transmission)
    _set(b, 'Roughness', roughness)
    _set(b, 'IOR', ior)
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    m.diffuse_color = rgb(color)
    return m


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
