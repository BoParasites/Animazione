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
