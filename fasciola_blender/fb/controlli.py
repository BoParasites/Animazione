"""Controlli per l'animazione, aggiunti a tutti i materiali.

- Proprietà 'svanito' dell'oggetto (0 = visibile, 1 = sparito): dissolve insieme superficie e volume.
- Proprietà 'addensa' dell'oggetto: la densità dei volumi è moltiplicata per (1 + addensa). In Cycles la densità è
  per unità di lunghezza del mondo, quindi un oggetto scalato di s diventa s volte più trasparente; con
  addensa = 1/s - 1 resta com'era.

Le proprietà si leggono col nodo Attributo di tipo Instancer: vale per l'oggetto stesso (se non è un'istanza Blender
ripiega sull'oggetto) e per le istanze dei nodi geometrici, che prendono la proprietà dell'oggetto che le crea.
Senza proprietà il nodo restituisce 0: l'oggetto è visibile e la densità è quella di partenza.
"""
import bpy

VOLUMI = {'ShaderNodeVolumePrincipled', 'ShaderNodeVolumeScatter', 'ShaderNodeVolumeAbsorption'}


def _attr(nt, name, loc):
    a = nt.nodes.new('ShaderNodeAttribute')
    a.attribute_type = 'INSTANCER'
    a.attribute_name = name
    a.location = loc
    return a.outputs['Fac']


def prepara(m):
    if m is None or not m.use_nodes or m.get('controlli'):
        return
    nt = m.node_tree
    outs = [n for n in nt.nodes if n.bl_idname == 'ShaderNodeOutputMaterial']
    if not outs:
        return
    x = max(n.location.x for n in outs) + 300
    vis = nt.nodes.new('ShaderNodeMath')
    vis.operation = 'SUBTRACT'
    vis.use_clamp = True
    vis.location = (x, -900)
    vis.inputs[0].default_value = 1.0
    nt.links.new(_attr(nt, 'svanito', (x - 200, -900)), vis.inputs[1])
    for out in outs:
        for i, nome in enumerate(('Surface', 'Volume')):
            sock = out.inputs[nome]
            if not sock.is_linked:
                continue
            src = sock.links[0].from_socket
            mix = nt.nodes.new('ShaderNodeMixShader')
            mix.location = (out.location.x, out.location.y - 250 - 150 * i)
            nt.links.new(vis.outputs[0], mix.inputs[0])
            if nome == 'Surface':
                tr = nt.nodes.new('ShaderNodeBsdfTransparent')
                tr.location = (out.location.x - 200, out.location.y - 250)
                nt.links.new(tr.outputs[0], mix.inputs[1])
            nt.links.new(src, mix.inputs[2])
            nt.links.new(mix.outputs[0], sock)
    vols = [n for n in nt.nodes if n.bl_idname in VOLUMI and n.inputs.get('Density') is not None]
    if vols:
        k = nt.nodes.new('ShaderNodeMath')
        k.operation = 'ADD'
        k.location = (x, -1100)
        k.inputs[0].default_value = 1.0
        nt.links.new(_attr(nt, 'addensa', (x - 200, -1100)), k.inputs[1])
        for n in vols:
            d = n.inputs['Density']
            mul = nt.nodes.new('ShaderNodeMath')
            mul.operation = 'MULTIPLY'
            mul.location = (n.location.x - 180, n.location.y - 200)
            if d.is_linked:
                nt.links.new(d.links[0].from_socket, mul.inputs[0])
            else:
                mul.inputs[0].default_value = d.default_value
            nt.links.new(k.outputs[0], mul.inputs[1])
            nt.links.new(mul.outputs[0], d)
    m['controlli'] = True


def prepara_tutti():
    for m in bpy.data.materials:
        prepara(m)
