"""Controlli per l'animazione, aggiunti a tutti i materiali. Usano il colore dell'oggetto (Proprietà dell'oggetto >
Visualizzazione > Colore), letto col nodo Object Info: costa niente anche con decine di migliaia di istanze (un nodo
Attributo, invece, con le istanze dell'adulto porta la memoria di Cycles da 0,7 a oltre 9 GB).

- Alfa del colore: 1 visibile, 0 sparito. Dissolve insieme superficie e volume.
- Rosso e verde: la densità dei volumi è moltiplicata per 2^(8·(R − G)). Con R = G = 1 (il bianco di partenza)
  non cambia nulla. In Cycles la densità è per unità di lunghezza: un oggetto scalato di s diventa s volte più
  trasparente; per compensare serve un fattore 1/s (vedi fattore_in_colore).

Le istanze dei nodi geometrici (ciglia, spine, follicoli, uova) prendono il colore dall'oggetto che le genera
(quello col modificatore), non dal modello nascosto: basta animare quello (verificato con una resa di prova).
"""
import math

import bpy

VOLUMI = {'ShaderNodeVolumePrincipled', 'ShaderNodeVolumeScatter', 'ShaderNodeVolumeAbsorption'}


def fattore_in_colore(f):
    """(R, G) del colore dell'oggetto che moltiplicano la densità per f (fra 1/256 e 256)."""
    e = max(-8.0, min(8.0, math.log2(max(f, 1e-9)))) / 8.0
    return (1.0, 1.0 - e) if e >= 0 else (1.0 + e, 1.0)


def _math(nt, op, a, b, loc):
    n = nt.nodes.new('ShaderNodeMath')
    n.operation = op
    n.location = loc
    for i, v in enumerate((a, b)):
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    return n.outputs[0]


def prepara(m):
    if m is None or not m.use_nodes or m.get('controlli') == 2:
        return
    nt = m.node_tree
    outs = [n for n in nt.nodes if n.bl_idname == 'ShaderNodeOutputMaterial']
    if not outs:
        return
    x = max(n.location.x for n in outs) + 300
    info = nt.nodes.new('ShaderNodeObjectInfo')
    info.location = (x - 400, -1000)
    for out in outs:
        for i, nome in enumerate(('Surface', 'Volume')):
            sock = out.inputs[nome]
            if not sock.is_linked:
                continue
            src = sock.links[0].from_socket
            mix = nt.nodes.new('ShaderNodeMixShader')
            mix.location = (out.location.x, out.location.y - 250 - 150 * i)
            nt.links.new(info.outputs['Alpha'], mix.inputs[0])
            if nome == 'Surface':
                tr = nt.nodes.new('ShaderNodeBsdfTransparent')
                tr.location = (out.location.x - 200, out.location.y - 250)
                nt.links.new(tr.outputs[0], mix.inputs[1])
            nt.links.new(src, mix.inputs[2])
            nt.links.new(mix.outputs[0], sock)
    vols = [n for n in nt.nodes if n.bl_idname in VOLUMI and n.inputs.get('Density') is not None]
    if vols:
        sep = nt.nodes.new('ShaderNodeSeparateColor')
        sep.location = (x - 200, -1150)
        nt.links.new(info.outputs['Color'], sep.inputs['Color'])
        d = _math(nt, 'SUBTRACT', sep.outputs[0], sep.outputs[1], (x, -1150))
        d = _math(nt, 'MULTIPLY', d, 8.0, (x + 150, -1150))
        k = _math(nt, 'POWER', 2.0, d, (x + 300, -1150))
        for n in vols:
            dens = n.inputs['Density']
            mul = nt.nodes.new('ShaderNodeMath')
            mul.operation = 'MULTIPLY'
            mul.location = (n.location.x - 180, n.location.y - 200)
            if dens.is_linked:
                nt.links.new(dens.links[0].from_socket, mul.inputs[0])
            else:
                mul.inputs[0].default_value = dens.default_value
            nt.links.new(k, mul.inputs[1])
            nt.links.new(mul.outputs[0], dens)
    m['controlli'] = 2


def prepara_tutti():
    for m in bpy.data.materials:
        prepara(m)
