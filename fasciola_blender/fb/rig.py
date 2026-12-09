"""Scena di presentazione per ogni stadio: fondo nero, camera, luci "a campo scuro" agganciate alla camera.

In campo scuro la luce arriva da dietro l'oggetto, con un angolo più largo di quello che la camera vede: arriva
all'obiettivo solo la luce deviata dall'organismo (bordi rifrangenti, granuli, ciglia). Qui lo stesso effetto si
ottiene con due luci solari dietro il soggetto, più una luce frontale debole per dare forma. Le luci sono figlie
della camera: se la camera gira attorno all'organismo, l'illuminazione resta quella del microscopio.
"""
import math

import bpy
from mathutils import Vector


def render_settings(sc, samples=96, res=(1280, 720), pct=100):
    sc.render.engine = 'CYCLES'
    cy = sc.cycles
    cy.device = 'CPU'
    cy.samples = samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.use_denoising = True
    try:
        cy.denoiser = 'OPENIMAGEDENOISE'
    except TypeError:
        pass
    cy.max_bounces = 32
    cy.diffuse_bounces = 2
    cy.glossy_bounces = 6
    cy.transmission_bounces = 24
    cy.transparent_max_bounces = 32
    cy.volume_bounces = 2
    if hasattr(cy, 'volume_step_rate'):
        cy.volume_step_rate = 1.0
    cy.caustics_reflective = False
    cy.caustics_refractive = True
    cy.blur_glossy = 0.5
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = pct
    sc.render.film_transparent = False
    sc.view_settings.view_transform = 'AgX'
    try:
        sc.view_settings.look = 'AgX - Medium High Contrast'
    except TypeError:
        pass
    sc.unit_settings.system = 'METRIC'
    sc.unit_settings.scale_length = 1e-6
    sc.unit_settings.length_unit = 'MICROMETERS'


def black_world(sc):
    w = bpy.data.worlds.get('Nero') or bpy.data.worlds.new('Nero')
    w.use_nodes = True
    bg = w.node_tree.nodes.get('Background')
    if bg is not None:
        bg.inputs['Color'].default_value = (0, 0, 0, 1)
        bg.inputs['Strength'].default_value = 0.0
    w.color = (0, 0, 0)
    sc.world = w


def look_at(ob, target):
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()


def camera(sc, coll, name, target, distance, azimuth, elevation, fov_deg=24.0):
    cam = bpy.data.cameras.new(name)
    cam.sensor_fit = 'VERTICAL'
    cam.angle_y = math.radians(fov_deg)
    cam.clip_start = distance * 0.01
    cam.clip_end = distance * 20
    ob = bpy.data.objects.new(name, cam)
    coll.objects.link(ob)
    t = Vector(target)
    ob.location = t + distance * Vector((math.cos(elevation) * math.cos(azimuth),
                                         math.cos(elevation) * math.sin(azimuth), math.sin(elevation)))
    look_at(ob, t)
    sc.camera = ob
    return ob


def darkfield_lights(coll, cam_ob, back=4.0, front=0.35, spread_deg=55.0, softness_deg=12.0, tint=(1.0, 0.97, 0.92)):
    """Due soli dietro il soggetto (a ±spread dall'asse della camera) e un sole debole davanti."""
    lights = []
    specs = [('luce dietro sx', back, (-spread_deg, 12.0)), ('luce dietro dx', back * 0.85, (spread_deg, -8.0)),
             ('luce frontale', front, None)]
    for name, energy, ang in specs:
        L = bpy.data.lights.new(name, 'SUN')
        L.energy = energy
        L.angle = math.radians(softness_deg)
        L.color = tint
        ob = bpy.data.objects.new(name, L)
        coll.objects.link(ob)
        ob.parent = cam_ob
        if ang is None:
            # dall'alto e un po' di lato, dalla parte della camera
            ob.rotation_euler = (math.radians(-35), math.radians(25), 0)
        else:
            yaw, pitch = map(math.radians, ang)
            # in coordinate della camera la camera guarda -Z: una luce "dietro il soggetto" punta verso +Z
            ob.rotation_euler = (math.pi + pitch, yaw, 0)
        ob.visible_camera = False
        lights.append(ob)
    return lights


def stage_scene(name, size_um, target=(0, 0, 0), azimuth=-0.9, elevation=0.35, samples=96, res=(1280, 720),
                fill_frac=0.55, back=4.0, front=0.35):
    """Nuova scena con fondo nero, camera che inquadra un oggetto lungo size_um e luci a campo scuro."""
    sc = bpy.data.scenes.get(name) or bpy.data.scenes.new(name)
    render_settings(sc, samples=samples, res=res)
    black_world(sc)
    rig = bpy.data.collections.new(name + ' · camera e luci')
    sc.collection.children.link(rig)
    vfov = math.radians(24.0)
    aspect = res[0] / res[1]
    hfov = 2 * math.atan(math.tan(vfov / 2) * aspect)
    dist = (size_um / fill_frac) / (2 * math.tan(hfov / 2))
    cam = camera(sc, rig, name + ' · camera', target, dist, azimuth, elevation)
    darkfield_lights(rig, cam, back=back, front=front)
    return sc, cam
