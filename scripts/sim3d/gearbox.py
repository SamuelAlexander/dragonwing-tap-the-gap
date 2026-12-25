"""SIMULATED assembly station: a planetary gearbox, drawn and lit in Blender (Cycles).

A projector above the bench throws a picture (the expert's hand) as real light. Units: 1 = 100 mm.

    ~/Applications/Blender.app/Contents/MacOS/Blender -b -P scripts/sim3d/gearbox.py -- \
        --out looks/gearbox.png --view hero --missing 2 --light data/sim/hand-light.png --width 960 --samples 48
"""
import argparse
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hand as H  # noqa: E402

U = 0.01                                    # mm to Blender units
M, ZS, ZP, ZR = 2.0, 21, 21, 63             # module, teeth of sun, planet and ring; (63 + 21) / 3 is whole
PA = math.radians(20)
ORBIT = M * (ZS + ZP) / 2
AT = [90, 210, 330]                         # where the three planets sit
FACE, FLOOR = 22.0, 12.0                    # gear width; top of the carrier


def inv(a):
    return math.tan(a) - a


def outline(z, phase=0.0, inside=False, back=0.10, n=6):
    """Involute teeth, counterclockwise, in mm. `inside` draws the ring's teeth, which point inward."""
    rp = M * z / 2
    rb = rp * math.cos(PA)
    ra, rr = (rp + 1.2 * M, rp - 0.95 * M) if inside else (rp + 0.95 * M, rp - 1.2 * M)
    half = lambda r: math.pi / (2 * z) + inv(PA) - inv(math.acos(min(1, rb / max(r, rb)))) + (back if inside else -back) / 2 / rp
    r0 = max(rb, rr)
    rs = [r0 + (ra - r0) * i / (n - 1) for i in range(n)]
    pts = []
    for k in range(z):
        c = phase + 2 * math.pi * k / z
        pts.append((rr, c - half(r0) * 1.12))
        pts += [(r, c - half(r)) for r in rs]
        pts += [(r, c + half(r)) for r in reversed(rs)]
        pts.append((rr, c + half(r0) * 1.12))
    return [(r * math.cos(a), r * math.sin(a)) for r, a in pts]


def solid(name, outer, holes, z0, z1, mat, at=(0, 0), twist=0.0, bevel=0.35, layers=1):
    """Extrude an outline with holes. `twist` (radians over the height) makes helical teeth."""
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions, curve.fill_mode = "2D", "BOTH"
    for loop in [outer] + holes:
        s = curve.splines.new("POLY")
        s.points.add(len(loop) - 1)
        for p, (x, y) in zip(s.points, loop):
            p.co = (x * U, y * U, 0, 1)
        s.use_cyclic_u = True
    curve.extrude = (z1 - z0) / 2 * U
    curve.bevel_depth, curve.bevel_resolution = bevel * U, 2
    curve.offset = -bevel * U
    o = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(o)
    bpy.context.view_layer.update()
    mesh = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(o)
    o = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(o)
    if twist:
        for v in mesh.vertices:
            a = twist * v.co.z / ((z1 - z0) * U)
            v.co.x, v.co.y = v.co.x * math.cos(a) - v.co.y * math.sin(a), v.co.x * math.sin(a) + v.co.y * math.cos(a)
    o.location = (at[0] * U, at[1] * U, (z0 + z1) / 2 * U)
    o.data.materials.append(mat)
    for p in mesh.polygons:
        p.use_smooth = True
    mesh.set_sharp_from_angle(angle=math.radians(32))
    return o


def circle(r, n=160, at=(0, 0)):
    return [(at[0] + r * math.cos(2 * math.pi * k / n), at[1] + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def rounded(w, h, r, n=10):
    return [(sx * (w / 2 - r) + r * math.cos(a0 + math.pi / 2 * i / n), sy * (h / 2 - r) + r * math.sin(a0 + math.pi / 2 * i / n))
            for sx, sy, a0 in ((1, 1, 0), (-1, 1, math.pi / 2), (-1, -1, math.pi), (1, -1, 1.5 * math.pi)) for i in range(n + 1)]


def metal(name, color, rough, metallic=1.0, brushed=0.0, noise=0.08, bump=0.0, scale=60):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, link = m.node_tree.nodes, m.node_tree.links.new
    b = n["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Anisotropic"].default_value = brushed
    tex = n.new("ShaderNodeTexNoise")               # smudges and handling marks: no real part is evenly shiny
    tex.inputs["Scale"].default_value, tex.inputs["Detail"].default_value = 5.0, 8
    ramp = n.new("ShaderNodeMapRange")
    ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = max(0.03, rough - noise), rough + noise
    link(tex.outputs["Fac"], ramp.inputs["Value"])
    link(ramp.outputs["Result"], b.inputs["Roughness"])
    if bump:
        fine = n.new("ShaderNodeTexNoise")
        fine.inputs["Scale"].default_value = scale
        k = n.new("ShaderNodeBump")
        k.inputs["Strength"].default_value, k.inputs["Distance"].default_value = bump, 0.01
        link(fine.outputs["Fac"], k.inputs["Height"])
        link(k.outputs["Normal"], b.inputs["Normal"])
    return m


def torus(name, r, thick, z, mat, at=(0, 0)):
    bpy.ops.mesh.primitive_torus_add(major_radius=r * U, minor_radius=thick * U, major_segments=160, minor_segments=20,
                                     location=(at[0] * U, at[1] * U, z * U))
    o = bpy.context.object
    o.name = name
    o.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    return o


def bolt(at, z, mat):
    hexagon = [(2.6 * math.cos(math.pi / 3 * k + 0.4), 2.6 * math.sin(math.pi / 3 * k + 0.4)) for k in range(6)]
    solid("Bolt head", circle(5, 48), [hexagon], z, z + 6, mat, at, bevel=0.4)
    solid("Bolt floor", circle(4, 32), [], z, z + 2, mat, at, bevel=0.05)


def phases():
    """Turn of each planet and of the ring, with the sun's tooth at angle 0."""
    out = []
    for deg in AT:
        t = math.radians(deg)
        pa = t * ZS / (2 * math.pi)
        out.append(t + math.pi - (0.5 - pa) * 2 * math.pi / ZP)
    t = math.radians(AT[0])
    q = (t - out[0]) * ZP / (2 * math.pi)
    return out, t - (q + 0.5) * 2 * math.pi / ZR


def planet(at, phase, mat, bronze, z=FLOOR + 1.0, name="Planet"):
    solid(name, outline(ZP, phase), [circle(11.6, 64)], z, z + FACE, mat, at, twist=math.radians(7))
    solid(name + " bearing", circle(11.5, 64), [circle(8.1, 64)], z + 0.6, z + FACE - 0.6, bronze, at, bevel=0.3)


def scene(missing, tray_gear=True):
    steel = metal("Ground steel", (0.60, 0.61, 0.63), 0.24, brushed=0.4, noise=0.09)
    pin = metal("Hard pin", (0.72, 0.73, 0.75), 0.12, noise=0.05)
    dark = metal("Black oxide", (0.055, 0.058, 0.065), 0.38, metallic=0.85, bump=0.05, scale=90)
    cast = metal("Housing", (0.50, 0.52, 0.55), 0.42, metallic=0.95, bump=0.10, scale=160)
    bronze = metal("Bronze", (0.62, 0.36, 0.14), 0.27)
    rubber = metal("O-ring", (0.62, 0.10, 0.02), 0.36, metallic=0.0, noise=0.05)
    mat = metal("ESD mat", (0.060, 0.075, 0.085), 0.62, metallic=0.0, bump=0.25, scale=420)
    foam = metal("Foam", (0.018, 0.018, 0.02), 0.85, metallic=0.0, bump=0.5, scale=700)
    tray = metal("Tray", (0.05, 0.12, 0.22), 0.42, metallic=0.0, bump=0.05, scale=300)
    turn, ring = phases()
    bpy.ops.mesh.primitive_plane_add(size=40)
    bpy.context.object.data.materials.append(mat)
    # housing: square flange with four corner holes, then the ring gear with a groove for the O-ring
    holes = [(sx * 72, sy * 72) for sx in (1, -1) for sy in (1, -1)]
    solid("Flange", rounded(170, 170, 16), [circle(50, 128)] + [circle(5.5, 40, h) for h in holes], 0.3, 10, cast, bevel=1.0)
    solid("Floor", circle(56, 128), [], 0.2, 4, dark, bevel=0.1)
    solid("Ring gear", circle(80, 256), [outline(ZR, ring, inside=True)], 10, 44, cast, bevel=0.5)
    solid("Ring lip", circle(79.6, 256), [circle(76.4, 256)], 43.5, 45.6, cast, bevel=0.25)
    solid("Ring seat", circle(72.8, 256), [circle(70.4, 256)], 43.5, 45.6, cast, bevel=0.25)
    torus("O-ring", 74.6, 1.7, 45.3, rubber)
    for k in range(8):
        a = math.radians(22.5 + 45 * k)
    for h in holes:
        bolt(h, 10, dark)
    # carrier, pins, planets, sun
    arm = []
    for i in range(240):
        a = 2 * math.pi * i / 240
        lobe = max(math.cos(a - math.radians(t)) for t in AT)
        arm.append(((44 + 13 * max(0, lobe) ** 6) * math.cos(a), (44 + 13 * max(0, lobe) ** 6) * math.sin(a)))
    solid("Carrier", arm, [circle(13, 64)], 5, FLOOR, dark, bevel=0.8)
    for i, deg in enumerate(AT):
        c = (ORBIT * math.cos(math.radians(deg)), ORBIT * math.sin(math.radians(deg)))
        solid(f"Pin {i}", circle(7.9, 64), [], FLOOR, FLOOR + FACE + 5, pin, c, bevel=1.0)
        solid(f"Pin foot {i}", circle(12, 64), [], FLOOR, FLOOR + 0.9, steel, c, bevel=0.2)
        if i != missing:
            planet(c, turn[i], steel, bronze, name=f"Planet {i}")
            torus(f"Clip {i}", 7.9, 0.8, FLOOR + FACE + 2.6, dark, c)
    solid("Sun", outline(ZS), [circle(7, 48)], FLOOR + 1, FLOOR + FACE + 4, steel, twist=math.radians(-7))
    solid("Sun shaft", circle(11, 64), [circle(6.9, 48)], FLOOR + FACE + 3, FLOOR + FACE + 8, pin, bevel=0.8)
    # parts tray at the right, with the planet that was left out still in it
    tx, ty = 165, 8
    solid("Tray rim", rounded(118, 178, 10), [rounded(110, 170, 7)], 0.2, 20, tray, (tx, ty), bevel=1.2)
    nests = [(tx - 22, ty + 48), (tx - 22, ty - 4), (tx - 22, ty - 56)]
    solid("Foam", rounded(109, 169, 6), [circle(24.4, 80, (x - tx, y - ty)) for x, y in nests] +
          [circle(6.2, 32, (30, 62 - 22 * k)) for k in range(6)], 0.2, 14, foam, (tx, ty), bevel=0.8)
    for i, c in enumerate(nests):
        if i == 1 and missing is not None and tray_gear:
            planet(c, 0.3, steel, bronze, z=3.0, name="Planet in tray")
    for k in range(6):
        bolt((tx + 30, ty + 62 - 22 * k), 9, dark)
    # cover plate waiting at the left
    solid("Cover", circle(80, 200), [circle(17, 80)] + [circle(3.6, 32, (69 * math.cos(math.radians(a)), 69 * math.sin(math.radians(a))))
          for a in range(0, 360, 45)], 0.3, 9, cast, (-205, 40), bevel=0.9)
    solid("Cover boss", circle(30, 120), [circle(17.2, 80)], 9, 15, cast, (-205, 40), bevel=0.8)
    torus("Shaft seal", 15, 2.2, 14.5, foam, (-205, 40))


def light_up(picture, strength):
    w = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = w
    w.use_nodes = True
    n, link = w.node_tree.nodes, w.node_tree.links.new
    env = n.new("ShaderNodeTexEnvironment")
    hdr = next(Path(bpy.utils.resource_path("LOCAL")).rglob("studiolights/world/interior.exr"), None) or \
        next(Path(bpy.utils.resource_path("LOCAL")).rglob("world/*.exr"))
    env.image = bpy.data.images.load(str(hdr))
    link(env.outputs["Color"], n["Background"].inputs["Color"])
    n["Background"].inputs["Strength"].default_value = 0.42
    for loc, size, power, color in (((-5, 5, 7), 3.2, 210, (0.86, 0.93, 1.0)), ((6, 2.5, 6), 2.2, 90, (1.0, 0.90, 0.78)),
                                    ((0, -7, 5), 4.0, 45, (0.9, 0.95, 1.0))):
        d = bpy.data.lights.new("Lamp", "AREA")
        d.shape, d.size, d.size_y, d.energy, d.color = "RECTANGLE", size, size * 0.35, power, color
        o = bpy.data.objects.new("Lamp", d)
        o.location = loc
        o.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(o)
    if picture:                                     # the projector: a small spot with the picture in its beam
        d = bpy.data.lights.new("Projector", "SPOT")
        d.energy, d.spot_size, d.spot_blend, d.shadow_soft_size = strength, math.radians(70), 0.0, 0.006
        d.use_nodes = True
        n, link = d.node_tree.nodes, d.node_tree.links.new
        geo, sep = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeSeparateXYZ")
        link(geo.outputs["Normal"], sep.inputs[0])
        img = n.new("ShaderNodeTexImage")
        img.image, img.extension = bpy.data.images.load(str(Path(picture).resolve())), "CLIP"
        comb = n.new("ShaderNodeCombineXYZ")
        height, wide, high = 8.0, 8.4, 6.0          # the picture is lined up for a plane 8 units below, 840 x 600 mm
        for axis, span in (("X", wide), ("Y", high)):
            q = n.new("ShaderNodeMath")
            q.operation = "DIVIDE"
            link(sep.outputs[axis], q.inputs[0])
            link(sep.outputs["Z"], q.inputs[1])
            r = n.new("ShaderNodeMath")
            r.operation = "MULTIPLY_ADD"
            r.inputs[1].default_value, r.inputs[2].default_value = -height / span, 0.5
            link(q.outputs[0], r.inputs[0])
            link(r.outputs[0], comb.inputs[axis])
        link(comb.outputs[0], img.inputs["Vector"])
        link(img.outputs["Color"], n["Emission"].inputs["Color"])
        o = bpy.data.objects.new("Projector", d)
        o.location = (0, 0, height + (FLOOR + FACE) * U)
        bpy.context.collection.objects.link(o)


VIEWS = {"hero": ((-1.9, -5.0, 4.6), (0.30, -0.10, 0.15), 50), "top": ((0, 0, 9.0), (0, 0, 0), 60),
         "wide": ((-3.0, -6.4, 5.4), (0.0, -0.1, 0.1), 42)}


def camera(loc, look, lens, focus=None):
    cam = bpy.data.cameras.new("Camera")
    cam.lens = lens
    o = bpy.data.objects.new("Camera", cam)
    o.location = loc
    o.rotation_euler = (Vector(look) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    if focus:
        cam.dof.use_dof, cam.dof.aperture_fstop = True, 5.6
        cam.dof.focus_distance = (Vector(focus) - Vector(loc)).length
    bpy.context.scene.collection.objects.link(o)
    bpy.context.scene.camera = o


def quality(width, samples):
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    s.cycles.device, s.cycles.samples, s.cycles.use_denoising = "GPU", samples, True
    s.cycles.max_bounces, s.cycles.sample_clamp_indirect = 8, 4.0
    s.render.resolution_x, s.render.resolution_y = width, width * 9 // 16
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.view_settings.exposure = 0.7


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--view", default="hero", choices=VIEWS)
    p.add_argument("--missing", type=int)
    p.add_argument("--light")
    p.add_argument("--hand", choices=list(H.GRIPS))
    p.add_argument("--only-hand", action="store_true", help="the hand and what it holds, on a clear ground: the ghost layer")
    p.add_argument("--strength", type=float, default=2600)
    p.add_argument("--only-part", action="store_true", help="only the part being fitted, on a clear ground")
    p.add_argument("--along", type=float, nargs=3, default=(-0.45, 0.70, -0.55), help="the way the arm reaches")
    p.add_argument("--palm", type=float, nargs=3, default=(-0.25, 0.40, -0.88), help="the way the palm faces")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--samples", type=int, default=48)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    random.seed(3)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if a.hand:
        hold = H.make(a.hand)
    s = bpy.context.scene
    scene(a.missing)
    if a.hand:
        deg = math.radians(AT[a.missing if a.missing is not None else 2])
        c = (ORBIT * math.cos(deg), ORBIT * math.sin(deg))
        lift = 34 if a.hand == "gear" else 7
        if a.hand == "gear":
            before = set(bpy.data.objects)
            planet(c, 0.2, bpy.data.materials["Ground steel"], bpy.data.materials["Bronze"], z=FLOOR + lift, name="Planet in hand")
            held = set(bpy.data.objects) - before
        H.put(hold, (c[0] * U, c[1] * U, (FLOOR + lift + (FACE * 0.85 if a.hand == "gear" else FACE)) * U), a.along, a.palm)
    if a.only_hand or a.only_part:
        mine = {o for o in bpy.data.objects if o.name.startswith("Human") and a.only_hand} | (held if a.hand == "gear" else set())
        for o in bpy.data.objects:
            if o.type == "MESH" and o not in mine:
                o.is_holdout = False
                o.visible_camera = False
    light_up(a.light, a.strength)
    loc, look, lens = VIEWS[a.view]
    camera(loc, look, lens, focus=None if a.view == "top" else (0, -0.2, 0.3))
    quality(a.width, a.samples)
    s.render.film_transparent = a.only_hand or a.only_part
    s.render.filepath = str(Path(a.out).resolve())
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
