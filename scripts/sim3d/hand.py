"""A gloved right hand with a work sleeve, from Blender's MPFB human (MakeHuman base mesh, CC0). Units: 1 = 100 mm."""
import importlib
import math

import addon_utils
import bmesh
import bpy
from mathutils import Matrix, Vector

ADDON = "bl_ext.user_default.mpfb"
GRIPS = {   # bend of each finger's three joints, degrees; finger 1 is the thumb
    "gear": {1: (6, 12, 16), 2: (30, 28, 16), 3: (34, 30, 18), 4: (44, 40, 24), 5: (54, 46, 30)},
    "point": {1: (25, 35, 30), 2: (6, 8, 6), 3: (62, 78, 50), 4: (68, 80, 52), 5: (70, 80, 52)},
    "open": {1: (2, 6, 6), 2: (10, 12, 8), 3: (12, 14, 8), 4: (14, 16, 10), 5: (16, 18, 10)}}


def fabric(name, color, rough, scale, strength, sheen=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, link = m.node_tree.nodes, m.node_tree.links.new
    b = n["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Sheen Weight"].default_value = sheen
    big, fine, add, bump = (n.new(f"ShaderNode{t}") for t in ("TexNoise", "TexNoise", "Math", "Bump"))
    big.inputs["Scale"].default_value, fine.inputs["Scale"].default_value = scale, scale * 14
    fine.inputs["Detail"].default_value = 1
    link(big.outputs["Fac"], add.inputs[0])
    link(fine.outputs["Fac"], add.inputs[1])
    link(add.outputs[0], bump.inputs["Height"])
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = strength, 0.03
    link(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def keep(mesh_object, wanted):
    """Drop every vertex that does not belong to the wanted vertex groups."""
    index = {g.index for g in mesh_object.vertex_groups if g.name in wanted}
    bm = bmesh.new()
    bm.from_mesh(mesh_object.data)
    layer = bm.verts.layers.deform.active
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if sum(w for g, w in v[layer].items() if g in index) < 0.35], context="VERTS")
    bm.to_mesh(mesh_object.data)
    bm.free()


def make(grip="gear", glove=(0.030, 0.105, 0.26), sleeve=(0.035, 0.045, 0.065)):
    """Returns (parent empty, grip point, hand direction, palm normal) with the empty still at the origin."""
    addon_utils.enable(ADDON, default_set=False)
    human = importlib.import_module(ADDON + ".services.humanservice").HumanService
    body = human.create_human(mask_helpers=True, detailed_helpers=True, extra_vertex_groups=True, feet_on_ground=True, scale=0.1)
    rig = human.add_builtin_rig(body, "default")
    for f, bends in GRIPS[grip].items():
        for j, deg in enumerate(bends, 1):
            b = rig.pose.bones[f"finger{f}-{j}.R"]
            b.rotation_mode = "XYZ"
            b.rotation_euler = (math.radians(deg), 0, 0)
    bpy.context.view_layer.update()
    hand_groups = [f"finger{f}-{j}.R" for f in range(1, 6) for j in (1, 2, 3)] + [f"metacarpal{k}.R" for k in range(1, 5)] + ["wrist.R"]
    at = lambda name, end="tail": rig.matrix_world @ getattr(rig.pose.bones[name], end)
    thumb, middle, index = at("finger1-3.R"), at("finger3-3.R"), at("finger2-3.R")
    wrist = at("wrist.R", "head")
    knuckle2, knuckle5 = at("finger2-1.R", "head"), at("finger5-1.R", "head")
    if grip == "point":
        hold = index
    else:
        hold = (thumb + (middle + index) / 2) / 2
    along = (hold - wrist).normalized()
    across = (knuckle2 - knuckle5).normalized()
    palm = along.cross(across).normalized()
    if (thumb - (knuckle2 + knuckle5) / 2).dot(palm) < 0:
        palm.negate()
    arm = body.copy()
    arm.data = body.data.copy()
    bpy.context.collection.objects.link(arm)
    keep(body, hand_groups + ["lowerarm02.R"])
    keep(arm, ["lowerarm01.R", "lowerarm02.R"])
    root = bpy.data.objects.new("Hand root", None)
    bpy.context.collection.objects.link(root)
    for o, m, thick, noise in ((body, fabric("Glove", glove, 0.46, 9, 0.22), 0.0009, 0.0), (arm, fabric("Sleeve", sleeve, 0.92, 45, 0.30, 0.25), 0.008, 0.006)):
        o.data.materials.clear()
        o.data.materials.append(m)
        for x in [x for x in o.modifiers if x.type == "MASK"]:
            o.modifiers.remove(x)
        s = o.modifiers.new("Smooth", "SUBSURF")
        s.levels = s.render_levels = 2
        d = o.modifiers.new("Thickness", "DISPLACE")
        d.strength, d.mid_level = thick, 0.0
        if noise:
            t = bpy.data.textures.new("Folds", "CLOUDS")
            t.noise_scale = 0.045
            w = o.modifiers.new("Folds", "DISPLACE")
            w.texture, w.strength, w.mid_level = t, noise * 2, 0.4
        for p in o.data.polygons:
            p.use_smooth = True
            p.material_index = 0
    rig.parent = root
    rig.hide_render = True
    return root, hold, along, palm


def frame(along, palm):
    a = Vector(along).normalized()
    p = (Vector(palm) - a * Vector(palm).dot(a)).normalized()
    return Matrix((a, p, a.cross(p))).transposed()


def put(hand, target, along, palm):
    """Move the hand so its grip point sits on `target`, reaching `along`, with its palm facing `palm`."""
    root, hold, a, p = hand
    r = frame(along, palm) @ frame(a, p).inverted()
    k = 10.0                                    # metres to scene units
    root.matrix_world = Matrix.Translation(Vector(target)) @ (r * k).to_4x4() @ Matrix.Translation(-hold)
    root.matrix_world.col[3][3] = 1.0
