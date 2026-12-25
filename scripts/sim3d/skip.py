"""SIMULATED plain layout: a worker starts to close the gearbox while one planet gear is still in the tray. 5 s, 24 fps.

    Blender -b -P scripts/sim3d/skip.py -- --out <folder> [--width 1280] [--frames 0:120:1]

A gloved left hand takes the cover by its boss, lifts it towards the gearbox, stops, and puts it back. The open gearbox stays in
plain view the whole time, so the app can judge it. Matte colors on purpose: a video model repaints this layout.
"""
import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_gear as F  # noqa: E402
import gearbox as G  # noqa: E402
import hand as H  # noqa: E402

FPS, FRAMES = 24, 120
HOME, TOP = Vector((-205, 40, 0)), 15.0         # where the cover lies; top of its boss
# time in s, position of the cover (x, y, z), its tilt in degrees
COVER = [(0.0, (-205, 40, 0), 0), (0.55, (-205, 40, 0), 0), (1.0, (-190, 34, 52), 5), (1.75, (-112, 8, 84), 7), (2.2, (-108, 6, 84), 7),
         (3.0, (-110, 7, 83), 6), (3.75, (-180, 32, 45), 4), (4.3, (-205, 40, 0), 0), (6.0, (-205, 40, 0), 0)]
REACH = [(0.0, (-60, -30, 50)), (0.45, (0, 0, 0)), (4.4, (0, 0, 0)), (4.8, (-60, -30, 60)), (5.4, (-190, -90, 120))]
GRIP = {1: (0, 14, 14), 2: (22, 24, 12), 3: (25, 26, 14), 4: (36, 34, 20), 5: (46, 40, 24)}
GLOVE = (0.62, 0.20, 0.03)                      # another worker, other gloves


def track(rows, t):
    for a, b in zip(rows, rows[1:]):
        if t <= b[0]:
            u = F.ease((t - a[0]) / (b[0] - a[0]))
            return Vector(a[1]).lerp(Vector(b[1]), u), (a[2] + (b[2] - a[2]) * u if len(a) > 2 else 0)
    return Vector(rows[-1][1]), 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--frames", default=f"0:{FRAMES}:1")
    p.add_argument("--elbow", type=float, nargs=3, default=(-430, -60, 300))
    p.add_argument("--palm", type=float, nargs=3, default=(0.15, 0.25, -0.95))
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    H.GRIPS["cover"] = GRIP
    hand = H.make("cover", glove=GLOVE)
    root = hand[0]
    G.scene(2)
    G.light_up(None, 0)
    lid = [o for o in bpy.data.objects if o.name.startswith("Cover")]
    rest = [(o, o.matrix_world.copy()) for o in lid]
    for m in bpy.data.materials:
        b = m.node_tree.nodes.get("Principled BSDF") if m.use_nodes else None
        if b:
            for k in ("Roughness", "Normal"):
                for link in list(b.inputs[k].links):
                    m.node_tree.links.remove(link)
            b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = 0.8, 0
    G.camera((-1.35, -4.3, 4.1), (0.46, 0.02, 0.40), 52)
    G.quality(a.width, 16)
    s.render.engine = next(i.identifier for i in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items if "EEVEE" in i.identifier)
    out = Path(a.out).resolve()
    flip = Matrix.Diagonal((-1, 1, 1, 1))
    first, last, by = (int(v) for v in a.frames.split(":"))
    for f in range(first, last, by):
        t = f / FPS
        at, tilt = track(COVER, t)
        middle = Vector((HOME.x, HOME.y, 0))
        move = Matrix.Translation(at * G.U) @ Matrix.Rotation(math.radians(tilt), 4, "Y") @ Matrix.Translation(-middle * G.U)
        for o, m in rest:
            o.matrix_world = move @ m
        shake = Vector((F.wander(t, 1), F.wander(t, 2), F.wander(t, 3) * 0.6))
        away, _ = track(REACH, t)
        grip = at + away + Vector((0, 0, TOP - 3)) + shake * (1 if away.length > 1 else 0)
        elbow = Vector(a.elbow) + (at - HOME) * 0.6
        along = (grip - elbow).normalized()
        # the hand is a right hand: pose it in the mirror, then flip the whole thing
        H.put(hand, Vector((-grip.x, grip.y, grip.z)) * G.U, (-along.x, along.y, along.z), a.palm)
        root.matrix_world = flip @ root.matrix_world
        s.render.filepath = str(out / f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
