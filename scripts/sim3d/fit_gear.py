"""SIMULATED clip: a gloved worker lifts a planet gear out of the tray and fits it on its pin.

    Blender -b -P scripts/sim3d/fit_gear.py -- --out <folder> --width 960 --samples 24 [--frames 0:144:12] [--check]

The hand is driven by a few written poses joined with smooth, human-like timing (minimum jerk). The gear is held
until its bore is on the pin, then it slides down by itself, because fingers do not fit inside the ring.
"""
import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gearbox as G  # noqa: E402
import hand as H  # noqa: E402

FPS, LAST = 24, 124
PIN = tuple(G.ORBIT * f(math.radians(G.AT[2])) for f in (math.cos, math.sin))
NEST = (143.0, 4.0)
SEAT = G.FLOOR + 1.0                            # underside of a seated gear
LET_GO = 27.0                                   # underside when the fingers open: bore on the pin, tips above the ring
CLOSED = {1: (4, 10, 14), 2: (30, 26, 14), 3: (33, 28, 16), 4: (46, 40, 24), 5: (56, 46, 30)}
OPENED = {1: (-10, 2, 6), 2: (15, 15, 8), 3: (18, 17, 9), 4: (34, 30, 18), 5: (46, 38, 25)}
RELAXED = {1: (2, 12, 14), 2: (26, 26, 16), 3: (32, 30, 18), 4: (38, 34, 20), 5: (42, 36, 22)}
# time in s, underside of the gear (x, y, z), gear turn in degrees from meshing, how far the hand tips over
PATH = [(0.0, (NEST[0], NEST[1], 16.0), 26, 0.0), (0.55, (112, -2, 78), 20, 0.05), (1.35, (PIN[0] + 5, PIN[1] - 1, 63), 9, 0.0),
        (1.75, (PIN[0], PIN[1], 47), 6, 0.0), (2.05, (PIN[0] + 0.5, PIN[1], 45.5), -4, 0.0), (2.35, (PIN[0], PIN[1], 45), 0, 0.0),
        (2.85, (PIN[0], PIN[1], LET_GO), 0, 0.0)]
AWAY = [(2.85, (PIN[0], PIN[1], LET_GO)), (3.15, (PIN[0] + 1, PIN[1] - 1, LET_GO + 5)), (3.75, (PIN[0] + 45, PIN[1] - 25, 62)),
        (4.6, (225, -105, 95)), (6.0, (330, -190, 110))]


def ease(t):
    t = min(1.0, max(0.0, t))
    return t ** 3 * (10 - 15 * t + 6 * t * t)


def along_path(rows, t):
    """Smooth position through timed points: Catmull-Rom, so that the hand does not stop at each one."""
    if t <= rows[0][0]:
        return Vector(rows[0][1])
    for i in range(len(rows) - 1):
        t0, t1 = rows[i][0], rows[i + 1][0]
        if t <= t1:
            p = [Vector(rows[max(0, min(len(rows) - 1, k))][1]) for k in (i - 1, i, i + 1, i + 2)]
            w = [rows[max(0, min(len(rows) - 1, k))][0] for k in (i - 1, i, i + 1, i + 2)]
            m0 = (p[2] - p[0]) / max(1e-6, w[2] - w[0]) if 0 < i else Vector((0, 0, 60)) if rows is PATH else Vector()
            m1 = (p[3] - p[1]) / max(1e-6, w[3] - w[1]) if i + 2 < len(rows) else Vector()
            u, h = (t - t0) / (t1 - t0), t1 - t0
            return ((2 * u ** 3 - 3 * u * u + 1) * p[1] + (u ** 3 - 2 * u * u + u) * h * m0
                    + (3 * u * u - 2 * u ** 3) * p[2] + (u ** 3 - u * u) * h * m1)
    return Vector(rows[-1][1])


def number(rows, t, k):
    for a, b in zip(rows, rows[1:]):
        if t <= b[0]:
            return a[k] + (b[k] - a[k]) * ease((t - a[0]) / (b[0] - a[0]))
    return rows[-1][k]


def wander(t, seed):
    """A hand is never quite still: under half a millimetre of slow drift."""
    return 0.45 * (math.sin(2.1 * t + seed) + 0.5 * math.sin(5.3 * t + 2 * seed)) / 1.5


def fingers(rig, t):
    out = {}
    for f in range(1, 6):
        lag = 0.02 * f                          # the fingers do not all open at once
        k = ease((t - 2.86 - lag) / 0.24)
        r = ease((t - 3.4 - lag) / 0.7)
        for j in range(3):
            a = CLOSED[f][j] + (OPENED[f][j] - CLOSED[f][j]) * k
            out[f, j + 1] = a + (RELAXED[f][j] - a) * r
    for (f, j), deg in out.items():
        b = rig.pose.bones[f"finger{f}-{j}.R"]
        b.rotation_mode = "XYZ"
        b.rotation_euler = (math.radians(deg), 0, 0)
        b.keyframe_insert("rotation_euler", index=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--frames", default=f"0:{LAST + 1}:1")
    p.add_argument("--check", action="store_true", help="print the grip's width and the clearances, render nothing")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    H.GRIPS["clip"] = CLOSED
    root, hold, toward, _ = H.make("clip", glove=(0.030, 0.105, 0.26))
    rig = next(o for o in root.children if o.type == "ARMATURE")
    tip = lambda n: rig.matrix_world @ rig.pose.bones[n].tail
    pinch = (tip("finger2-3.R") + tip("finger3-3.R")) / 2 - tip("finger1-3.R")
    width = pinch.length * 1000
    print(f"GRIP tips {width:.1f} mm apart; the gear is {G.M * G.ZP + 2 * 0.95 * G.M:.1f} mm across")
    if a.check:
        return
    G.scene(2, tray_gear=False)
    turn, _ = G.phases()
    before = set(bpy.data.objects)
    G.planet((0, 0), turn[2], bpy.data.materials["Ground steel"], bpy.data.materials["Bronze"], z=0.0, name="Planet in hand")
    gear = list(set(bpy.data.objects) - before)
    rest = {o: o.location.copy() for o in gear}
    G.light_up(None, 0)
    tangent = Vector((0.5, 0.866, 0.0))
    for f in range(LAST + 1):
        t = f / FPS
        s.frame_set(f)
        held = t < 2.85
        g = along_path(PATH, min(t, 2.85))
        spin = math.radians(number([(r[0], r[2]) for r in PATH], min(t, 2.85), 1))
        if held:
            g += Vector((wander(t, 1), wander(t, 2), wander(t, 3) * 0.6)) * (1 - ease((t - 2.3) / 0.3))
            grip = g
        else:                                   # it slides down the pin on its oil film, then settles
            u = min(1.0, (t - 2.93) / 0.22) if t > 2.93 else 0.0
            g = Vector((PIN[0], PIN[1], LET_GO + (SEAT - LET_GO) * u * u))
            grip = along_path(AWAY, t) + Vector((wander(t, 1), wander(t, 2), wander(t, 3)))
        for o in gear:
            o.location = rest[o] + g * G.U
            o.rotation_euler = (0, 0, spin)
            o.keyframe_insert("location")
            o.keyframe_insert("rotation_euler")
        # the elbow follows at a third of the hand's travel, which turns the forearm the way a real one turns
        at_ = Vector((grip.x, grip.y, grip.z + G.FACE - 5.0))
        elbow = Vector((275, -150, 330)) + (at_ - Vector((PIN[0], PIN[1], 60))) * 0.34
        reach = (at_ - elbow).normalized()
        yaw = math.radians(14) * (1 - ease(t / 1.3)) + spin * 0.6
        across = Vector((tangent.x * math.cos(yaw) - tangent.y * math.sin(yaw), tangent.x * math.sin(yaw) + tangent.y * math.cos(yaw), 0))
        H.put((root, hold, toward, pinch), at_ * G.U, reach, across)
        root.rotation_mode = "QUATERNION"
        for c in ("location", "rotation_quaternion", "scale"):
            root.keyframe_insert(c)
        fingers(rig, t)
    G.camera((-1.35, -4.3, 4.1), (0.46, 0.02, 0.40), 52, focus=(0.4, -0.2, 0.4))
    G.quality(a.width, a.samples)
    s.render.use_persistent_data = True
    s.render.use_motion_blur, s.render.motion_blur_shutter = True, 0.45
    s.render.fps = FPS
    first, last, step = (int(v) for v in a.frames.split(":"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for f in range(first, last, step):
        path = Path(a.out).resolve() / f"{f:04d}.png"
        if path.exists():
            continue                            # so a stopped render picks up where it was
        s.frame_set(f)
        s.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
