"""Stage 1: dump rest-pose facts from the .blend to generated/ir. Interprets nothing, saves nothing.

blender -b FILE.blend -P blender/extract.py -- OUT_DIR COLLECTION
"""
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import bpy

out, coll_name = Path(sys.argv[-2]), sys.argv[-1]


def mat(m):
    return [list(r) for r in m]


def props(x):
    res = {}
    for k, v in x.items():
        v = v.to_list() if hasattr(v, "to_list") else v
        if isinstance(v, (int, float, str, bool, list)):
            res[k] = v
    return res


def main():
    coll = bpy.data.collections.get(coll_name)
    if coll is None:
        raise RuntimeError(f"collection {coll_name!r} not found")
    objs = sorted(coll.all_objects, key=lambda o: o.name)
    arms = [o for o in objs if o.type == "ARMATURE"]
    if len(arms) != 1:
        raise RuntimeError(f"expected 1 armature in {coll_name!r}, found {[a.name for a in arms]}")
    arm = arms[0]

    shutil.rmtree(out / "meshes", ignore_errors=True)
    (out / "meshes").mkdir(parents=True)

    # Record visibility, then unhide in memory so modifiers are evaluated. Rest pose bypasses IK.
    hidden = {o.name: not o.visible_get() for o in objs}
    for o in objs:
        o.hide_viewport = False
        o.hide_set(False)
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()

    bones = []
    for b in arm.data.bones:
        p = arm.pose.bones[b.name]
        ik = [c for c in p.constraints if c.type == "IK" and not c.mute and c.target == arm]
        frame = arm.matrix_world @ b.matrix_local
        bones.append({
            "name": b.name,
            "parent": b.parent.name if b.parent else None,
            "head": list(arm.matrix_world @ b.head_local),
            "tail": list(arm.matrix_world @ b.tail_local),
            "rot": mat(frame.to_3x3().normalized()),
            "free": [x for x in "xyz" if not getattr(p, f"lock_ik_{x}")],
            "limits": {x: [math.degrees(getattr(p, f"ik_min_{x}")), math.degrees(getattr(p, f"ik_max_{x}"))]
                       for x in "xyz" if getattr(p, f"use_ik_limit_{x}")},
            "rotation_mode": p.rotation_mode,
            "ik_target": ik[0].subtarget if ik else None,
            "props": {**props(b), **props(p)},
        })

    objects = []
    for o in objs:
        if o is arm:
            continue
        chain, q = [], o  # object ancestors up to the bone that carries them
        while q.parent is not None and q.parent is not arm:
            q = q.parent
            chain.append(q.name)
        loc, rot, scale = o.matrix_world.decompose()
        rec = {
            "name": o.name, "type": o.type, "hidden": hidden[o.name],
            "bone": q.parent_bone if q.parent is arm and q.parent_type == "BONE" else None,
            "parents": chain, "pos": list(loc), "rot": mat(rot.to_matrix()),
            "scale": [abs(s) for s in scale], "props": props(o),
        }
        if o.type == "EMPTY":
            rec["empty"] = {"shape": o.empty_display_type, "size": o.empty_display_size}
        elif o.type == "MESH":
            ev = o.evaluated_get(dg)
            me = ev.to_mesh()
            me.calc_loop_triangles()
            flip = o.matrix_world.determinant() < 0
            fname = f"meshes/{o.name}.obj"
            with open(out / fname, "w") as f:
                for v in me.vertices:
                    f.write("v %.8f %.8f %.8f\n" % tuple(o.matrix_world @ v.co))
                for t in me.loop_triangles:
                    a, b, c = (i + 1 for i in t.vertices)
                    f.write(f"f {a} {c} {b}\n" if flip else f"f {a} {b} {c}\n")
            rec["mesh"] = fname
            ev.to_mesh_clear()
        objects.append(rec)

    src = Path(bpy.data.filepath)
    (out / "robot.json").write_text(json.dumps({
        "meta": {"source": src.name, "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                 "blender": bpy.app.version_string, "unit_scale": bpy.context.scene.unit_settings.scale_length,
                 "fps": bpy.context.scene.render.fps, "mesh_frame": "world, rest pose"},
        "bones": bones, "objects": objects}, indent=1))
    print(f"extract: {len(bones)} bones, {len(objects)} objects -> {out}")


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    sys.exit(1)
