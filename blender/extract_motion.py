"""Sample every Action on the robot: foot positions, body motion and servo angles per frame. Saves nothing to the .blend.

blender -b ANIMATION.blend -P blender/extract_motion.py -- OUT.json COLLECTION
"""
import json
import sys
import traceback
from pathlib import Path

import bpy

out, coll_name = Path(sys.argv[-2]), sys.argv[-1]


def mat(m):
    return [list(r) for r in m]


def main():
    sc, vl = bpy.context.scene, bpy.context.view_layer
    arm = next(o for o in bpy.data.collections[coll_name].all_objects if o.type == "ARMATURE")
    arm.data.pose_position = "POSE"
    bones, pose = arm.data.bones, arm.pose.bones
    root = next(b for b in bones if b.parent is None and b.name.split("-")[0] not in ("CTRL", "IK"))
    srv = [b for b in bones if b.name.startswith("SRV-")]
    body = next(b.parent for b in srv if b.parent and b.parent.name.split("-")[0] not in ("JNT", "LNK"))
    eff = [b for b in bones if b.name.startswith("EFF-") and any(c.type == "IK" for c in pose[b.name].constraints)]

    def servo(b):
        rest = b.parent.matrix_local.inverted() @ b.matrix_local
        now = pose[b.parent.name].matrix.inverted() @ pose[b.name].matrix
        return (rest.inverted() @ now).to_euler().x

    clips = []
    ad = arm.animation_data_create()
    for tr in ad.nla_tracks:
        tr.mute = True
    for act in bpy.data.actions:
        ad.action = act
        if ad.action_slot is None:
            if not ad.action_suitable_slots:
                print(f"action {act.name}: not for the armature, skipped")
                continue
            ad.action_slot = ad.action_suitable_slots[0]
        for p in pose:
            p.matrix_basis.identity()
        a, b = (round(f) for f in act.frame_range)
        frames = []
        for f in range(a, b + 1):
            sc.frame_set(f)
            vl.update()
            # each transform maps rest-pose coordinates to posed coordinates
            frames.append({
                "frame": f,
                "root": mat(pose[root.name].matrix @ root.matrix_local.inverted()),
                "body": mat(pose[body.name].matrix @ body.matrix_local.inverted()),
                "feet": {e.name: list(pose[e.name].tail) for e in eff},
                "servos": {s.name: servo(s) for s in srv},
            })
        clips.append({"name": act.name, "frames": frames})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "source": Path(bpy.data.filepath).name, "fps": sc.render.fps / sc.render.fps_base, "body": body.name,
        "rest": {b.name: [list(b.head_local), list(b.tail_local)] for b in bones}, "clips": clips}))
    print(f"extract_motion: {[(c['name'], len(c['frames'])) for c in clips]} -> {out}")


try:
    main()
except Exception:
    traceback.print_exc()
    sys.exit(1)
