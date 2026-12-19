"""Make the two-sided animation file from the one-sided drivetrain file.

blender -b DRIVETRAIN.blend -P blender/mirror.py -- OUT.blend volumes.json COLLECTION

Everything .R is mirrored to .L, quaternion bones become XYZ Euler, and the foot volumes are added on the body bone.
The drivetrain file is not changed. If OUT exists, its Actions are carried over and the old file is kept as a backup.
"""
import hashlib
import json
import shutil
import sys
import traceback
from pathlib import Path

import bpy
from mathutils import Matrix

out, vol_file, coll_name = Path(sys.argv[-3]), Path(sys.argv[-2]), sys.argv[-1]
S = Matrix.Diagonal((-1, 1, 1, 1))
COLORS = {"reach": (0.6, 0.6, 0.6, 0.15), "clear": (0.95, 0.65, 0.1, 0.25), "strong": (0.1, 0.8, 0.3, 0.4)}


def left(n):
    return n[:-2] + ".L" if n.endswith(".R") else n


def mirror_bones(arm):
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    right = [b.name for b in eb if b.name.endswith(".R")]
    for n in right:
        b = eb[n]
        c = eb.new(left(n))
        c.head, c.tail = S @ b.head, S @ b.tail
        c.align_roll(S.to_3x3() @ b.z_axis)
        for a in ("use_deform", "use_inherit_rotation", "inherit_scale", "use_local_location"):
            setattr(c, a, getattr(b, a))
        for col in b.collections:
            col.assign(c)
    for n in right:
        b, c = eb[n], eb[left(n)]
        if b.parent:
            c.parent = eb[left(b.parent.name)]
        c.use_connect = b.use_connect
    bpy.ops.object.mode_set(mode="OBJECT")

    for n in right:
        p, q = arm.pose.bones[n], arm.pose.bones[left(n)]
        for k, v in p.items():
            q[k] = v
        for k, v in p.bone.items():
            q.bone[k] = v
        q.rotation_mode = p.rotation_mode
        q.lock_location, q.lock_rotation, q.lock_scale = p.lock_location, p.lock_rotation, p.lock_scale
        q.custom_shape = p.custom_shape
        q.ik_stretch = p.ik_stretch
        for x in "xyz":
            for a in ("lock_ik_", "use_ik_limit_", "ik_stiffness_"):
                setattr(q, a + x, getattr(p, a + x))
            lo, hi = getattr(p, "ik_min_" + x), getattr(p, "ik_max_" + x)
            if x != "x":  # local X is negated, so Y and Z angles change sign
                lo, hi = -hi, -lo
            setattr(q, "ik_min_" + x, lo)
            setattr(q, "ik_max_" + x, hi)
        for c in p.constraints:
            d = q.constraints.copy(c)
            for a in ("subtarget", "pole_subtarget"):
                if getattr(c, a, ""):
                    setattr(d, a, left(getattr(c, a)))
            if c.type != "IK":
                print(f"WARNING: {n}: {c.type} constraint copied as is, check its axes on the left side")
    # local X must be negated, or mirrored animation would turn the wrong way
    flip = Matrix.Diagonal((-1, 1, 1))
    for n in right:
        b, c = arm.data.bones[n], arm.data.bones[left(n)]
        want = S.to_3x3() @ b.matrix_local.to_3x3() @ flip
        err = max(abs(x) for r in (want - c.matrix_local.to_3x3()) for x in r)
        if err > 1e-4 or (S @ b.head_local - c.head_local).length > 1e-6:
            raise RuntimeError(f"{n}: mirrored bone is off by {err}")
    return len(right)


def mirror_objects(arm, coll):
    bpy.context.view_layer.update()
    src = [o for o in coll.all_objects if o is not arm]
    side = {}
    for o in src:
        q = o
        while q.parent and q.parent is not arm:
            q = q.parent
        side[o] = o.name.endswith(".R") or q.parent_bone.endswith(".R")
        if side[o] and not o.name.endswith(".R"):
            print(f"WARNING: {o.name} has no .R suffix but sits on {q.parent_bone}, mirrored")
    copies = {}
    for o in src:
        if side[o]:
            c = o.copy()  # shares the mesh, mirrored by its transform
            c.name = left(o.name) if o.name.endswith(".R") else o.name + ".L"
            coll.objects.link(c)
            copies[o] = c
    want = {}
    for o, c in copies.items():
        if o.parent in copies:
            c.parent = copies[o.parent]
        c.parent_bone = left(o.parent_bone)
        want[c] = S @ o.matrix_world
    # parents first, so that children land in the right place
    for c in sorted(want, key=lambda c: 0 if c.parent is arm else 1 + (c.parent.parent is not arm)):
        bpy.context.view_layer.update()
        c.matrix_world = want[c]
    bpy.context.view_layer.update()
    for o, c in copies.items():
        err = max(abs(x) for r in (c.matrix_world - want[c]) for x in r)
        if err > 1e-5:
            raise RuntimeError(f"{c.name}: mirrored object is off by {err}")
        c.hide_set(o.hide_get())
    return len(copies)


def add_volumes(arm, data):
    body = next(b.parent for b in arm.data.bones if b.name.startswith("SRV-") and b.parent
                and b.parent.name.split("-")[0] not in ("JNT", "LNK"))
    coll = bpy.data.collections.new("volumes")
    bpy.context.scene.collection.children.link(coll)
    mats = {}
    for layer, rgba in COLORS.items():
        m = mats[layer] = bpy.data.materials.new(f"VOL-{layer}")
        m.diffuse_color = rgba
    for v in data["volumes"]:
        for name, sx in ((v["name"], 1), (left(v["name"]), -1)):
            me = bpy.data.meshes.new(name)
            me.from_pydata([(sx * x, y, z) for x, y, z in v["verts"]], [],
                           [f if sx > 0 else f[::-1] for f in v["faces"]])
            me.materials.append(mats[v["layer"]])
            o = bpy.data.objects.new(name, me)
            coll.objects.link(o)
            o.color = COLORS[v["layer"]]
            o.parent, o.parent_type, o.parent_bone = arm, "BONE", body.name
            bpy.context.view_layer.update()
            o.matrix_world = Matrix.Identity(4)
            o.hide_select = True
            o.hide_render = True
            if v["layer"] == "reach":
                o.display_type = "WIRE"
    print(f"mirror: {2 * len(data['volumes'])} volumes on {body.name}")


def keep_actions(arm):
    if not out.exists():
        return
    backup = out.with_name(out.stem + "_backup.blend")
    shutil.copy2(out, backup)
    # read from the backup: Blender refuses to overwrite a file it has loaded data from
    with bpy.data.libraries.load(str(backup), link=False) as (src, dst):
        dst.actions = list(src.actions)
    acts = [a for a in dst.actions if a]
    if any(a.library for a in acts):
        raise RuntimeError("actions were linked instead of copied")
    for lib in list(bpy.data.libraries):
        if Path(bpy.path.abspath(lib.filepath)).resolve() == backup.resolve():
            bpy.data.libraries.remove(lib)
    for a in acts:
        a.use_fake_user = True
    if acts:
        ad = arm.animation_data_create()
        ad.action = acts[0]
        if ad.action_slot is None and ad.action_suitable_slots:
            ad.action_slot = ad.action_suitable_slots[0]
    print(f"mirror: kept {len(acts)} action(s) {[a.name for a in acts]}, previous file saved as {backup.name}")


def main():
    src = Path(bpy.data.filepath)
    if out.resolve() == src.resolve():
        raise RuntimeError("output would overwrite the drivetrain file")
    data = json.loads(vol_file.read_text())
    if data["sha256"] != hashlib.sha256(src.read_bytes()).hexdigest():
        raise RuntimeError("volumes.json was made from a different version of this .blend, run make mirror")
    coll = bpy.data.collections[coll_name]
    arm = next(o for o in coll.all_objects if o.type == "ARMATURE")
    if any(b.name.endswith(".L") for b in arm.data.bones):
        raise RuntimeError("this file already has .L bones")
    pose = arm.data.pose_position
    arm.data.pose_position = "REST"  # IK would shift things slightly
    nb = mirror_bones(arm)
    no = mirror_objects(arm, coll)
    add_volumes(arm, data)
    n = 0
    for p in arm.pose.bones:
        if p.rotation_mode == "QUATERNION":
            p.rotation_mode = "XYZ"
            n += 1
    arm.data.pose_position = pose
    keep_actions(arm)
    bpy.ops.wm.save_as_mainfile(filepath=str(out), copy=True)
    print(f"mirror: {nb} bones and {no} objects mirrored, {n} bones set to XYZ Euler -> {out}")


try:
    main()
except Exception:
    traceback.print_exc()
    sys.exit(1)
