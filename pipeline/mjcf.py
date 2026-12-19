"""Build the MJCF body tree, hinges, closed chains, actuators and colliders."""
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import mass as M
from .ir import key

AXES = {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}


def fmt(a):
    return " ".join(f"{x:.9g}" for x in np.atleast_1d(a))


def quat(R):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
    return q


class Builder:
    def __init__(self, robot, cfg, servos, materials, out):
        self.r, self.cfg, self.servos, self.mat, self.out = robot, cfg, servos, materials, Path(out)
        self.warn = robot.warnings
        self.parts = {}    # body -> [(name, mass, com, inertia)]
        self.objs = {}     # body -> [Obj]
        root = robot.root
        self.frame = {b.name: (b.rot, b.head) for b in robot.bones.values()}
        self.frame[root.name] = (np.eye(3), root.head)  # world-aligned, so the free joint reads naturally
        for o in robot.objects:
            self.objs.setdefault(robot.body_of(o.bone), []).append(o)
        self._masses()

    def density(self, rule):
        return self.mat[rule["material"]]["density"]

    def servo_spec(self, bone):
        rules = self.servos.get("assign", []) + [{"match": "*", "servo": self.servos["default"]}]
        name = bone.props.get("servo", M.match(rules, bone.name)["servo"])
        if name not in self.servos:
            raise KeyError(f"{bone.name}: servo type {name!r} is not in servos.yaml")
        return self.servos[name]

    def _add(self, body, name, part):
        self.parts.setdefault(body, []).append((name, *part))

    def _masses(self):
        srv = {key(b.name): b for b in self.r.bones.values() if b.kind == "SRV"}
        done = set()
        for body, objs in self.objs.items():
            for o in objs:
                if o.kind == "MASS":
                    self._add(body, o.name, (float(o.props["kg"]), o.pos, np.zeros((3, 3))))
                if o.kind != "VIS":
                    continue
                rule = M.match(self.mat["parts"], o.name)
                if rule["mode"] == "shell":
                    A, com, I = M.sheet(o.verts, o.faces)
                    k = rule["thickness"] * self.density(rule)
                    self._add(body, o.name, (A * k, com, I * k))
                    continue
                V, com, I, holes = M.solid(o.verts, o.faces)
                lo, hi = o.verts.min(0), o.verts.max(0)
                if V <= 0 or (com < lo).any() or (com > hi).any():
                    raise ValueError(f"{o.name}: no usable volume ({V:.3g} m^3), check its normals or use mode: shell")
                if rule["mode"] == "servo":
                    k_ = key(o.name).removeprefix("servo_")
                    if k_ not in srv:
                        raise ValueError(f"{o.name}: no matching bone SRV-{k_}")
                    done.add(k_)
                    k = self.servo_spec(srv[k_])["mass"] / V
                else:
                    k = self.density(rule) * rule["infill"]
                    if holes:
                        self.warn.append(f"`{o.name}`: {holes} hole(s) in the mesh, capped to compute its volume")
                self._add(body, o.name, (V * k, com, I * k))
        for k_, b in srv.items():
            if k_ not in done:
                self.warn.append(f"`{b.name}`: no servo mesh, its mass is a point at the bone head")
                self._add(self.r.body_of(b.parent), f"servo {k_}", (self.servo_spec(b)["mass"], b.head, np.zeros((3, 3))))
        self.bare = set()
        for b in self.r.bones.values():
            if b.kind in ("SRV", "ROD") and not any(o.kind == "VIS" for o in self.objs.get(b.name, [])):
                self.bare.add(b.name)
                c = self.mat["bare_link"]
                self._add(b.name, f"stand-in {b.name}", M.capsule(b.head, b.tail, c["radius"], self.density(c)))
                self.warn.append(f"`{b.name}`: no mesh, using a {2000 * c['radius']:g} mm capsule")

    def local(self, body, p):
        R, o = self.frame[body]
        return R.T @ (np.asarray(p) - o)

    def lowest(self):
        z = []
        for o in self.r.objects:
            if o.kind != "COL":
                continue
            if o.verts is not None:
                z.append(o.verts[:, 2].min())
            elif o.empty["shape"] == "SPHERE":
                z.append(o.pos[2] - o.empty["size"] * o.scale.max())
            else:
                z.append(o.pos[2] - np.abs(o.rot[2]) @ (o.scale * o.empty["size"]))
        return min(z, default=0.0)

    def battery(self, root_xml, sliders):
        b = self.cfg.get("battery")
        if not b or not b["enabled"]:
            return
        def xyz(v):  # forward is -Y, the robot's left is +X
            return np.array([v["left"], v["fwd"], v["up"]]) * 1e-3
        pos = xyz(b["pos"]) * [1, -1, 1]
        e = ET.SubElement(root_xml, "body", name="battery", pos=fmt(pos - self.r.root.head))
        if sliders:
            lim = b["slider_range"] * 1e-3
            kp = 2e4
            for n, ax in (("fwd", "0 -1 0"), ("left", "1 0 0"), ("up", "0 0 1")):
                ET.SubElement(e, "joint", name=f"battery_{n}", type="slide", axis=ax, range=fmt([-lim, lim]),
                              damping=fmt(2 * np.sqrt(kp * b["mass"])))
                ET.SubElement(self.act, "position", name=f"battery_{n}", joint=f"battery_{n}", kp=fmt(kp),
                              ctrlrange=fmt([-lim, lim]))
        ET.SubElement(e, "geom", {"class": "visual"}, name="battery", type="box", size=fmt(xyz(b["size"]) / 2),
                      mass=fmt(b["mass"]), rgba="0.85 0.75 0.1 1")

    def build(self, fixed, sliders=False):
        c = self.cfg["sim"]
        x = ET.Element("mujoco", model="tortoise_fixed" if fixed else "tortoise")
        ET.SubElement(x, "compiler", angle="radian", meshdir="meshes", autolimits="true")
        ET.SubElement(x, "option", timestep=fmt(c["timestep"]), integrator="implicitfast", solver="Newton",
                      iterations=str(c["iterations"]), tolerance=fmt(c["tolerance"]), cone="elliptic", impratio="10")
        ET.SubElement(ET.SubElement(x, "visual"), "global", offwidth="1280", offheight="960")
        ET.SubElement(x, "statistic", extent="0.35", center="0 0 0.08")
        d = ET.SubElement(x, "default")
        ET.SubElement(ET.SubElement(d, "default", {"class": "visual"}), "geom", contype="0", conaffinity="0", group="2")
        ET.SubElement(ET.SubElement(d, "default", {"class": "robot_col"}), "geom", contype="2", conaffinity="1",
                      group="3", rgba="0.2 0.8 0.3 0.4", friction=fmt([c["foot_friction"], 0.005, 0.0001]),
                      priority="1", solref=fmt(c["contact_solref"]), solimp=fmt(c["contact_solimp"]))
        ET.SubElement(d, "site", size="0.0015", group="4", rgba="1 0.1 0.1 1")
        self.asset = ET.SubElement(x, "asset")
        ET.SubElement(self.asset, "texture", name="grid", type="2d", builtin="checker", rgb1="0.75 0.77 0.8",
                      rgb2="0.65 0.67 0.7", width="300", height="300")
        ET.SubElement(self.asset, "material", name="grid", texture="grid", texrepeat="20 20")
        wb = ET.SubElement(x, "worldbody")
        ET.SubElement(wb, "light", pos="0.3 -0.5 1.5", dir="-0.2 0.3 -1", type="directional")
        ET.SubElement(wb, "geom", name="floor", type="plane", size="2 2 0.05", material="grid", contype="1",
                      conaffinity="2")
        self.eq = ET.Element("equality")
        self.act = ET.Element("actuator")
        self.sites = {}
        for b in self.r.bones.values():  # rod ends, and the points they connect to
            if b.kind == "ROD":
                t = self.r.bones.get(b.ik_target)
                if t is None:
                    raise ValueError(f"{b.name}: needs an IK constraint to its MCH- bone")
                self.sites.setdefault(b.name, []).append((b.name + "_tail", b.tail))
                self.sites.setdefault(self.r.body_of(t.name), []).append((t.name, t.head))
            if b.kind == "EFF" and b.ik_target:  # the point that follows the IK target
                self.sites.setdefault(self.r.body_of(b.name), []).append((b.name, b.tail))
        root = self.r.root
        z = self.cfg["hang_height"] if fixed else -self.lowest()
        self._body(wb, root, [root.head[0], root.head[1], root.head[2] + z], None if fixed else "free")
        self.battery(wb.find("body"), sliders)
        x.append(self.eq)
        x.append(self.act)
        ET.indent(x)
        return ET.tostring(x, encoding="unicode") + "\n"

    def _body(self, parent_xml, b, pos, root_joint=None):
        is_root = b.kind == "ROOT"
        R, _ = self.frame[b.name]
        if is_root:
            e = ET.SubElement(parent_xml, "body", name=b.name, pos=fmt(pos))
            if root_joint:
                ET.SubElement(e, "freejoint", name="root")
        else:
            pr = self.r.body_of(b.parent)
            e = ET.SubElement(parent_xml, "body", name=b.name, pos=fmt(self.local(pr, b.head)),
                              quat=fmt(quat(self.frame[pr][0].T @ R)))
            self._joints(e, b)
        if b.name not in self.parts:
            raise ValueError(f"{b.name}: body has no mass (no VIS- mesh attached)")
        m, com, I = M.combine([p[1:] for p in self.parts[b.name]])
        I = R.T @ I @ R
        ET.SubElement(e, "inertial", mass=fmt(m), pos=fmt(self.local(b.name, com)),
                      fullinertia=fmt([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))
        for o in self.objs.get(b.name, []):
            self._geom(e, b, o)
        if b.name in self.bare:
            s = self.mat["bare_link"]
            ET.SubElement(e, "geom", {"class": "visual"}, name=f"VIS-auto_{b.name}", type="capsule",
                          size=fmt(s["radius"]), rgba=fmt(s["rgba"]),
                          fromto=fmt([*self.local(b.name, b.head), *self.local(b.name, b.tail)]))
        for n, p in self.sites.get(b.name, []):
            ET.SubElement(e, "site", name=n, pos=fmt(self.local(b.name, p)))
        if b.kind == "ROD":
            c = self.cfg["sim"]
            ET.SubElement(self.eq, "connect", name=b.name, site1=b.name + "_tail", site2=b.ik_target,
                          solref=fmt(c["connect_solref"]), solimp=fmt(c["connect_solimp"]))
        for ch in self.r.bones.values():
            if ch.kind != "ROOT" and self.r.body_of(ch.name) == ch.name and self.r.body_of(ch.parent) == b.name:
                self._body(e, ch, None)

    def _joints(self, e, b):
        p = M.match(self.cfg["joints"], b.name)
        a = {"damping": fmt(p["damping"]), "armature": fmt(p["armature"])}
        if p["stiffness"]:
            a["stiffness"] = fmt(p["stiffness"])
        if b.kind == "SRV":
            if len(b.free) != 1:
                raise ValueError(f"{b.name}: a servo needs exactly one unlocked IK axis, has {b.free}")
            s, ax = self.servo_spec(b), b.free[0]
            if ax not in b.limits:
                raise ValueError(f"{b.name}: no IK limit on its free axis {ax}")
            rng = fmt(np.radians(b.limits[ax]))
            ET.SubElement(e, "joint", name=b.name, axis=AXES[ax], range=rng, armature=fmt(s["armature"]),
                          damping=fmt(s["stall_torque"] / s["no_load_speed"]), frictionloss=fmt(s["frictionloss"]))
            ET.SubElement(self.act, "position", name=b.name, joint=b.name, kp=fmt(s["kp"]), ctrlrange=rng,
                          forcerange=fmt([-s["stall_torque"], s["stall_torque"]]))
            return
        if len(b.free) == 3:
            if b.limits:
                self.warn.append(f"`{b.name}`: limits on a ball joint are not exported")
            ET.SubElement(e, "joint", name=b.name, type="ball", **a)
            return
        order = b.rotation_mode
        if sorted(order) != list("XYZ"):
            order = "XYZ"
            if len(b.free) == 2:
                self.warn.append(f"`{b.name}`: rotation mode is {b.rotation_mode}, not an Euler order; using XYZ")
        # Blender's XYZ applies X first, so X is the innermost hinge. MuJoCo lists the outermost first.
        for ax in reversed(order.lower()):
            if ax in b.free:
                j = dict(a, name=b.name if len(b.free) == 1 else f"{b.name}_{ax}", axis=AXES[ax])
                if ax in b.limits:
                    j["range"] = fmt(np.radians(b.limits[ax]))
                ET.SubElement(e, "joint", **j)

    def _geom(self, e, b, o):
        R = self.frame[b.name][0]
        pose = dict(pos=fmt(self.local(b.name, o.pos)), quat=fmt(quat(R.T @ o.rot)))
        if o.verts is not None:
            f = self.out / "meshes" / f"{o.name}.obj"
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "w") as h:
                for v in (o.verts - self.frame[b.name][1]) @ R:
                    h.write("v %.8f %.8f %.8f\n" % tuple(v))
                for t in o.faces + 1:
                    h.write("f %d %d %d\n" % tuple(t))
            if self.asset.find(f"mesh[@name='{o.name}']") is None:
                ET.SubElement(self.asset, "mesh", name=o.name, file=f.name, inertia="shell")
            if o.kind == "VIS":
                rgba = list(M.match(self.mat["parts"], o.name)["rgba"])
                extra = {}
                if o.hidden:
                    rgba[3] = self.mat["hidden_alpha"]
                    extra["group"] = "1"  # own group, so the viewer can toggle it
                ET.SubElement(e, "geom", {"class": "visual"}, name=o.name, type="mesh", mesh=o.name,
                              rgba=fmt(rgba), **extra)
            elif o.kind == "COL":
                ET.SubElement(e, "geom", {"class": "robot_col"}, name=o.name, type="mesh", mesh=o.name)
            return
        if o.kind == "SITE":
            ET.SubElement(e, "site", name=o.name, **pose)
        elif o.kind == "COL":
            size = o.scale * o.empty["size"]
            if o.empty["shape"] == "SPHERE":
                ET.SubElement(e, "geom", {"class": "robot_col"}, name=o.name, type="sphere", size=fmt(size.max()), **pose)
                site = "SITE-" + key(o.name)
                if not any(q.name == site for q in self.r.objects):
                    ET.SubElement(e, "site", name=site, **pose)
            elif o.empty["shape"] == "CUBE":
                ET.SubElement(e, "geom", {"class": "robot_col"}, name=o.name, type="box", size=fmt(size), **pose)
            else:
                raise ValueError(f"{o.name}: collider empties must be SPHERE or CUBE, not {o.empty['shape']}")

    def write(self):
        shutil.rmtree(self.out / "meshes", ignore_errors=True)
        files = [(self.out / "tortoise.xml", False)]
        if self.cfg["root_fixed_file"]:
            files.append((self.out / "tortoise_fixed.xml", True))
        n = None
        for path, fixed in [*files, (self.out / "tortoise_walk.xml", False)]:
            path.write_text(self.build(fixed, sliders="walk" in path.name))
            n = n or len(self.warn)
            del self.warn[n:]  # the second build would repeat the same joint warnings
        return [p for p, _ in files]
