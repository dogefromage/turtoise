"""Load the raw IR, apply the naming rules and the mirroring. Everything stays in world rest coordinates."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

S = np.diag([-1.0, 1.0, 1.0])  # reflection across the YZ plane
BODY = ("JNT", "LNK", "SRV", "ROD")
BONE_PREFIXES = BODY + ("EFF", "MCH", "IK", "CTRL")
OBJECT_PREFIXES = ("VIS", "COL", "SITE", "MASS")


def prefix(name):
    return name.split("-", 1)[0] if "-" in name else ""


def key(name):
    """SRV-fore_leg_fwd.R -> fore_leg_fwd.R"""
    return name.split("-", 1)[1]


@dataclass
class Bone:
    name: str
    parent: str | None
    head: np.ndarray
    tail: np.ndarray
    rot: np.ndarray
    free: list
    limits: dict
    rotation_mode: str
    ik_target: str | None
    props: dict

    @property
    def kind(self):
        return "ROOT" if self.parent is None else prefix(self.name)


@dataclass
class Obj:
    name: str
    kind: str
    bone: str
    pos: np.ndarray
    rot: np.ndarray
    scale: np.ndarray
    hidden: bool
    props: dict
    empty: dict | None = None
    verts: np.ndarray | None = None
    faces: np.ndarray | None = None


@dataclass
class Robot:
    meta: dict
    bones: dict
    objects: list
    warnings: list = field(default_factory=list)

    @property
    def root(self):
        return next(b for b in self.bones.values() if b.parent is None)

    def body_of(self, bone):
        """Nearest bone, going up, that is a body of its own (EFF/MCH merge into their parent)."""
        b = self.bones[bone]
        while b.kind != "ROOT" and b.kind not in BODY:
            b = self.bones[b.parent]
        return b.name


def read_obj(path):
    v, f = [], []
    for line in open(path):
        p = line.split()
        (v if p[0] == "v" else f).append(p[1:])
    return np.array(v, float).reshape(-1, 3), np.array(f, int).reshape(-1, 3) - 1


def left(name):
    return name[:-2] + ".L" if name and name.endswith(".R") else name


def mirror_bone(b):
    # Local X is negated (as in Blender's Symmetrize): X angles keep their sign, Y and Z angles flip.
    lim = {a: (list(l) if a == "x" else [-l[1], -l[0]]) for a, l in b.limits.items()}
    return Bone(left(b.name), left(b.parent), S @ b.head, S @ b.tail, S @ b.rot @ S, list(b.free), lim,
                b.rotation_mode, left(b.ik_target), dict(b.props))


def mirror_obj(o, name):
    return Obj(name, o.kind, left(o.bone), S @ o.pos, S @ o.rot @ S, o.scale, o.hidden, dict(o.props), o.empty,
               None if o.verts is None else o.verts @ S,
               None if o.faces is None else o.faces[:, [0, 2, 1]])


def load(ir_dir, mirror):
    ir_dir = Path(ir_dir)
    raw = json.loads((ir_dir / "robot.json").read_text())
    warn = []
    if abs(raw["meta"]["unit_scale"] - 1) > 1e-9:
        raise ValueError("scene unit scale must be 1.0 (meters)")

    bones = {}
    for b in raw["bones"]:
        b = Bone(**{**b, "head": np.array(b["head"]), "tail": np.array(b["tail"]), "rot": np.array(b["rot"])})
        if b.parent is not None and b.kind not in BONE_PREFIXES:
            warn.append(f"bone `{b.name}`: unknown prefix, ignored (its children attach to its parent)")
        bones[b.name] = b
    roots = [b.name for b in bones.values() if b.parent is None and prefix(b.name) not in ("CTRL", "IK")]
    for n in [n for n, b in bones.items() if b.parent is None and n not in roots]:
        if any(b.parent == n for b in bones.values()):
            raise ValueError(f"control bone {n} is the parent of other bones; the robot body must be the root")
        del bones[n]
    if len(roots) != 1:
        raise ValueError(f"expected one parentless body bone, found {roots}")

    by_name = {o["name"]: o for o in raw["objects"]}

    def purpose(o):
        for n in [o["name"], *o["parents"]]:
            if prefix(n) in OBJECT_PREFIXES:
                return prefix(n)
        return "VIS" if o["type"] == "MESH" else None

    objects = []
    for o in raw["objects"]:
        n, kind = o["name"], purpose(o)
        if kind is None:
            warn.append(f"object `{n}` ({o['type']}): no purpose prefix and not a mesh, skipped")
            continue
        if prefix(n) not in OBJECT_PREFIXES:
            warn.append(f"mesh `{n}`: no purpose prefix, exported as {kind}")
        if o["bone"] not in bones:
            warn.append(f"object `{n}`: not attached to a bone, skipped")
            continue
        if o["hidden"]:
            warn.append(f"`{n}` is hidden in Blender: " + (
                "exported transparent, its mass still counts" if kind == "VIS" else "still exported, as it is functional"))
        v = f = None
        if o["type"] == "MESH":
            v, f = read_obj(ir_dir / o["mesh"])
            if not len(f):
                warn.append(f"mesh `{n}`: has no faces, skipped")
                continue
        if kind == "VIS" and v is None:
            warn.append(f"`{n}`: VIS- object is not a mesh, skipped")
            continue
        objects.append(Obj(n, kind, o["bone"], np.array(o["pos"]), np.array(o["rot"]), np.array(o["scale"]),
                           o["hidden"], o["props"], o.get("empty"), v, f))

    if mirror and any(b.name.endswith(".L") for b in bones.values()):
        print("the .blend already holds a left side, nothing mirrored by the exporter")
    elif mirror:
        for b in [b for b in bones.values() if b.name.endswith(".R")]:
            if left(b.name) in bones:
                warn.append(f"bone `{left(b.name)}` already exists, not mirrored (set mirror: false?)")
            else:
                bones[left(b.name)] = mirror_bone(b)
        for o in list(objects):
            if o.name.endswith(".R"):
                new = left(o.name)
            elif o.bone.endswith(".R"):
                new = o.name + ".L"
                warn.append(f"`{o.name}`: no .R suffix but attached to `{o.bone}`, mirrored as `{new}`")
            else:
                if o.verts is not None and (o.verts[:, 0].max() < 1e-4 or o.verts[:, 0].min() > -1e-4):
                    warn.append(f"`{o.name}`: lies on one side only but has no .R suffix, NOT mirrored")
                continue
            if new in by_name:
                warn.append(f"`{new}` already exists, not mirrored (set mirror: false?)")
                continue
            objects.append(mirror_obj(o, new))

    return Robot(raw["meta"], bones, objects, warn)
