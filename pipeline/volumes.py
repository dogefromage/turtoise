"""Volumes in which each foot's IK target can move: generated/volumes.json, read by blender/mirror.py.

Three nested layers per foot, relative to the body:
  reach   the linkage gets there within the servo limits
  clear   and no parts of that leg come closer than volumes.clearance
  strong  and the servos can carry the robot there (matters while the foot is on the ground)
A leg with three servos gets a solid. A leg with two servos can only follow a surface, so it gets that.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy import ndimage
from skimage.measure import marching_cubes

from .drivetrain import ROOT, Leg, Model

STEPS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
_model = None


def load(folder):
    global _model
    _model = Model(folder / "tortoise_fixed.xml")
    m = _model.m
    _model.legs = []
    for s in range(m.nsite):
        n = m.site(s).name
        if n.startswith("EFF-") and n.endswith(".R"):
            limb = n[4:].split("_")[0]
            foot = next(g for g in range(m.ngeom) if m.geom(g).name.startswith(f"COL-{limb}_")
                        and m.geom(g).name.endswith(".R") and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE)
            leg = Leg(_model, foot, s)
            leg.label = n[4:-2]
            _model.legs.append(leg)
    return _model


def tilt(leg):
    """Bend of the 2-axis joint away from rest, in degrees."""
    m, d, worst = leg.m, leg.d, 0.0
    for b in range(m.nbody):
        n = m.body(b).name
        if n.startswith("JNT-" + leg.name) and n.endswith(".R") and m.body_jntnum[b] == 2:
            rel = d.xmat[m.body_parentid[b]].reshape(3, 3).T @ d.xmat[b].reshape(3, 3)
            rest = np.zeros(9)
            mujoco.mju_quat2Mat(rest, m.body_quat[b])
            worst = np.degrees(np.arccos(np.clip(rel[:, 1] @ rest.reshape(3, 3)[:, 1], -1, 1)))
    return worst


def explore(leg, grid, max_tilt):
    """Reachable nodes {(i, j, k): qpos}, stepping outwards from rest."""
    steps = [s for s in STEPS if any(s[a] for a in leg.axes)]
    start = leg.solve(leg.model.q0, leg.p0)
    if start is None:
        raise RuntimeError(f"{leg.name}: the rest pose itself cannot be solved")
    found, layer = {(0, 0, 0): start}, [(0, 0, 0)]
    while layer:
        new = []
        for n in layer:
            for s in steps:
                k = tuple(np.add(n, s).tolist())
                if k in found or max(map(abs, k)) * grid > 120:
                    continue
                q = leg.solve(found[n], leg.p0 + np.array(k) * grid * 1e-3)
                if q is not None and tilt(leg) <= max_tilt:
                    found[k] = q
                    new.append(k)
        layer = new
    return found


def evaluate(job):
    """(tip position, smallest clearance and its parts, highest servo load) for a batch of poses."""
    i, qs, zone, force, push = job
    leg, out = _model.legs[i], []
    stall = leg.m.actuator_forcerange[leg.act, 1]
    for q in qs:
        load_ = max((np.abs(leg.statics(q, force * np.array([0, f, 1.0]))["servo"]) / stall).max()
                    for f in (0, push, -push))
        leg.fk(q)
        c = leg.clearances(6, zone)
        pair = min(c, key=c.get)
        out.append((leg.position().copy(), c[pair], pair, load_))
    return out


def connected(keys):
    """Only the part that contains the rest pose."""
    if (0, 0, 0) not in keys:
        return set()
    a = np.array(sorted(keys))
    lo = a.min(0)
    g = np.zeros(a.max(0) - lo + 1, bool)
    g[tuple((a - lo).T)] = True
    lab = ndimage.label(g)[0]
    return {tuple(k) for k in a.tolist() if lab[tuple(np.array(k) - lo)] == lab[tuple(-lo)]}


def solid(keys, leg, grid):
    a = np.array(sorted(keys))
    lo = a.min(0) - 3
    g = np.zeros(a.max(0) - lo + 4)
    g[tuple((a - lo).T)] = 1
    v, f, _, _ = marching_cubes(ndimage.gaussian_filter(g, 0.6), 0.5)
    v = leg.p0 + (v + lo) * grid * 1e-3
    t = v[f]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        f = f[:, ::-1]
    return v, f


def surface(keys, tips):
    idx, verts, faces = {}, [], []
    for (x, j, k) in sorted(keys):
        q = [(x, j, k), (x, j + 1, k), (x, j + 1, k + 1), (x, j, k + 1)]
        if all(c in keys for c in q):
            for c in q:
                if c not in idx:
                    idx[c] = len(verts)
                    verts.append(tips[c])
            faces.append([idx[c] for c in q])
    return np.array(verts), np.array(faces)


def build(folder, cfg):
    v, check = cfg["volumes"], cfg["check"]
    model = load(folder)
    ir = json.loads((folder / "ir/robot.json").read_text())
    root = next(b for b in ir["bones"] if b["parent"] is None)
    offset = model.d.xpos[1] - np.array(root["head"])
    mass = model.m.body_subtreemass[1] + check["payload"]
    force = v["foot_share"] * mass * 9.81
    out = []
    with ProcessPoolExecutor(max_workers=12, initializer=load, initargs=(folder,)) as pool:
        for i, leg in enumerate(model.legs):
            nodes = explore(leg, v["grid"], v["shoulder_tilt"])
            keys = sorted(nodes)
            batches = [keys[n:n + 25] for n in range(0, len(keys), 25)]
            jobs = [(i, [nodes[k] for k in b], check["joint_zone"] * 1e-3, force, check["push"]) for b in batches]
            info = dict(zip(keys, (r for res in pool.map(evaluate, jobs) for r in res)))
            tips = {k: r[0] for k, r in info.items()}
            clear = connected({k for k, r in info.items() if r[1] >= v["clearance"]})
            strong = connected({k for k in clear if info[k][3] <= v["max_load"]})
            blockers = {}
            for k in set(keys) - clear:
                blockers[info[k][2]] = blockers.get(info[k][2], 0) + 1
            print(f"{leg.label}: {len(keys)} reachable points, {len(clear) / len(keys):.0%} clear, "
                  f"{len(strong) / len(keys):.0%} strong")
            for p, n in sorted(blockers.items(), key=lambda x: -x[1])[:4]:
                print(f"   lost to {' / '.join(p)}: {n / len(keys):.0%}")
            for layer, ks in (("reach", set(keys)), ("clear", clear), ("strong", strong)):
                is_solid = len(leg.axes) == 3
                verts, faces = (solid(ks, leg, v["grid"]) if is_solid else surface(ks, tips)) if ks else ([], [])
                if not len(faces):
                    print(f"WARNING: {leg.label}: the {layer} volume is empty, its rest pose does not qualify "
                          f"(clearance {info[(0, 0, 0)][1]:.1f} mm, load {info[(0, 0, 0)][3]:.0%})")
                    continue
                span = (verts.max(0) - verts.min(0)) * 1e3
                print(f"   {layer}: {span[0]:.0f} x {span[1]:.0f} x {span[2]:.0f} mm (side, fwd, up)")
                out.append({"name": f"VOL-{leg.label}_{layer}.R", "layer": layer, "solid": is_solid,
                            "verts": np.round(verts - offset, 6).tolist(), "faces": faces.tolist()})
    (folder / "volumes.json").write_text(json.dumps({"sha256": ir["meta"]["sha256"], "volumes": out}))


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "generated",
          yaml.safe_load((ROOT / "config/export.yaml").read_text()))
