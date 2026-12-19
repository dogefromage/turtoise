"""Reach, clearance and load of the leg linkages: python -m pipeline.drivetrain [generated_dir]

Works on the exported MJCF. Linkages are solved exactly (Newton on the rod closures), not simulated,
except for the servo loads, which come from the free-standing simulation.
"""
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial import cKDTree

from .ir import key

ROOT = Path(__file__).resolve().parent.parent
GRID = 2.0  # mm


def winding(p, tri):
    """Generalized winding number of points p in a closed mesh: about 1 inside, 0 outside."""
    a, b, c = (tri[None, :, i] - p[:, None] for i in range(3))
    la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
    num = np.einsum("ijk,ijk->ij", a, np.cross(b, c))
    den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
    return np.abs(np.arctan2(num, den).sum(1) / (2 * np.pi))


class Mesh:
    """Surface samples and triangles of a visual mesh, in its geom frame."""

    def __init__(self, m, g, rng):
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]]
        self.tri = v[m.mesh_face[m.mesh_faceadr[k]:][:m.mesh_facenum[k]]].astype(float)
        self.name, self.geom, self.body = m.geom(g).name, g, int(m.geom_bodyid[g])
        self.open = "shell" in self.name  # open sheet: no inside
        t = self.tri
        area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
        n = int(np.clip(area.sum() * 1e6 * 1.5, 500, 20000))
        i, u = rng.choice(len(t), n, p=area / area.sum()), rng.random((n, 2))
        u[u.sum(1) > 1] = 1 - u[u.sum(1) > 1]
        self.pts = t[i, 0] + u[:, :1] * (t[i, 1] - t[i, 0]) + u[:, 1:] * (t[i, 2] - t[i, 0])
        self.tree = cKDTree(self.pts)

    def signed(self, p):
        """Distance in mm of points (geom frame) to the surface, negative inside."""
        dist = self.tree.query(p)[0]
        if not self.open:
            lo, hi = self.tri.min((0, 1)), self.tri.max((0, 1))
            near = np.flatnonzero(((p > lo) & (p < hi)).all(1))
            for part in np.array_split(near, len(near) // 400 + 1):
                if len(part):
                    dist[part[winding(p[part], self.tri) > 0.5]] *= -1
        return dist * 1e3


class Model:
    def __init__(self, path):
        self.m = mujoco.MjModel.from_xml_path(str(path))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.q0 = self.d.qpos.copy()
        rng = np.random.default_rng(0)
        m = self.m
        self.meshes = [Mesh(m, g, rng) for g in range(m.ngeom)
                       if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom(g).name.startswith("VIS-")
                       and not m.geom(g).name.endswith(".L")]
        feet = [g for g in range(m.ngeom) if m.geom(g).name.startswith("COL-") and m.geom(g).name.endswith(".R")
                and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
        self.legs = [Leg(self, g) for g in feet]

    def world(self, mesh, p):
        return p @ self.d.geom_xmat[mesh.geom].reshape(3, 3).T + self.d.geom_xpos[mesh.geom]

    def local(self, mesh, p):
        return (p - self.d.geom_xpos[mesh.geom]) @ self.d.geom_xmat[mesh.geom].reshape(3, 3)


class Leg:
    def __init__(self, model, foot, tip=None):
        """foot: collider geom where the ground pushes; tip: site to position instead of the foot center."""
        m = self.m = model.m
        self.model, self.d, self.foot, self.tip = model, model.d, foot, tip
        self.name = key(m.geom(foot).name).split("_")[0]  # limb: fore, hind

        def mine(n):
            return n.endswith(".R") and "-" in n and key(n).startswith(self.name + "_")
        self.act = [i for i in range(m.nu) if mine(m.actuator(i).name)]
        self.servos = [m.actuator(i).name[:-2] for i in self.act]
        jnt = [m.actuator_trnid[i, 0] for i in self.act]
        self.av, self.aq = [m.jnt_dofadr[j] for j in jnt], [m.jnt_qposadr[j] for j in jnt]
        self.lim = m.jnt_range[jnt]
        self.pv = [v for v in range(m.nv) if mine(m.body(m.dof_bodyid[v]).name) and v not in self.av]
        self.eq = [i for i in range(m.neq) if mine(m.equality(i).name)]
        self.rods = []  # (name, rod body, horn body or None, tail site, target body)
        for e in self.eq:
            s1, s2 = m.eq_obj1id[e], m.eq_obj2id[e]
            b = m.site_bodyid[s1]
            self.rods.append((m.equality(e).name, b, m.body_parentid[b], s1, m.site_bodyid[s2]))
        self.axes = [0, 1, 2] if len(self.act) >= 3 else [1, 2]  # two servos cannot choose the sideways position
        self.fk(model.q0)
        self.p0 = self.position().copy()

    def fk(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def position(self):
        return self.d.geom_xpos[self.foot] if self.tip is None else self.d.site_xpos[self.tip]

    def position_at(self, q):
        self.fk(q)
        return self.position().copy()

    def jac(self):
        m, d, r, J = self.m, self.d, [], []
        for e in self.eq:
            a, b = m.eq_obj1id[e], m.eq_obj2id[e]
            ja, jb = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, ja, None, a)
            mujoco.mj_jacSite(m, d, jb, None, b)
            r.append(d.site_xpos[a] - d.site_xpos[b])
            J.append(ja - jb)
        jf = np.zeros((3, m.nv))
        mujoco.mj_jacGeom(m, d, jf, None, self.foot)
        return np.concatenate(r), np.vstack(J), jf

    def solve(self, q, target):
        q, dofs = q.copy(), self.av + self.pv
        for _ in range(15):
            self.fk(q)
            r, J, jf = self.jac()
            if self.tip is not None:
                mujoco.mj_jacSite(self.m, self.d, jf, None, self.tip)
            e = np.concatenate([r, (self.position() - target)[self.axes]])
            if np.abs(e).max() < 2e-6:
                a = q[self.aq]
                return q if (a > self.lim[:, 0] - 1e-6).all() and (a < self.lim[:, 1] + 1e-6).all() else None
            dx = np.linalg.lstsq(np.vstack([J, jf[self.axes]])[:, dofs], -e, rcond=1e-7)[0]
            if np.abs(dx).max() > 0.6:
                return None
            v = np.zeros(self.m.nv)
            v[dofs] = dx
            mujoco.mj_integratePos(self.m, q, v, 1)
        return None

    def target(self, fwd, up):
        return self.p0 + np.array([0, -fwd, up]) * 1e-3

    def explore(self):
        """Flood fill of reachable foot positions around rest: {(fwd mm, up mm): qpos}."""
        grid, todo = {(0, 0): self.solve(self.model.q0, self.p0)}, deque([(0, 0)])
        while todo:
            n = todo.popleft()
            for df, du in ((GRID, 0), (-GRID, 0), (0, GRID), (0, -GRID)):
                k = (n[0] + df, n[1] + du)
                if k in grid or abs(k[0]) > 90 or not -30 <= k[1] <= 50:
                    continue
                q = self.solve(grid[n], self.target(*k))
                if q is not None:
                    grid[k] = q
                    todo.append(k)
        return grid

    def statics(self, q, force):
        """Servo torques, rod tensions, and the shoulder's reaction force and twist torque, for a foot force in N."""
        self.fk(q)
        m, d = self.m, self.d
        _, J, jf = self.jac()
        lam = np.linalg.lstsq(J[:, self.pv].T, -jf[:, self.pv].T @ force, rcond=1e-7)[0]
        servo = jf[:, self.av].T @ force + J[:, self.av].T @ lam
        res = {"servo": -servo, "rods": np.linalg.norm(lam.reshape(-1, 3), axis=1)}
        for b in range(m.nbody):
            if m.body(b).name.startswith("JNT-" + self.name) and m.body(b).name.endswith(".R") and m.body_jntnum[b] == 2:
                h = d.xpos[b]
                ax = [d.xaxis[m.body_jntadr[b] + i] for i in range(2)]
                twist = np.cross(*ax)
                twist /= np.linalg.norm(twist)
                F, T = force.copy(), np.cross(d.geom_xpos[self.foot] - h, force)
                col = np.zeros(J.shape[0])  # closure change per rad of twist
                for i, (_, _, horn, s1, tgt) in enumerate(self.rods):
                    if horn > 0 and m.body_parentid[horn] == b:
                        continue  # knee linkage rides on the leg
                    p = d.site_xpos[s1]
                    F -= lam[3 * i:3 * i + 3]
                    T -= np.cross(p - h, lam[3 * i:3 * i + 3])
                    col[3 * i:3 * i + 3] = -np.cross(twist, p - h)
                dq = np.linalg.lstsq(J[:, self.pv], -col, rcond=1e-7)[0]
                slip = np.cross(twist, d.geom_xpos[self.foot] - h) + jf[:, self.pv] @ dq
                res.update(joint=m.body(b).name, reaction=np.linalg.norm(F), twist=abs(T @ twist),
                           residual=max(abs(T @ a) for a in ax),
                           slip=np.linalg.norm(slip) * 1e3 * np.pi / 180)
        return res

    def clearances(self, limit, zone, samples=60):
        """{(part, part): mm} at the current pose, rods as capsules with their exported radius."""
        m, d, out = self.m, self.d, {}
        segs = {}
        for n, b, horn, s1, tgt in self.rods:
            g = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
            r = next((m.geom_size[x, 0] for x in g if m.geom_type[x] == mujoco.mjtGeom.mjGEOM_CAPSULE), None)
            if r is not None:
                segs[n] = (d.xpos[b].copy(), d.site_xpos[s1].copy(), r, (b, horn, tgt))
        t = np.linspace(0, 1, samples)[:, None]
        line = {n: a + t * (b - a) for n, (a, b, _, _) in segs.items()}
        for a, b in combinations(segs, 2):
            dist = np.linalg.norm(line[a][:, None] - line[b][None], axis=-1).min()
            out[(a, b)] = 1e3 * (dist - segs[a][2] - segs[b][2])
        rel = [q for q in self.model.meshes if q.body == 1 or key(q.name).split("_", 1)[-1].startswith(self.name)
               or key(q.name).startswith(self.name)]
        for n, (a, b, r, attached) in segs.items():
            for q in rel:
                p = line[n]
                if q.body in attached:
                    far = (np.linalg.norm(p - a, axis=1) > zone) & (np.linalg.norm(p - b, axis=1) > zone)
                    p = p[far]
                if len(p):
                    out[(n, q.name)] = q.signed(self.model.local(q, p)).min() - 1e3 * r
        for a, b in combinations(rel, 2):
            if a.body == b.body:
                continue
            p = self.model.world(a, a.pts)
            joints = [d.xpos[x] for x, y in ((a.body, b.body), (b.body, a.body)) if m.body_parentid[x] == y]
            joints += [d.site_xpos[s] for _, rb, _, s, tgt in self.rods if {rb, tgt} == {a.body, b.body}]
            for j in joints:
                p = p[np.linalg.norm(p - j, axis=1) > zone]
            # the horn sits on its servo
            if len(p) and key(a.name).split("_", 1)[-1] != key(b.name).split("_", 1)[-1]:
                loc = self.model.local(b, p)
                half = b.pts.max(0), b.pts.min(0)
                loc = loc[((loc < half[0] + limit * 1e-3) & (loc > half[1] - limit * 1e-3)).all(1)]
                if len(loc):
                    out[(a.name, b.name)] = b.signed(loc).min()
        return out

    def rod_tilt(self):
        """Angle in degrees of each rod out of the plane its horn swings in."""
        d, m, out = self.d, self.m, {}
        for n, b, horn, s1, _ in self.rods:
            if m.body(horn).name.startswith("SRV-") and m.body(b).name[4:] == m.body(horn).name[4:]:
                u = d.site_xpos[s1] - d.xpos[b]
                out[n] = np.degrees(np.arcsin(abs(u @ d.xaxis[m.body_jntadr[horn]]) / np.linalg.norm(u)))
        return out


def stand(job):
    """Settle the free robot with the feet at given offsets; returns torque per servo and what touches the floor."""
    folder, extra, pos, offsets, label = job
    spec = mujoco.MjSpec.from_file(str(folder / "tortoise.xml"))
    if extra:
        body = spec.body(spec.worldbody.first_body().name).add_body(name="payload", pos=pos)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.03, .04, .01], mass=extra, contype=0, conaffinity=0)
    m = spec.compile()
    d = mujoco.MjData(m)
    n = int(2.5 / m.opt.timestep)
    peak = np.zeros(m.nu)
    for k in range(n):
        for a, v in offsets.items():
            d.ctrl[m.actuator(a).id] = v * min(1, k / (0.4 * n))
        mujoco.mj_step(m, d)
        if k > 0.8 * n:
            peak = np.maximum(peak, np.abs(d.actuator_force))
    feet = sorted({m.geom(g).name[4:] for c in d.contact for g in (c.geom1, c.geom2) if m.geom(g).name != "floor"})
    return label, float(m.body_subtreemass[1]), {m.actuator(i).name: (peak[i], m.actuator_forcerange[i, 1])
                                                 for i in range(m.nu)}, feet


def stand_jobs(model, folder, cfg):
    by = {leg.name: leg for leg in model.legs}
    fwd, lift = cfg["step"]["fwd"], cfg["step"]["lift"]

    def pose(leg, f, u):
        q, n = model.q0, int(max(abs(f), abs(u), 1))
        for i in range(n):
            q = leg.solve(q, leg.target(f * (i + 1) / n, u * (i + 1) / n))
            if q is None:
                return None
        return q[leg.aq]

    cases = [("all feet down", {}, None), (f"all feet {fwd} mm back", {n: -fwd for n in by}, None),
             (f"all feet {fwd} mm forward", {n: fwd for n in by}, None)]
    cases += [(f"{n} right lifted", {}, n) for n in by]
    cases += [(f"{n} right lifted, others {fwd // 2} mm back", {k: -fwd // 2 for k in by}, n) for n in by]
    jobs, skipped = [], []
    for label, off, up in cases:
        ctrl = {}
        for n, leg in by.items():
            for side in "RL":
                a = pose(leg, off.get(n, 0), lift if (up == n and side == "R") else 0)
                if a is None:
                    ctrl = None
                    break
                ctrl.update({f"{s}.{side}": float(v) for s, v in zip(leg.servos, a)})
            if ctrl is None:
                break
        if ctrl is None:
            skipped.append(label)
            continue
        jobs += [(folder, w, cfg["payload_pos"], ctrl, label) for w in (0, cfg["payload"], cfg["heavy_payload"])]
    return jobs, skipped


def battery_clearance(model, moving_only=False):
    """Smallest distance in mm between the battery block and the meshes at the current pose: (mm, part)."""
    m, d = model.m, model.d
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "battery")
    if b < 0:
        return None
    center, half = d.geom_xpos[b] - d.xpos[1], m.geom_size[b]
    best = (1e9, "")
    for q in model.meshes:
        if moving_only and q.body == 1:
            continue
        p = model.world(q, q.pts) - d.xpos[1]
        for sx in (1, -1):  # the left side is the mirror image
            e = np.abs(p * [sx, 1, 1] - center) - half
            dist = np.linalg.norm(np.maximum(e, 0), axis=1) + np.minimum(e.max(1), 0)
            best = min(best, (float(dist.min()) * 1e3, q.name))
    return best


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows), ""]


def same_body_overlaps(model, limit):
    """Servos against other parts fixed to the same body."""
    out = []
    for a, b in combinations(model.meshes, 2):
        if a.body == b.body and "servo" in a.name and not b.open or a.body == b.body and "servo" in b.name and not a.open:
            v = min(y.signed(model.local(y, model.world(x, x.pts))).min() for x, y in ((a, b), (b, a)))
            if v < limit:
                out.append((v, a.name, b.name))
    return sorted(out)


def analyse(folder, cfg):
    model = Model(folder / "tortoise_fixed.xml")
    L = ["# Drivetrain report", "", "Right-hand legs. Distances in mm, forward is positive. "
         "Rods without a mesh are 3 mm capsules without ball-joint heads, so real clearances are smaller.", ""]
    fwd, lift = cfg["step"]["fwd"], cfg["step"]["lift"]
    jobs, skipped = stand_jobs(model, folder, cfg)
    with ProcessPoolExecutor(max_workers=6) as pool:
        pending = pool.map(stand, jobs)
        for leg in model.legs:
            grid = leg.explore()
            L += [f"## {leg.name} leg", "", "### Reach", ""]
            rows = []
            for u in range(-12, 37, 6):
                f = [k[0] for k in grid if k[1] == u]
                if f:
                    rows.append((f"{u:+d}", f"{min(f):+.0f} .. {max(f):+.0f}"))
            L += table(("Foot height", "Forward reach"), rows)

            box = [k for k in grid if abs(k[0]) <= fwd and 0 <= k[1] <= lift]
            full = (2 * fwd / GRID + 1) * (lift / GRID + 1)
            L += [f"Step box (+-{fwd} mm, lift {lift} mm): {len(box) / full:.0%} reachable", ""]
            worst, rest, tilt, swing = {}, {}, {}, {}
            leg.fk(grid[(0, 0)])
            tilt0 = leg.rod_tilt()
            for k in box:
                if k[0] % 4 or k[1] % 4:
                    continue
                leg.fk(grid[k])
                for pair, v in leg.clearances(6, cfg["joint_zone"] * 1e-3).items():
                    if k == (0, 0):
                        rest[pair] = v
                    if v < worst.get(pair, (1e9,))[0]:
                        worst[pair] = (v, k)
                for n, v in leg.rod_tilt().items():
                    tilt.setdefault(n, []).append(v)
                for j in range(model.m.njnt):
                    n = model.m.joint(j).name
                    if n.startswith("JNT-" + leg.name) and ".R" in n:
                        swing.setdefault(n, []).append(np.degrees(grid[k][model.m.jnt_qposadr[j]]))
            L += ["### Clearance while stepping", "", "Negative means overlap.", ""]
            L += table(("Parts", "At rest", "Worst", "Worst at fwd / lift"),
                       [(f"{a} / {b}", f"{rest[(a, b)]:.1f}" if (a, b) in rest else "> 6", f"{v:.1f}", f"{k[0]:+.0f} / {k[1]:.0f}")
                        for (a, b), (v, k) in sorted(worst.items(), key=lambda x: x[1][0]) if v < cfg["clearance"]])
            L += ["### Joint angles while stepping", ""]
            L += table(("Joint", "Range in deg"), [(f"{n}, tilt out of the horn's swing plane", f"{min(v):.0f} .. {max(v):.0f} (rest {tilt0[n]:.0f})") for n, v in tilt.items()]
                       + [(n, f"{min(v):.0f} .. {max(v):.0f}") for n, v in swing.items()])
            L += ["### Load per newton of foot force, foot on the ground", "",
                  f"Torque in mNm per N: vertical force only (with +-{cfg['push']:g} N fore/aft as well).", ""]
            rows, joint = [], []
            for f in range(-40, 41, 10):
                if (f, 0) not in grid:
                    continue
                s = [leg.statics(grid[(f, 0)], np.array([0, y, 1.0])) for y in (0, cfg["push"], -cfg["push"])]
                tq = np.abs([x["servo"] for x in s]) * 1e3
                rows.append((f"{f:+d}", *(f"{a:.0f} ({b:.0f})" for a, b in zip(tq[0], tq.max(0)))))
                if "joint" in s[0]:
                    joint.append((f"{f:+d}", *(f"{max(x[k] for x in s) * c:.1f}" for k, c in (("reaction", 1), ("twist", 1e3), ("slip", 1)))))
                    if max(x["residual"] for x in s) > 1e-4:
                        raise AssertionError(f"{leg.name}: shoulder torque balance does not close")
            L += table(("Foot fwd", *leg.servos), rows)
            if joint:
                L += [f"### {s[0]['joint']}: what the 2-axis joint must carry, per newton of foot force", ""]
                L += table(("Foot fwd", "Force, N", "Twist torque, mNm", "Foot shift per deg of twist, mm"), joint)
        results = list(pending)
    L += ["## Overlaps between servos and parts on the same body", "",
          *([f"- {v:.1f} mm: {a} / {b}" for v, a, b in same_body_overlaps(model, 0.3)] or ["None"]), ""]
    L += ["## Servo load in the free-standing simulation", "", "Worst of left and right, as a share of stall torque.", ""]
    servos = [s for leg in model.legs for s in leg.servos]
    rows, peak = [], {}
    for label, mass, tq, feet in results:
        r = []
        for s in servos:
            t = max(tq[f"{s}.{x}"][0] for x in "RL")
            lim = tq[s + ".R"][1]
            peak.setdefault((round(mass * 1e3), s), []).append(t)
            r.append(f"{t / lim:.0%}")
        rows.append((label, f"{mass * 1e3:.0f} g", *r, ", ".join(feet)))
    L += table(("Pose", "Mass", *(s[4:] for s in servos), "On the floor"), rows)
    if skipped:
        L += ["Not reachable: " + "; ".join(skipped), ""]
    L += ["Peak torque needed, mNm:", ""]
    masses = sorted({k[0] for k in peak})
    L += table(("Servo", *(f"{g} g" for g in masses)), [(s, *(f"{1e3 * max(peak[(g, s)]):.0f}" for g in masses)) for s in servos])
    return "\n".join(L)


def main():
    folder = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "generated"
    cfg = yaml.safe_load((ROOT / "config/export.yaml").read_text())["check"]
    out = folder / "drivetrain_report.md"
    out.write_text(analyse(folder, cfg))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
