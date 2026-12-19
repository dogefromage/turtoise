"""Simulate the exported models and write validation_report.md."""
import mujoco
import numpy as np


def closure_gaps(m, d):
    """Distance in mm between the two ends of each connect."""
    return {m.equality(i).name: 1e3 * np.linalg.norm(d.site_xpos[m.eq_obj1id[i]] - d.site_xpos[m.eq_obj2id[i]])
            for i in range(m.neq)}


def sweep(path, warn):
    """Drive one servo at a time over its limits, body fixed, no gravity. Both sides move together."""
    m = mujoco.MjModel.from_xml_path(str(path))
    m.opt.gravity[:] = 0
    names = [m.actuator(i).name for i in range(m.nu)]
    rows = []
    for base in sorted({n.rsplit(".", 1)[0] for n in names}):
        ids = [i for i, n in enumerate(names) if n.rsplit(".", 1)[0] == base]
        lo, hi = m.actuator_ctrlrange[ids[0]]
        adr = [m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in ids]
        reach, gap, asym, unstable = {}, 0.0, 0.0, False
        for end in (lo, hi):
            d = mujoco.MjData(m)
            n = int(abs(end) / 1.0 / m.opt.timestep)  # 1 rad/s
            reach[end] = 0.0
            for k in range(n):
                tgt = end * (k + 1) / n
                d.ctrl[ids] = tgt
                mujoco.mj_step(m, d)
                q = d.qpos[adr]
                gap = max(gap, max(closure_gaps(m, d).values())) if k % 20 == 0 else gap
                asym = max(asym, float(np.ptp(q)))
                if np.abs(q - tgt).max() < np.radians(3):
                    reach[end] = tgt
            unstable |= bool(d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number) or not np.isfinite(d.qpos).all()
        ok = not unstable and all(abs(reach[e] - e) < np.radians(1) for e in (lo, hi))
        rows.append((base, *np.degrees([lo, hi, reach[lo], reach[hi]]), gap, np.degrees(asym), ok))
        if unstable:
            warn.append(f"`{base}`: simulation became unstable during the sweep")
        elif not ok:
            warn.append(f"`{base}`: linkage blocks before the servo limits are reached "
                        f"({np.degrees(reach[lo]):.0f}..{np.degrees(reach[hi]):.0f} of {np.degrees(lo):.0f}..{np.degrees(hi):.0f} deg)")
    return rows


def margin(points, p):
    """Signed distance of p to the convex hull of 2D points, positive inside."""
    pts = sorted(map(tuple, points))
    if len(pts) < 3:
        return -np.inf

    def half(seq):
        h = []
        for q in seq:
            while len(h) > 1 and np.cross(np.subtract(h[-1], h[-2]).tolist() + [0], np.subtract(q, h[-2]).tolist() + [0])[2] <= 0:
                h.pop()
            h.append(q)
        return h[:-1]
    hull = np.array(half(pts) + half(pts[::-1]))
    e = np.roll(hull, -1, 0) - hull
    r = np.asarray(p) - hull
    return float(((e[:, 0] * r[:, 1] - e[:, 1] * r[:, 0]) / np.linalg.norm(e, axis=1)).min())


def stand(path, seconds=3.0):
    """Drop the free robot with all servos at 0 and let it settle."""
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    res = {"mass": float(m.body_subtreemass[1]), "rest_gaps": closure_gaps(m, d), "z0": float(d.qpos[2])}
    gap = 0.0
    for k in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
        if k % 20 == 0:
            gap = max(gap, max(closure_gaps(m, d).values()))
    res["bad"] = bool(sum(w.number for w in d.warning)) or not np.isfinite(d.qpos).all()
    res["gap"], res["z"] = gap, float(d.qpos[2])
    res["tilt"] = float(np.degrees(np.arccos(np.clip(d.xmat[1].reshape(3, 3)[2, 2], -1, 1))))
    res["speed"] = float(np.abs(d.qvel[:3]).max())
    res["touching"] = sorted({m.geom(g).name for c in d.contact for g in (c.geom1, c.geom2) if m.geom(g).name != "floor"})
    res["com"] = d.subtree_com[1].copy()
    res["margin"] = margin([c.pos[:2] for c in d.contact], d.subtree_com[1][:2])
    res["servos"] = [(m.actuator(i).name, float(d.actuator_force[i]), float(m.actuator_forcerange[i, 1]),
                      float(np.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]] - d.ctrl[i]))) for i in range(m.nu)]
    res["dof"] = (m.nbody - 1, m.nv, m.nu, m.neq)
    return res


def report(builder, free, fixed, path):
    warn = builder.warn
    st = stand(free)
    rows = sweep(fixed, warn) if fixed else []
    if fixed:
        from .drivetrain import Model, battery_clearance
        gap = battery_clearance(Model(fixed))
        if gap and gap[0] < 0.5:
            warn.append(f"battery: {'overlaps' if gap[0] < 0 else 'touches'} `{gap[1]}` ({gap[0]:.1f} mm), move it in export.yaml")
    if st["bad"]:
        warn.append("the standing simulation became unstable")
    for n, g in st["rest_gaps"].items():
        if g > 0.1:
            warn.append(f"`{n}`: rod end is {g:.2f} mm away from its target in rest pose")
    for n, f, lim, _ in st["servos"]:
        if abs(f) > 0.5 * lim:
            warn.append(f"`{n}`: needs {abs(f) / lim:.0%} of stall torque just to stand")
    meta = builder.r.meta
    L = ["# Validation report", "", f"Source: `{meta['source']}` (sha256 `{meta['sha256'][:12]}`), Blender {meta['blender']}", "",
         "## Warnings", "", *([f"- {w}" for w in warn] or ["None"]), "",
         "## Model", "", "| | |", "|---|---|",
         "| Bodies / DoF / servos / rod closures | %d / %d / %d / %d |" % st["dof"],
         f"| Total mass | {1e3 * st['mass']:.1f} g |",
         f"| Largest rod gap in rest pose | {max(st['rest_gaps'].values()):.3f} mm |", "",
         "## Standing, servos at 0, after 3 s", "", "| | |", "|---|---|",
         f"| Body height change | {1e3 * (st['z'] - st['z0']):+.1f} mm |", f"| Tilt | {st['tilt']:.1f} deg |",
         f"| Remaining speed | {1e3 * st['speed']:.2f} mm/s |", f"| Touching the floor | {', '.join(st['touching'])} |",
         f"| CoM (x, y, z) | {', '.join(f'{1e3 * v:.1f}' for v in st['com'])} mm |",
         f"| CoM inside support polygon by | {1e3 * st['margin']:.1f} mm |", f"| Largest rod gap | {st['gap']:.3f} mm |", "",
         "| Servo | Torque | of stall | Droop |", "|---|---|---|---|",
         *(f"| {n} | {1e3 * f:+.1f} mNm | {abs(f) / lim:.0%} | {e:+.2f} deg |" for n, f, lim, e in st["servos"]), "",
         "## Servo sweeps, body fixed, no gravity, other servos at 0", "",
         "| Servo | Limits | Reached | Largest rod gap | L/R difference | |", "|---|---|---|---|---|---|",
         *(f"| {b} | {lo:.0f}..{hi:.0f} | {rl:.0f}..{rh:.0f} | {g:.3f} mm | {a:.3f} deg | {'ok' if ok else 'BLOCKED'} |"
           for b, lo, hi, rl, rh, g, a, ok in rows), "",
         "## Masses", "", "| Body | Part | g |", "|---|---|---|",
         *(f"| {b} | {p[0]} | {1e3 * p[1]:.2f} |" for b, ps in builder.parts.items() for p in ps), ""]
    path.write_text("\n".join(L))
    return st, rows
