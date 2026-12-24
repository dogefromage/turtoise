"""Animation -> servo targets: python -m pipeline.motion [--full]

Writes generated/motions/<clip>.npz and generated/motion_report.md. --full adds the slow parts:
clearances between parts on every frame and a simulated walk.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np
import yaml

from sim import play

from .drivetrain import ROOT, battery_clearance, table
from .validate import margin
from .volumes import load

M = np.array([-1.0, 1.0, 1.0])
STRAIGHT = np.radians(0.1)  # rad/s, turning slower than this counts as walking straight


def check_rig(ir, raw):
    """The animation file must hold the same legs as the exported model."""
    bones = {b["name"]: b for b in ir["bones"]}
    ob, oa = np.array(bones[raw["body"]]["head"]), np.array(raw["rest"][raw["body"]][0])
    worst = (0.0, "")
    for n, (h, t) in raw["rest"].items():
        if n in bones and n.split("-")[0] in ("JNT", "LNK", "SRV", "ROD", "MCH", "EFF") and n != bones[raw["body"]]["parent"]:
            e = max(np.abs(np.array(h) - oa - np.array(bones[n]["head"]) + ob).max(),
                    np.abs(np.array(t) - oa - np.array(bones[n]["tail"]) + ob).max())
            worst = max(worst, (e * 1e3, n))
    if worst[0] > 0.1:
        raise SystemExit(f"{raw['source']} and {ir['meta']['source']} have different rigs ({worst[1]} differs by "
                         f"{worst[0]:.1f} mm). Run make mirror to update the animation file.")
    return ob - oa


def apply(T, p):
    T = np.array(T)
    return T[:3, :3] @ p + T[:3, 3]


def support(points, p):
    """Distance of p inside the support polygon in mm, negative outside. Two feet only give a line."""
    if len(points) >= 3:
        return margin(points, p) * 1e3
    if not len(points):
        return -np.inf
    a, b = np.array(points[0]), np.array(points[-1])
    u = b - a
    t = np.clip((p - a) @ u / max(u @ u, 1e-12), 0, 1)
    return -np.linalg.norm(p - a - t * u) * 1e3


def travel(pos, vel):
    """Steady motion of the robot over the ground that best explains the planted feet: forward and left speed in m/s
    at the root bone, turning in rad/s (+ = left), and the typical mismatch of a foot in m/s. pos, vel: (n, 2) samples
    in the root frame. Minimizes the sum of distances, so the few frames around lift-off and touch-down hardly count."""
    if len(pos) < 2:
        return 0.0, 0.0, 0.0, 0.0
    # a planted foot moves at -(v + turn x pos)
    A = np.zeros((len(pos), 2, 3))
    A[:, 0, 0] = A[:, 1, 1] = 1
    A[:, 0, 2], A[:, 1, 2] = -pos[:, 1], pos[:, 0]
    w = np.ones(len(pos))
    for _ in range(100):
        s = np.sqrt(w)[:, None]
        t = np.linalg.lstsq((A * s[..., None]).reshape(-1, 3), (-vel * s).ravel(), rcond=None)[0]
        miss = np.linalg.norm(A @ t + vel, axis=1)
        w = 1 / np.maximum(miss, 1e-4)
    return float(-t[1]), float(t[0]), float(t[2]), float(np.median(miss))  # forward is -Y, left is +X


def curve(fwd, left, turn):
    """Radius in m of the circle the root bone walks, + = left, inf = straight. 0 = turning on the spot."""
    return float(np.copysign(np.hypot(fwd, left) / abs(turn), turn)) if abs(turn) > STRAIGHT else np.inf


def ranges(frames):
    """[1,2,3,7] -> '1-3, 7'"""
    out = []
    for f in sorted(set(frames)):
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return ", ".join(f"{a}-{b}" if b > a else f"{a}" for a, b in out)


def convert(clip, raw, shift, model, cfg, full=True):
    """Solve every frame exactly. Left feet are solved as mirrored right feet. full: also check clearances."""
    m, d, mc = model.m, model.d, cfg["motion"]
    fr = clip["frames"]
    dt = 1 / raw["fps"]
    close = max(np.abs(np.subtract(fr[0]["feet"][e], fr[-1]["feet"][e])).max() for e in fr[0]["feet"]) * 1e3
    loop = len(fr) > 2 and close < 1.0
    if loop:
        fr = fr[:-1]  # the last key repeats the first
    frames = [f["frame"] for f in fr]
    issues, servos, ctrl, blender, feet, tips = [], [], [], [], {}, {}
    offset = d.xpos[1].copy()  # model root in the fixed model
    battery = (1e9, "", 0)
    for leg in model.legs:
        g = leg.foot
        for side in "RL":
            mir = M if side == "L" else 1.0
            name = f"{leg.name}.{side}"
            q, traj, ground, near = model.q0, [], [], {}
            for f in fr:
                p = np.array(f["feet"][f"EFF-{leg.label}.{side}"])
                inv = np.linalg.inv(np.array(f["body"]))
                tgt = (apply(inv, p) + shift) * mir + offset
                n = max(1, int(np.abs(tgt - leg.position_at(q)).max() / 2e-3))
                here, start = q, leg.position_at(q)
                for i in range(n):
                    here = leg.solve(here, start + (tgt - start) * (i + 1) / n)
                    if here is None:
                        break
                if here is None:
                    issues.append((name, "foot target cannot be reached", f["frame"]))
                    leg.fk(q)
                else:
                    q = here
                    leg.fk(q)
                traj.append(q[leg.aq].copy())
                if full:
                    c = leg.clearances(6, cfg["check"]["joint_zone"] * 1e-3)
                    for pair, v in c.items():
                        if v < mc["clearance"]:
                            near.setdefault(pair, []).append((v, f["frame"]))
                    b = battery_clearance(model, moving_only=True)
                    if b:
                        battery = min(battery, (*b, f["frame"]))
                # center of the foot sphere, in the frame of the root bone
                s = (d.geom_xpos[g] - offset) * mir - shift
                ground.append(apply(np.linalg.inv(np.array(f["root"])) @ np.array(f["body"]), s))
            for pair, v in near.items():
                lo = min(v)
                verb = "overlap by" if lo[0] < 0 else "come as close as"
                issues.append((name, f"{pair[0]} / {pair[1]} {verb} {abs(lo[0]):.1f} mm", [x[1] for x in v]))
            for i, s in enumerate(leg.servos):
                servos.append(f"{s}.{side}")
                ctrl.append([t[i] for t in traj])
                blender.append([f["servos"][f"{s}.{side}"] for f in fr])
            feet[name] = np.array(ground)
            tips[name] = np.array([apply(np.linalg.inv(np.array(f["root"])), np.array(f["feet"][f"EFF-{leg.label}.{side}"])) for f in fr])
    ctrl = np.array(ctrl).T
    diff = np.degrees(np.abs(ctrl - np.array(blender).T).max())
    # the animated foot tip decides what is meant to be on the ground, the collider is where the weight rests
    contact = {n: v[:, 2] - v[:, 2].min() < mc["contact_height"] * 1e-3 for n, v in tips.items()}

    def rate(x):  # per second, central difference
        if loop:
            return (np.roll(x, -1, 0) - np.roll(x, 1, 0)) / (2 * dt)
        return np.gradient(x, dt, axis=0)
    vel = {n: rate(v[:, 1]) for n, v in tips.items()}  # + = backwards = the way a planted foot should go
    on = {n: contact[n] & (np.roll(contact[n], 1) & np.roll(contact[n], -1) if loop else True) for n in feet}
    fwd, left, turn, scuff = travel(np.concatenate([tips[n][on[n], :2] for n in feet]),
                                    np.concatenate([rate(tips[n][:, :2])[on[n]] for n in feet]))

    # balance: center of mass of the rest pose, carried along by the body
    d.qpos[:] = model.q0
    mujoco.mj_forward(m, d)
    com0 = d.subtree_com[1] - offset - shift
    bal = []
    for i, f in enumerate(fr):
        com = apply(np.linalg.inv(np.array(f["root"])) @ np.array(f["body"]), com0)
        bal.append(support([feet[n][i, :2] for n in feet if contact[n][i]], com[:2]))
    nl = np.array([m.actuator_forcerange[m.actuator(s).id, 1] / m.dof_damping[m.jnt_dofadr[m.actuator_trnid[m.actuator(s).id, 0]]]
                   for s in servos])
    share = np.abs(rate(ctrl)).max(0) / nl
    for s, v in zip(servos, share):
        if v > mc["servo_speed"]:
            issues.append((s, f"needs {v:.0%} of its no-load speed", []))
    if battery[0] < mc["clearance"]:
        issues.append(("battery", f"comes within {battery[0]:.1f} mm of {battery[1]}", [battery[2]]))
    return dict(name=clip["name"], servos=servos, ctrl=ctrl, dt=dt, loop=loop, close=close, frames=frames, issues=issues,
                feet=feet, tips=tips, contact=contact, vel=vel, on=on, speed=fwd, left=left, turn=turn,
                radius=curve(fwd, left, turn), scuff=scuff, balance=np.array(bal), share=share, diff=diff,
                body=np.array([np.linalg.inv(np.array(f["root"])) @ np.array(f["body"]) for f in fr]))


def side(v, unit, digits=1):
    return f"{abs(v):.{digits}f} {unit} {'left' if v >= 0 else 'right'}"


def describe(c, results, cfg):
    f = c["frames"]
    n = len(f)
    L = [f"## {c['name']}", "", *table(("", ""), [
        ("Length", f"{n} frames, {n * c['dt']:.2f} s" + ("" if c["loop"] else f", NOT a loop (ends {c['close']:.1f} mm from its start)")),
        ("Walking speed intended by the feet", f"{c['speed'] * 1e3:.1f} mm/s forward, {side(c['left'] * 1e3, 'mm/s')}"),
        ("Turning intended by the feet", f"{side(np.degrees(c['turn']), 'deg/s')}, {np.degrees(c['turn']) * n * c['dt']:+.1f} deg per clip"
         if np.isfinite(c["radius"]) else "straight"),
        ("Curve radius at the root bone", f"{side(c['radius'] * 1e3, 'mm', 0)}" if np.isfinite(c["radius"]) else "straight"),
        ("Planted feet slide against that motion by typically", f"{c['scuff'] * 1e3:.1f} mm/s"),
        ("Servo angles differ from Blender by at most", f"{c['diff']:.1f} deg")])]
    L += ["### Problems", "", *([f"- {who}: {what}" + (f", frames {ranges(fs if isinstance(fs, list) else [fs])}" if fs or fs == 0 else "")
                                 for who, what, fs in merge(c["issues"])] or ["None"]), ""]
    L += ["### Feet", ""]
    rows = []
    for k in c["feet"]:
        air = [f[i] for i in range(n) if not c["contact"][k][i]]
        v = c["vel"][k][c["on"][k]] * 1e3
        sim = [ranges([f[i] for i in range(n) if results[0][1]["contact"][k][i] < 0.5])] if results else []
        rows.append((k, ranges(air), *sim, f"{v.mean():.0f} ({v.min():.0f} .. {v.max():.0f})" if len(v) else "-",
                     f"{np.ptp(c['tips'][k][:, 1]) * 1e3:.0f}", f"{np.ptp(c['tips'][k][:, 2]) * 1e3:.1f}"))
    L += table(("Foot", "In the air, frames", *(["In the air in the sim"] if results else []), "Backward speed on the ground, mm/s",
                "Stride, mm", "Lift, mm"), rows)
    down = sum(v.astype(int) for v in c["contact"].values())
    b = c["balance"]
    L += ["### Balance if it moved very slowly", "",
          f"- Feet on the ground: " + ", ".join(f"{k} feet {np.mean(down == k):.0%}" for k in sorted(set(down.tolist()), reverse=True)),
          f"- Weight inside the supporting feet: {np.mean(b > 0):.0%} of the cycle",
          (f"- Worst: {-b.min():.1f} mm outside" if b.min() < 0 else f"- Closest: {b.min():.1f} mm inside the edge")
          + f", at frame {f[int(b.argmin())]}", ""]
    if results:
        L += sim_table(c, results)
    L += ["### Servos", ""]
    L += table(("Servo", "Range, deg", "Peak speed, share of no-load"),
               [(s[4:], f"{np.degrees(c['ctrl'][:, i].min()):.0f} .. {np.degrees(c['ctrl'][:, i].max()):.0f}", f"{c['share'][i]:.0%}")
                for i, s in enumerate(c["servos"])])
    return L


def sim_table(c, results):
    L = ["### Simulated walk, servos only, no balance control", ""]
    L += table(("Case", "Mass", "Speed, mm/s", "Sideways, mm/s", "Turning, deg/s", "Largest tilt, deg", "Shell on floor", "Highest servo effort"),
               [(lab, f"{r['mass'] * 1e3:.0f} g", f"{r['speed'] * 1e3:.0f}", f"{r['side'] * 1e3:+.0f}", f"{r['yaw']:+.1f}", f"{r['tilt']:.1f}",
                 f"{r['belly']:.0%}", f"{r['torque'].max():.0%} {c['servos'][int(r['torque'].argmax())][4:]}" + (" UNSTABLE" if r["bad"] else ""))
                for lab, r in results])
    return L + ["Effort is the share of what the servo can give, including what it needs just to move fast.", ""]


def merge(issues):
    out = {}
    for who, what, fs in issues:
        out.setdefault((who, what), []).extend(fs if isinstance(fs, list) else [fs])
    return [(a, b, v) for (a, b), v in out.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also check clearances on every frame and simulate the walk")
    full = ap.parse_args().full
    gen = ROOT / "generated"
    cfg = yaml.safe_load((ROOT / "config/export.yaml").read_text())
    raw = json.loads((gen / "ir/motions.json").read_text())
    ir = json.loads((gen / "ir/robot.json").read_text())
    shift = check_rig(ir, raw)
    model = load(gen)
    out = gen / "motions"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.npz"):
        old.unlink()
    L = ["# Motion report", "", f"Source: `{raw['source']}`", ""]
    if not raw["clips"]:
        raise SystemExit(f"{raw['source']} has no actions on the armature")
    ck, slide = cfg["check"], cfg.get("battery", {}).get("slider_range", 0) / 2e3
    cases = [("as exported", (0, 0, 0), 0.0), (f"with {ck['payload'] * 1e3:.0f} g payload", (0, 0, 0), ck["payload"])]
    if cfg.get("battery", {}).get("enabled"):
        cases += [(f"battery {slide * 1e3:.0f} mm forward", (slide, 0, 0), 0.0), (f"battery {slide * 1e3:.0f} mm back", (-slide, 0, 0), 0.0)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for clip in raw["clips"]:
            c = convert(clip, raw, shift, model, cfg, full)
            path = out / f"{c['name']}.npz"
            np.savez(path, servos=c["servos"], ctrl=c["ctrl"], dt=c["dt"], loop=c["loop"], speed=c["speed"], left=c["left"],
                     turn=c["turn"], radius=c["radius"], body=c["body"],
                     feet_names=list(c["feet"]), feet=np.stack(list(c["tips"].values()), 1),
                     contact=np.stack(list(c["contact"].values()), 1))
            res = list(pool.map(play.run, [(path, cfg["motion"]["cycles"], b, w, ck["payload_pos"]) for _, b, w in cases])) if full else []
            L += describe(c, [(lab, r) for (lab, _, _), r in zip(cases, res)], cfg)
            print(f"{c['name']}: {len(c['frames'])} frames, {len(merge(c['issues']))} problem(s), intended {c['speed'] * 1e3:.0f} mm/s"
                  + (f", curve {side(c['radius'] * 1e3, 'mm', 0)}" if np.isfinite(c["radius"]) else ", straight")
                  + (f", simulated {res[0]['speed'] * 1e3:.0f} mm/s" if full else "") + ("" if c["loop"] else ", NOT a loop"))
    if not full:
        L += ["Quick report: no clearance checks, no simulated walk. `make motion FULL=1` for those.", ""]
    (gen / "motion_report.md").write_text("\n".join(L))
    print("wrote generated/motions/, generated/motion_report.md")


if __name__ == "__main__":
    main()
