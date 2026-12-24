"""Open-loop playback of an exported clip: servo targets over time, and a headless run that measures the walk."""
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "generated"
SETTLE = 1.0  # s, time to move from the rest pose to the first frame


class Clip:
    def __init__(self, path):
        z = np.load(path)
        self.servos, self.ctrl, self.dt = [str(s) for s in z["servos"]], z["ctrl"], float(z["dt"])
        self.period, self.speed, self.loop = len(self.ctrl) * self.dt, float(z["speed"]), bool(z["loop"])
        self.contact = z["contact"]  # frame x foot: meant to be on the ground
        # steady motion the clip is meant for: speed (forward) and left in m/s, turn in rad/s, radius in m; + = left, inf = straight
        self.left, self.turn, self.radius = float(z["left"]), float(z["turn"]), float(z["radius"])

    def at(self, t):
        """Servo targets at time t, linear between frames. Looping clips repeat, others hold the last frame."""
        if t < SETTLE:
            return self.ctrl[0] * t / SETTLE
        x, n = (t - SETTLE) / self.dt, len(self.ctrl)
        i = int(x)
        if not self.loop and i >= n - 1:
            return self.ctrl[-1]
        return self.ctrl[i % n] * (1 - x + i) + self.ctrl[(i + 1) % n] * (x - i)


def load(clip, payload=0.0, payload_pos=(0, 0, 0)):
    spec = mujoco.MjSpec.from_file(str(GEN / "tortoise_walk.xml"))
    if payload:
        b = spec.body(spec.worldbody.first_body().name).add_body(name="payload", pos=payload_pos)
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.03, .04, .01], mass=payload, contype=0, conaffinity=0,
                   rgba=[0.5, 0.5, 0.5, 0.3])
    m = spec.compile()
    return m, mujoco.MjData(m), [m.actuator(s).id for s in clip.servos]


def run(job):
    """job: clip file, cycles, battery offset (fwd, left, up) in m, payload kg and position. Returns measurements."""
    path, cycles, battery, payload, pos = job
    clip = Clip(path)
    m, d, ids = load(clip, payload, pos)
    for n, v in zip(("fwd", "left", "up"), battery):
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"battery_{n}")
        if a >= 0:
            d.ctrl[a] = v
            d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]] = v
    warm = 1  # cycles to ignore at the start
    end = SETTLE + cycles * clip.period
    shell = {g for g in range(m.ngeom) if m.geom(g).name.startswith("COL-shell")}
    floor = m.geom("floor").id
    feet = {g: f"{m.geom(g).name[4:].split('_')[0]}.{m.geom(g).name[-1]}" for g in range(m.ngeom)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and m.geom(g).name.startswith("COL-")}
    touch, count = {n: np.zeros(len(clip.ctrl)) for n in feet.values()}, np.zeros(len(clip.ctrl))
    start, log, peak, belly, steps = None, [], np.zeros(len(ids)), 0, 0
    while d.time < end:
        d.ctrl[ids] = clip.at(d.time)
        mujoco.mj_step(m, d)
        if d.time < SETTLE + warm * clip.period:
            continue
        if start is None:
            start = (d.time, d.qpos[:2].copy())
        steps += 1
        peak = np.maximum(peak, np.abs(d.actuator_force[ids]))
        belly += any({c.geom1, c.geom2} & shell and floor in (c.geom1, c.geom2) for c in d.contact)
        i = int((d.time - SETTLE) / clip.dt) % len(clip.ctrl)
        count[i] += 1
        for n in {feet[g] for c in d.contact for g in (c.geom1, c.geom2) if g in feet}:
            touch[n][i] += 1
        if steps % 20 == 0:
            R = d.xmat[1].reshape(3, 3)
            log.append((np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))), np.degrees(np.arctan2(R[1, 0], R[0, 0])), d.qpos[2]))
    log = np.array(log)
    span = (d.time - start[0])
    move = d.qpos[:2] - start[1]
    return {"speed": -move[1] / span, "side": move[0] / span, "yaw": (log[-1, 1] - log[0, 1]) / span,
            "contact": {n: v / np.maximum(count, 1) for n, v in touch.items()},
            "tilt": log[:, 0].max(), "bob": np.ptp(log[:, 2]), "belly": belly / steps,
            "torque": peak / m.actuator_forcerange[ids, 1], "mass": float(m.body_subtreemass[1]),
            "bad": bool(sum(w.number for w in d.warning)) or not np.isfinite(d.qpos).all()}
