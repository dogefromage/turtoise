"""Drive the simulated robot: python -m sim.drive [--rate 1.0] [--speed 1.0] [--payload kg]

Arrow keys or WASD: walk, in body coordinates (left + right steer, down walks backwards).
Hold left shift: sprint. Click on the floor: the vector
to that point is the input, so its angle picks the blend. No path planning: it can circle points beside or behind it.
"""
import argparse
import time

import glfw
import mujoco
import numpy as np
import yaml

from .gait import Gait
from .play import ROOT, SETTLE, load

ARROW = 0.15    # m, length of an arrow at full speed
PREVIEW = 30.0  # s of expected path to draw
KEYS = {(1, 0): (glfw.KEY_UP, glfw.KEY_W), (-1, 0): (glfw.KEY_DOWN, glfw.KEY_S),
        (0, 1): (glfw.KEY_LEFT, glfw.KEY_A), (0, -1): (glfw.KEY_RIGHT, glfw.KEY_D)}
INPUT, COMMAND, ACTUAL, PATH = (1, .75, .1, 1), (.1, .7, 1, 1), (.9, .2, .9, 1), (.1, .7, 1, .5)
GOOD, BAD = (.2, .9, .3, 1), (1, .15, .1, 1)
HELP = "Arrows / WASD\nLeft shift\nClick floor\nSpace\nBackspace\nDrag / scroll\nEsc"
HELP2 = "walk\nsprint\nwalk there\nstop\nrestart\ncamera\nquit"


class Robot:
    """Simulation and controller, without a window."""

    def __init__(self, cfg, speed=1.0, payload=0.0):
        self.cfg, self.speed = cfg["drive"], speed
        self.gait = Gait(self.cfg, speed)
        self.m, self.d, self.ids = load(self.gait, payload, cfg["check"]["payload_pos"])
        m = self.m
        self.floor = m.geom("floor").id
        self.feet = {g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and m.geom(g).name.startswith("COL-")}
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)
        self.gait = Gait(self.cfg, self.speed)
        self.target, self.input, self.vel = None, np.zeros(2), np.zeros(2)

    def axes(self):
        """Position, forward and left on the floor."""
        f = -self.d.xmat[1].reshape(3, 3)[:2, 1]
        f = f / np.linalg.norm(f)
        return self.d.xpos[1][:2].copy(), f, np.array([-f[1], f[0]])

    def wanted(self, keys):
        """Keys win over the clicked target. Both give a vector (forward, left) of length 0..1."""
        keys = np.asarray(keys, float)
        if keys.any():
            self.target = None
            return keys / np.linalg.norm(keys)
        if self.target is None:
            return np.zeros(2)
        p, f, l = self.axes()
        gap = self.target - p
        dist = np.linalg.norm(gap)
        if dist < self.cfg["arrive"]:
            self.target = None
            return np.zeros(2)
        return np.array([gap @ f, gap @ l]) / dist * np.clip(dist / self.cfg["full_speed_distance"], self.cfg["min_pace"], 1)

    def step(self, keys=(0, 0), sprint=0.0):
        """keys: (forward, left), sprint: 0..1."""
        d, dt = self.d, self.m.opt.timestep
        if d.time < SETTLE:
            d.ctrl[self.ids] = self.gait.targets() * d.time / SETTLE
        else:
            self.input = self.wanted(keys)
            d.ctrl[self.ids] = self.gait.step(self.input, dt, sprint)
        mujoco.mj_step(self.m, d)
        self.vel += (d.qvel[:2] - self.vel) * dt  # averaged over about a second

    def support(self):
        """Feet on the floor in order around their center, the center of mass, and whether it is above them."""
        pts = [c.pos[:2].copy() for c in self.d.contact if self.floor in (c.geom1, c.geom2) and {c.geom1, c.geom2} & self.feet]
        com = self.d.subtree_com[1][:2].copy()
        if len(pts) < 3:
            return pts, com, False
        pts = np.array(pts)
        r = pts - pts.mean(0)
        pts = pts[np.argsort(np.arctan2(r[:, 1], r[:, 0]))]
        e, g = np.roll(pts, -1, 0) - pts, com - pts
        return pts, com, bool((e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0] > 0).all())

    def path(self, n=40):
        """Where the current command leads."""
        p, f, l = self.axes()
        v, s, w = self.gait.motion()
        h, dt, out = 0.0, PREVIEW / n, [p]
        for _ in range(n):
            c, k = np.cos(h + w * dt / 2), np.sin(h + w * dt / 2)
            out.append(out[-1] + ((v * c - s * k) * f + (v * k + s * c) * l) * dt)
            h += w * dt
        return out


class Window:
    def __init__(self, robot):
        self.r, self.press, self.moved = robot, None, False
        if not glfw.init():
            raise SystemExit("cannot open a window")
        glfw.window_hint(glfw.SAMPLES, 4)
        self.w = glfw.create_window(1280, 800, "Tortoise", None, None)
        if not self.w:
            raise SystemExit("cannot open a window")
        glfw.make_context_current(self.w)
        glfw.swap_interval(1)
        self.cam, self.opt = mujoco.MjvCamera(), mujoco.MjvOption()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid, self.cam.distance, self.cam.azimuth, self.cam.elevation = 1, 0.9, 60, -35
        self.scn = mujoco.MjvScene(robot.m, maxgeom=5000)
        self.ctx = mujoco.MjrContext(robot.m, mujoco.mjtFontScale.mjFONTSCALE_150)
        glfw.set_mouse_button_callback(self.w, self.on_button)
        glfw.set_cursor_pos_callback(self.w, self.on_move)
        glfw.set_scroll_callback(self.w, lambda w, dx, dy: self.camera(mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -0.05 * dy))
        glfw.set_key_callback(self.w, self.on_key)

    def camera(self, action, dx, dy):
        mujoco.mjv_moveCamera(self.r.m, action, dx, dy, self.cam)

    def on_key(self, w, key, code, act, mods):
        if act != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(w, True)
        elif key == glfw.KEY_SPACE:
            self.r.target = None
        elif key == glfw.KEY_BACKSPACE:
            self.r.reset()

    def on_button(self, w, button, act, mods):
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        if act == glfw.PRESS:
            self.press = self.last = glfw.get_cursor_pos(w)
            self.moved = False
        else:
            if self.press and not self.moved:
                p = self.pick(*glfw.get_cursor_pos(w))
                if p is not None:
                    self.r.target = p
            self.press = None

    def on_move(self, w, x, y):
        if not self.press:
            return
        self.moved |= np.hypot(x - self.press[0], y - self.press[1]) > 5  # less is a click, more turns the camera
        if self.moved:
            h = glfw.get_window_size(w)[1]
            self.camera(mujoco.mjtMouse.mjMOUSE_ROTATE_V, 0, (y - self.last[1]) / h)
            self.camera(mujoco.mjtMouse.mjMOUSE_ROTATE_H, (x - self.last[0]) / h, 0)
        self.last = (x, y)

    def pick(self, x, y):
        """Point of the floor under the cursor, None above the horizon."""
        W, H = glfw.get_window_size(self.w)
        a, b = self.scn.camera
        pos, fwd, up = (np.array(a.pos) + b.pos) / 2, np.array(a.forward, float), np.array(a.up, float)
        tall = (a.frustum_top - a.frustum_bottom) / 2
        ray = (fwd * a.frustum_near + up * ((a.frustum_top + a.frustum_bottom) / 2 + (1 - 2 * y / H) * tall)
               + np.cross(fwd, up) * (2 * x / W - 1) * tall * W / H)
        drop = self.r.d.geom_xpos[self.r.floor][2] - pos[2]
        return (pos + ray * drop / ray[2])[:2] if ray[2] < -1e-6 else None

    def keys(self):
        return sum(np.array(v) * any(glfw.get_key(self.w, k) == glfw.PRESS for k in ks) for v, ks in KEYS.items())

    def shape(self, kind, width, a, b, color, z, label=""):
        """Arrow or line from a to b, or a sphere at a (b None), z above the floor."""
        s = self.scn
        if s.ngeom >= s.maxgeom:
            return
        g, z = s.geoms[s.ngeom], z + self.r.d.geom_xpos[self.r.floor][2]
        mujoco.mjv_initGeom(g, kind, np.full(3, width), np.array([*a, z], float), np.eye(3).ravel(), np.array(color, np.float32))
        if b is not None:
            if np.hypot(*(b - a)) < 1e-3:
                return
            mujoco.mjv_connector(g, kind, width, np.array([*a, z], float), np.array([*b, z], float))
        g.label = label
        s.ngeom += 1

    def decorate(self):
        r, G = self.r, mujoco.mjtGeom
        p, f, l = r.axes()
        full = r.gait.twist[2][0] * r.speed  # speed of the straight clip
        cmd = r.gait.command()
        self.shape(G.mjGEOM_ARROW, .006, p, p + (r.input[0] * f + r.input[1] * l) * ARROW, INPUT, .115, "input")
        self.shape(G.mjGEOM_ARROW, .006, p, p + (cmd[0] * f + cmd[1] * l) * ARROW, COMMAND, .135, "smoothed")
        self.shape(G.mjGEOM_ARROW, .006, p, p + r.vel / full * ARROW, ACTUAL, .155, "actual")
        path = r.path()
        for a, b in zip(path, path[1:]):
            self.shape(G.mjGEOM_CAPSULE, .0015, a, b, PATH, .002)
        pts, com, ok = r.support()
        for i in range(len(pts)):
            self.shape(G.mjGEOM_CAPSULE, .001, pts[i], pts[(i + 1) % len(pts)], GOOD if ok else BAD, .003)
        self.shape(G.mjGEOM_SPHERE, .005, com, None, GOOD if ok else BAD, .004)
        if r.target is not None:
            self.shape(G.mjGEOM_CAPSULE, .001, p, r.target, INPUT, .006)
            self.shape(G.mjGEOM_SPHERE, .01, r.target, None, INPUT, .005, "target")

    def draw(self):
        r = self.r
        view = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(self.w))
        mujoco.mjv_updateScene(r.m, r.d, self.opt, None, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        self.decorate()
        mujoco.mjr_render(view, self.scn, self.ctx)
        _, f, l = r.axes()
        v, s, w = r.gait.motion()
        rows = [("Input fwd, left", f"{r.input[0]:+.2f}, {r.input[1]:+.2f}"), ("Pace, steer", f"{r.gait.pace:+.2f}, {r.gait.steer:+.2f}"),
                ("Sprint", f"{r.gait.fast:.0%}"),
                ("Expected mm/s", f"{v * 1e3:+.0f}, {s * 1e3:+.0f}"), ("Actual mm/s", f"{r.vel @ f * 1e3:+.0f}, {r.vel @ l * 1e3:+.0f}"),
                ("Expected deg/s", f"{np.degrees(w):+.1f}"),
                ("Target", "-" if r.target is None else f"{np.linalg.norm(r.target - r.d.xpos[1][:2]) * 100:.0f} cm")]
        font = mujoco.mjtFont.mjFONT_NORMAL
        mujoco.mjr_overlay(font, mujoco.mjtGridPos.mjGRID_TOPLEFT, view, *("\n".join(c) for c in zip(*rows)), self.ctx)
        mix = [("Blend", "")] + [(n, f"{w:.2f}") for n, w in r.gait.mixture()] + [("M mirrored, R reversed", "")]
        mujoco.mjr_overlay(font, mujoco.mjtGridPos.mjGRID_LEFT, view, *("\n".join(c) for c in zip(*mix)), self.ctx)
        mujoco.mjr_overlay(font, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, view, HELP, HELP2, self.ctx)

    def run(self, rate):
        last, owed = time.perf_counter(), 0.0
        while not glfw.window_should_close(self.w):
            now = time.perf_counter()
            owed += min(now - last, 0.05) * rate  # a slow computer gets slow motion, not a growing backlog
            last = now
            keys, sprint = self.keys(), float(glfw.get_key(self.w, glfw.KEY_LEFT_SHIFT) == glfw.PRESS)
            while owed > 0:
                self.r.step(keys, sprint)
                owed -= self.r.m.opt.timestep
            self.draw()
            glfw.swap_buffers(self.w)
            glfw.poll_events()
        glfw.terminate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=1.0, help="playback speed of the window, 0.3 = slow motion")
    ap.add_argument("--speed", type=float, default=1.0, help="tempo of the steps at full input, physics unchanged; servos run out near 2.5")
    ap.add_argument("--payload", type=float, default=0.0, help="extra weight on the body in KILOGRAMS, e.g. 0.24")
    a = ap.parse_args()
    if a.rate <= 0 or a.speed <= 0:
        ap.error("--rate and --speed must be above 0")
    cfg = yaml.safe_load((ROOT / "config/export.yaml").read_text())
    missing = [n for n in cfg["drive"]["clips"].values() if not (ROOT / f"generated/motions/{n}.npz").exists()]
    if missing:
        raise SystemExit(f"clips not found: {', '.join(missing)}. Run make motion first, or change drive.clips in config/export.yaml")
    Window(Robot(cfg, a.speed, a.payload)).run(a.rate)


if __name__ == "__main__":
    main()
