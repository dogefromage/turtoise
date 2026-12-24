"""Steerable walk: blends the straight, fast, diagonal and hard-turn clips from a direction vector in body coordinates."""
import numpy as np

from .play import GEN, Clip

FINISH = 0.5  # lowest pace while a foot is still in the air, so that the robot never stops on three legs


def slew(x, goal, step):
    return x + np.clip(goal - x, -step, step)


def swings(contact):
    """[(lift-off, touch-down)] per foot in frames, each foot swinging once per cycle."""
    out = []
    for c in contact.T:
        up = np.flatnonzero(c & ~np.roll(c, -1)) + 1
        if len(up) != 1:
            return None
        out.append((int(up[0]) % len(c), int(up[0]) % len(c) + int((~c).sum())))
    return out


def align(clip, base, name):
    """Frame of clip for every frame 0..n of base, such that the feet lift and land together."""
    n, k = len(base.ctrl), len(clip.ctrl)
    if n == k:
        return np.arange(n + 1.0)
    a, b = swings(base.contact), swings(clip.contact)
    if a is None or b is None or np.argsort([x[0] for x in a]).tolist() != np.argsort([x[0] for x in b]).tolist():
        raise SystemExit(f"{name} cannot be blended: its feet do not step once each, in the same order as in the straight clip")
    order = np.argsort([x[0] for x in a])
    x, y = [], []
    for i, f in enumerate(order):
        nxt = order[(i + 1) % len(order)]
        wrap = i + 1 == len(order)
        for ev, s, m in ((x, a, n), (y, b, k)):  # a foot may land just after the next one lifts: keep the order
            ev += [s[f][0], min(s[f][1], s[nxt][0] + wrap * m - 0.5)]
    x, y = np.array(x), np.array(y)
    return np.interp(np.arange(n + 1), np.r_[x - n, x, x + n], np.r_[y - k, y, y + k])


class Gait:
    """phase runs through the cycle of the straight clip, backwards to walk backwards. pace: -1..1, share of full tempo.
    steer: -1 (hard right) .. 1 (hard left). fast: 0..1, sprint. The fast clip replaces the others when going
    straight, less in curves, not in a hard turn, and the other clips step faster. All follow the input at a limited rate."""

    def __init__(self, cfg, tempo=1.0):
        self.names = names = cfg["clips"]
        a, fast, diag, hard = clips = [Clip(GEN / "motions" / f"{names[k]}.npz") for k in ("straight", "fast", "diagonal", "hard")]
        for c, n in zip(clips, (names[k] for k in ("straight", "fast", "diagonal", "hard"))):
            if not c.loop or c.servos != a.servos or len(c.ctrl) % 2:
                raise SystemExit(f"{n} cannot be blended: all drive clips must loop and have an even number of frames")
            if c is not fast and (len(c.ctrl) != len(a.ctrl) or c.dt != a.dt):
                raise SystemExit(f"{n} cannot be blended: it must be as long as the straight clip")
        self.servos, self.n = a.servos, len(a.ctrl)
        # a right turn is the left turn with the sides swapped, half a cycle later so that the same foot moves first
        swap = [a.servos.index(s[:-1] + {"L": "R", "R": "L"}[s[-1]]) for s in a.servos]
        half = self.n // 2
        self.knots = np.linspace(-1, 1, 5)
        # in the order of weights(): hard right, diagonal right, straight, diagonal left, hard left, fast
        self.ctrl = [np.roll(c.ctrl[:, swap], half, 0) for c in (hard, diag)] + [c.ctrl for c in (a, diag, hard, fast)]
        self.twist = np.array([(c.speed, -c.left, -c.turn) for c in (hard, diag)] + [(c.speed, c.left, c.turn) for c in (a, diag, hard, fast)])
        contact = [np.roll(c.contact, half, 0) for c in (hard, diag)] + [c.contact for c in (a, diag, hard, fast)]
        same = np.arange(self.n + 1.0)
        self.frame = np.array([same] * 5 + [align(fast, a, names["fast"])])  # clip x phase -> frame of that clip
        self.time = np.diff(self.frame, axis=1) * np.array([[a.dt]] * 5 + [[fast.dt]])  # seconds each clip needs per phase step
        self.period = self.time.sum(1)
        down = [c.all(1)[np.floor(f).astype(int) % len(c)] & c.all(1)[np.ceil(f).astype(int) % len(c)] for c, f in zip(contact, self.frame)]
        self.down = np.array(down)[:, :-1]  # clip x phase: all feet on the ground
        if not self.down.all(0).any():
            raise SystemExit("the drive clips never have all four feet on the ground at the same time")
        self.tempo, self.ramp, self.sprint_tempo = tempo, cfg["ramp"], cfg["sprint_tempo"]
        self.phase, self.pace, self.steer, self.fast, self.way = 0.0, 0.0, 0.0, 0.0, 1.0

    def weights(self):
        w = np.array([np.interp(self.steer, self.knots, e) for e in np.eye(5)])
        fast = self.fast * (1 - abs(self.steer))
        return np.append(w * (1 - fast), fast)

    def boost(self):
        """Tempo of each clip from sprinting. The fast clip is already fast."""
        return np.array([1 + self.fast * (self.sprint_tempo - 1)] * 5 + [1.0])

    def mixture(self):
        """[(clip name, share)] with M = mirrored, R = reversed."""
        w = self.weights()
        side, back = " M" if self.steer < 0 else "", " R" if self.way < 0 else ""
        return [(self.names["straight"] + back, w[2]), (self.names["fast"] + back, w[5]),
                (self.names["diagonal"] + back + side, w[1] + w[3]), (self.names["hard"] + back + side, w[0] + w[4])]

    def standing(self):
        """All feet on the ground, in every clip of the current mixture."""
        i, used = int(self.phase), self.weights() > 0
        return bool(self.down[used, i % self.n].all() and self.down[used, (i + 1) % self.n].all())

    def step(self, vec, dt, fast=0.0):
        """vec: wanted direction (forward, left), length 0..1. fast: wanted sprint, 0..1.
        Returns the servo targets after dt seconds."""
        fwd, left = vec
        size = min(1.0, float(np.hypot(fwd, left)))
        if size > 0.02:
            way = -1.0 if fwd < -1e-6 else 1.0
            steer = np.arctan2(left, abs(fwd)) / (np.pi / 2)  # 45 deg = the diagonal clip, 90 deg = the hard turn
            self.steer = slew(self.steer, steer, dt / self.ramp)
            self.pace = slew(self.pace, way * size, dt / self.ramp)
        else:
            low = 0.0 if self.standing() else FINISH * self.way
            self.pace = slew(self.pace, low, dt / self.ramp)
        if self.pace:
            self.way = np.sign(self.pace)
            self.fast = slew(self.fast, fast, dt / self.ramp)
        # clips of different length: every clip alone plays at its own tempo, a mixture in between
        need = self.weights() / self.boost() @ self.time[:, int(self.phase) % self.n]
        self.phase = (self.phase + self.pace * self.tempo * dt / need) % self.n
        return self.targets()

    def targets(self):
        i = int(self.phase) % self.n
        x = self.phase - int(self.phase)
        out = 0.0
        for w, c, f in zip(self.weights(), self.ctrl, self.frame):
            if w > 0:
                t = f[i] * (1 - x) + f[i + 1] * x
                j = int(np.floor(t))
                out = out + w * (c[j % len(c)] * (1 - t + j) + c[(j + 1) % len(c)] * (t - j))
        return out

    def command(self):
        """The smoothed input, as a vector like the one given to step()."""
        a = self.steer * np.pi / 2
        return np.array([self.pace * np.cos(a), abs(self.pace) * np.sin(a)])

    def motion(self):
        """Expected forward and left speed in m/s and turning in rad/s at the root bone, averaged over a cycle."""
        w = self.weights() * self.period
        return w @ self.twist / (w / self.boost()).sum() * self.pace * self.tempo
