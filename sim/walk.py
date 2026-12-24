"""Watch a clip on the simulated robot: python -m sim.walk [clip] [--rate 1.0] [--speed 1.0] [--payload kg]

The battery_* sliders in the Control panel move the battery while it walks. Servo sliders are driven by the clip.
"""
import argparse
import time

import mujoco.viewer
import yaml

from .play import GEN, ROOT, SETTLE, Clip, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", nargs="?", default="walk")
    ap.add_argument("--rate", type=float, default=1.0, help="playback speed of the viewer, 0.3 = slow motion")
    ap.add_argument("--speed", type=float, default=1.0, help="tempo of the clip, physics unchanged: 0.1 = steps 10x slower")
    ap.add_argument("--payload", type=float, default=0.0, help="extra weight on the body in KILOGRAMS, e.g. 0.24")
    a = ap.parse_args()
    path = GEN / "motions" / f"{a.clip}.npz"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run make motion first; clips: {[p.stem for p in path.parent.glob('*.npz')]}")
    cfg = yaml.safe_load((ROOT / "config/export.yaml").read_text())
    clip = Clip(path)
    m, d, ids = load(clip, a.payload, cfg["check"]["payload_pos"])
    with mujoco.viewer.launch_passive(m, d) as v:
        with v.lock():
            v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            v.cam.trackbodyid, v.cam.distance, v.cam.azimuth, v.cam.elevation = 1, 0.6, 40, -20
        while v.is_running():
            t = time.perf_counter()
            with v.lock():
                for _ in range(max(1, round(a.rate / 60 / m.opt.timestep))):
                    d.ctrl[ids] = clip.at(min(d.time, SETTLE) + max(0.0, d.time - SETTLE) * a.speed)
                    mujoco.mj_step(m, d)
            v.sync()
            time.sleep(max(0, 1 / 60 - (time.perf_counter() - t)))


if __name__ == "__main__":
    main()
