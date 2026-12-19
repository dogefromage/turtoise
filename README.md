# Tortoise Animatronic: Blender → Sim → RL Pipeline

A 3D-printed tortoise robot that walks on hobby RC analog servos (position control only, no joint feedback). The robot is designed in Blender rather than CAD, so geometry only needs to be good enough to print. Locomotion uses RL with imitation rewards from walk cycles animated in Blender, conditioned on high-level commands (velocity, turn rate), in the style of Disney Research's robotic characters.

## Core idea

**Blender is the single source of truth.** One armature holds the kinematics, the joint limits, the servo assignment, the linkage geometry, the collision shapes *and* the reference animations. A two-stage export turns it into everything the sim needs. Because the walk cycle is animated on the robot's own rig, no retargeting is needed.

## Export pipeline

```
tortoise.blend
   │  Stage 1: blender -b tortoise.blend -P blender/extract.py   (bpy, Blender's Python; reads facts only)
   ▼
generated/ir/   robot.json + meshes/*.obj + motions_raw/*.npz
   │  Stage 2: python -m pipeline.build                         (venv: mujoco, numpy, scipy, trimesh)
   ▼
generated/      tortoise.xml, meshes/, motions/*.npz, linkages/*.npz, validation_report.md
   │
   ▼  python -m mujoco.viewer --mjcf generated/tortoise.xml
```

- **Stage 1 (`extract.py`)** reads the evaluated scene in rest pose: bones (parent, head, rest orientation, free axes from IK locks, custom properties), evaluated visual meshes in bone-local coordinates, `COL-`/`SITE-`/`MASS-` objects, and Actions sampled per frame (free-axis angles + world positions of `EFF-`/`SITE-`). Plus metadata (fps, units, Blender version, .blend file hash).
- **Stage 2 (`pipeline/`)**: `ir.py` (load and check), `mass.py` (mesh volume/inertia × density × infill + point masses), `linkages.py` (four-bar solve + `polycoef` fit, shoulder inverse solve), `mjcf.py` (body tree, hinges, actuators, closed chains, collision classes, sites), `motions.py` (leg-space → servo-space), `validate.py` (report + plots).
- One command (`make export` / `just export`) runs both stages and opens the viewer. Optional Blender add-on button "Export to Sim" runs the same command.
- Deterministic; `generated/` is never edited by hand.

## Repo layout

```
blender/      tortoise.blend, extract.py (+ optional export add-on)
pipeline/     ir.py, mass.py, linkages.py, mjcf.py, motions.py, validate.py, build.py
config/       servos.yaml, materials.yaml
generated/    ir/, tortoise.xml, meshes/, motions/, linkages/, validation_report.md   (never hand-edit)
sim/          env.py (servo model, rate limit, latency), rewards.py
train/        PPO config, domain randomization
deploy/       policy export (ONNX), bridge to PWM servo driver
```

## Naming conventions

The exporter decides what to do with an item **from its name alone**.

```
PREFIX-limb_part[_member][.L|.R]
```

- **PREFIX:** the role, in uppercase (see tables).
- **limb:** `fore`, `hind`, `head`, `neck`, `tail`, `body`. Use *fore/hind*, never front/back (back = dorsal).
- **part:** snake_case joint or part name (`shoulder`, `elbow`, `hip`, `knee`, `foot`, `shell_top`).
- **member:** `a`/`b`/… when several items share a group (e.g. two servos driving one shoulder).
- **side:** Blender's `.L`/`.R` suffix (enables X-mirror, Symmetrize, pose flipping); no suffix for centered parts. Rig the left side, Symmetrize, then check that custom properties carried over (the exporter fills missing `.R` properties from `.L`).

### Bones

| Prefix | Meaning | Exporter does | Example |
|---|---|---|---|
| `CTRL-` | Animator controls (root, body) | ignored | `CTRL-root`, `CTRL-body` |
| `IK-` | Foot targets you animate (position only) | ignored (clips sampled from joints) | `IK-fore_foot.L` |
| `JNT-` | Real robot joints; DoF = unlocked IK axes | body + hinge(s) | `JNT-fore_shoulder.L` (TPU), `JNT-fore_elbow.L` (bearing) |
| `EFF-` | Rigid effector, all IK axes locked | merged into parent body | `EFF-fore_foot.L` |
| `SRV-` | Servo horn: head on servo axis, tail at horn ball center | actuated hinge (+ servo mass at head) | `SRV-fore_shoulder_a.L` |
| `ROD-` | Linkage rod: head at horn ball, tail at leg-side ball | rod body + `connect` | `ROD-fore_shoulder_a.L` |
| `MCH-` | Rod target on the leg, parented to the `JNT-` it pushes | `connect` anchor point | `MCH-fore_shoulder_a.L` |

- **Linkage groups come from the shared key:** everything named `*-fore_shoulder_*.L` is one group, and the key names the joint the group drives. Single-servo linkages drop the member: `SRV-hind_knee.L`, `ROD-hind_knee.L`, `MCH-hind_knee.L`.
- **Bones are the linkage geometry:** horn length = `SRV-` length, rod length = `ROD-` length, attachment point = `MCH-` head. Place heads and tails exactly on pivot and ball centers. No separate linkage objects.
- **Bone custom properties:** `servo` (key into `servos.yaml`, on `SRV-`, or on `JNT-` if directly driven), `limit_<axis>` (`[min, max]` degrees per free axis, mirrored from IK limits if absent).
- Blender 4 bone collections (Controls / Joints / Mechanism) for visibility only. Names stay authoritative.

### Objects

All objects are **parented to a bone** (Parent → Bone), never to the armature as a whole. The parent bone defines which link they belong to.

| Prefix | What | Example |
|---|---|---|
| `VIS-` | Visual/print mesh (evaluated, modifiers applied) | `VIS-fore_forearm.L`, `VIS-rod_fore_shoulder_a.L`, `VIS-shell` |
| `COL-` | Collider: Empty (sphere/cube, display size = radius/half-size) or primitive mesh | `COL-fore_foot.L`, `COL-shell_top`, `COL-shell_belly_1` |
| `SITE-` | Marker (foot contact, IMU, camera) | `SITE-fore_foot.L`, `SITE-imu` |
| `MASS-` | Point mass, custom property `kg` | `MASS-battery`, `MASS-pcb` |

- Colliders go on the bone of the link they belong to: foot spheres on `EFF-*_foot`, shell colliders on the body bone. **Never on `SRV-`/`ROD-`.**
- `SITE-*_foot` is auto-created at the center of `COL-*_foot` if missing (contact point = one radius below).
- Servo masses come from `servos.yaml` at each `SRV-` head; no `MASS-` needed for servos.

### Example (fore leg)

```
robot (armature)
└─ JNT-body
   ├─ VIS-shell, COL-shell_top, COL-shell_belly_1, SITE-imu, MASS-battery
   ├─ JNT-fore_shoulder.L            (TPU, X+Z free, Euler order fixed)
   │  ├─ VIS-fore_upper.L
   │  └─ JNT-fore_elbow.L            (bearing, X free)
   │     ├─ VIS-fore_forearm.L
   │     ├─ MCH-fore_shoulder_a.L
   │     ├─ MCH-fore_shoulder_b.L
   │     └─ EFF-fore_foot.L          (all locked; IK → IK-fore_foot.L)
   │        ├─ COL-fore_foot.L
   │        └─ SITE-fore_foot.L      (optional)
   ├─ SRV-fore_shoulder_a.L → ROD-fore_shoulder_a.L   (IK → MCH-fore_shoulder_a.L)
   └─ SRV-fore_shoulder_b.L → ROD-fore_shoulder_b.L   (IK → MCH-fore_shoulder_b.L)
CTRL-root → IK-fore_foot.L …
```

## Rigging conventions

- **DoF = IK locks.** Joint freedom is set in Bone Properties → Inverse Kinematics (Lock IK X/Y/Z, Limit X/Y/Z). Don't use Limit Rotation constraints on bones in an IK chain (the IK solver ignores them, and they cause drift).
- Joint axes are the bone's rest-pose local axes (as set in Edit Mode).
- **Rest pose = `qpos0`:** body frames come from bone heads in rest pose; joint angle 0 = as modeled.
- **2-DoF joints:** set the pose bone rotation mode to a fixed Euler order (e.g. `XZY`); the exporter emits the MuJoCo hinges in that same order.
- **IK setup:** IK constraint on `EFF-` (all axes locked), Chain Length set explicitly (never 0), Stretch off, target not a child of the chain. Rods: IK on `ROD-` → `MCH-`, chain 2, `SRV-` locked to its single axis.
- Blender IK never "fails" (it just falls short). Reachability is decided by the exporter's analytic solve, not by Blender's IK numbers.
- **Animations:** one Action per clip (`walk_slow`, `walk_fast`, `turn_left`, `turn_right`, `idle`), looped, same fps everywhere. Animate in **leg space**; the exporter converts to servo angles.
- Z-up (same as MuJoCo), meters, all transforms applied. Feet can be smooth subdivision surfaces (visual only).

## Collisions

Contacts are opt-in per geom via bitmasks. Robot parts collide only with the world, never with each other:

```xml
<default>
  <default class="visual">    <geom contype="0" conaffinity="0" group="2"/> </default>
  <default class="robot_col"> <geom contype="2" conaffinity="1" group="3"/> </default>
</default>
<geom name="floor" type="plane" contype="1" conaffinity="2"/>
```

- Everything is `visual` except `COL-` objects (→ `robot_col`). `EFF-`, `SITE-`, `MCH-` create no geometry.
- Linkages (horns, rods) have mass, joints and `connect` constraints but no collision geometry.
- Self-collision is covered by joint limits from the validated workspace plus the static clearance check. Add selected pairs (e.g. foreleg ↔ shell) later only if needed.

## Linkages & parallel mechanisms

Servos drive the legs through linkages (servo horn → printed rod → printed leg), so servo angle ≠ leg angle. The motion is nonlinear, and leverage varies across the range.

**Single servo → single joint:**
- Sim: `SRV-` = actuated hinge; leg hinge coupled via `equality joint` with `polycoef` (4th-order fit of `θ_leg = f(θ_servo)`). Rod not modeled.
- Exporter solves the four-bar analytically from bone geometry, fits the polynomial, checks monotonicity and mechanical advantage.

**Two servos → one 2-DoF joint** (fore shoulders):
- Shoulder = TPU flexure: bends on 2 axes, resists twist → **2 hinges (universal joint) with `stiffness`/`damping`**. The servos always work against this spring.
- Two rods push the forearm from different directions → **closed chain**:
  ```
  JNT-fore_shoulder   2 hinges at TPU center (stiffness, damping)
  SRV-*               hinge + position actuator
  ROD-*               ball joint at horn tip, site at far end
  equality connect:   ROD-* tail ↔ MCH-* head
  ```
- **Inverse (leg pose → servo angles) is closed-form and independent per servo** (circle–sphere intersection). Used for references, open-loop playback and deploy. Forward kinematics is left to the sim.
- If a printed part doesn't match, re-measure and move the bones. Don't patch fits by hand.

**Hardware rules:**
- Ball joints (M3 RC rod ends) on at least one end of every rod in spatial linkages; plain pins bind.
- Rods meet the leg at ~60–120° to each other (seen from pivot) to keep the Jacobian well conditioned.
- Stay away from toggle: mechanical advantage ≥ ~0.3–0.5 of its best value across the working range.
- Measure TPU stiffness on the bench (known weights → deflection angle).

## `servos.yaml` (per servo type)

```yaml
MG996R:                  # placeholder values
  stall_torque: 1.1      # Nm, from datasheet, then derate
  no_load_speed: 6.5     # rad/s, enforced as target rate limit in env
  kp: 8.0                # fitted from bench step tests
  damping: 0.05
  armature: 0.002
  frictionloss: 0.02
  deadband: 0.01         # rad
  backlash: 0.01         # rad
  latency: 0.02          # s
  mass: 0.055            # kg
```

These map to MuJoCo `position` actuators (`kp`, `forcerange`) plus joint `damping`/`armature`/`frictionloss`. Speed limit, deadband, backlash and latency are modeled in `sim/env.py`. All values get randomized during training.

## Validation (run after every export)

- Replay each motion clip and compute required joint torques with `mj_inverse` → compare against `stall_torque`.
- **Linkages:** sweep a grid of leg poses → both servos have an inverse solution within limits; Jacobian condition number below a threshold; servo torque = Jᵀ × (gravity + TPU spring + foot load) vs `stall_torque`; rod clearance against shell and other rods. Plot the safe 2D workspace per shoulder (usually not a rectangle).
- Joint limits respected by every clip, and every clip stays inside the safe linkage workspace.
- CoM stays inside the support polygon (quasi-static check).
- Writes `generated/validation_report.md`.

## Control / training

- **Observations:** IMU (orientation + angular rate), previous actions, command, gait phase. (Optional: servo pot-tap readings if hardware mod is done.)
- **Actions:** servo target angles (rate-limited).
- **Reward:** command tracking + imitation of matching clip + smoothness/energy penalties; foot terms use `SITE-*_foot`.
- **Domain randomization:** mass/CoM, servo kp/latency/deadband/backlash (incl. linkage slop), TPU stiffness/damping/pivot offset (creep, hysteresis, temperature), friction, IMU noise.
- **Baseline first:** replay keyframed gait open-loop on hardware before any RL.

## Hardware notes

- RC analog servos, position-only. Add an **IMU** (e.g. BNO085). Without it the policy is near open-loop.
- Optional **pot-tap mod** on servos for rough joint position feedback (system ID + debugging).
- Bench system ID per servo type: step responses under load to fit `kp`, speed, latency.

## Roadmap

- [ ] Rename rig to naming conventions; IK locks + limits on all `JNT-`/`SRV-`/`EFF-`
- [ ] Stage 1 `extract.py`: bones, objects, meshes, Actions → `generated/ir/`
- [ ] Stage 2 `mjcf.py` for a single simple leg (end-to-end test), then full robot
- [ ] `mass.py`: mesh mass/inertia + `MASS-` + servo masses
- [ ] Four-bar solver + `polycoef` fit for single-servo joints
- [ ] Shoulder parallel mechanism: inverse solver, closed-chain MJCF export (universal joint + rods + `connect`)
- [ ] Motion export: Actions (leg space) → servo-space `motions/*.npz` via inverse solve
- [ ] `validate.py`: torque, workspace/Jacobian sweep, clearance, CoM + plots
- [ ] "Export to Sim" Blender button
- [ ] Servo bench test + TPU stiffness test → fill `servos.yaml`
- [ ] Open-loop gait replay in sim and on hardware
- [ ] MuJoCo Playground env with servo model
- [ ] Imitation + command-tracking RL, domain randomization
- [ ] Policy export + deploy bridge
