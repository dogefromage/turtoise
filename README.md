# Tortoise

A 3D-printed walking tortoise robot driven by hobby servos. It is modeled, rigged and animated in Blender, then exported to MuJoCo for checks and simulation.

**Stack:** Blender (Flatpak, `bpy`), Python, MuJoCo, NumPy, SciPy, scikit-image, PyYAML, Make.

## Usage

`.venv` is created on first export. Override the input files with `BLEND=`, `ANIM=` and `BLENDER=`.

| Command | Does |
|---|---|
| `make export` | drivetrain `.blend` → MuJoCo models, `validation_report.md` |
| `make check` | reach, clearance and servo load → `drivetrain_report.md` |
| `make mirror` | drivetrain `.blend` → two-sided animation `.blend` with foot volumes; keeps existing Actions |
| `make motion` | every Action → `motions/*.npz`, quick `motion_report.md`; `FULL=1` adds clearance checks and a simulated walk |
| `make walk CLIP=walk` | play a clip in simulation, with battery position sliders |
| `make drive` | steer the walk with arrow keys / WASD, or click on the floor to walk there; hold left shift to sprint |
| `make view` / `make fixed` | open the model on the floor / bolted in the air |

`check`, `view` and `fixed` need `make export` first; `walk` and `drive` need `make motion`. Both take `RATE=0.3` (slow motion) and `SPEED=2` (faster steps, same physics).

## Layout

- `blender/`: `.blend` files and the scripts that run inside Blender
- `pipeline/`: model building, checks and motion export
- `sim/`: clip playback and steering
- `config/`: `export.yaml` (simulation, joints, battery, checks, steering), `servos.yaml`, `materials.yaml`
- `generated/`: all output, not in git, never edit by hand

## Naming

`PREFIX-limb_part[_member][.R|.L]`, e.g. `SRV-fore_leg_fwd.R`. Limbs are `fore` and `hind`; members are `fwd`, `lat` and `hip`. Centered parts have no side suffix.

| Bone | Meaning |
|---|---|
| `SRV-` | servo horn, from servo axis to rod end; exactly one free IK axis, with limits |
| `ROD-` | rod, from horn to leg; IK constraint targets its `MCH-` bone |
| `MCH-` | point on the leg where the rod attaches |
| `JNT-` | passive joint |
| `LNK-` | passive link carried by a servo horn |
| `EFF-` | rigid end point, merged into its parent; the foot's follows its `IK-` bone |
| `IK-`, `CTRL-` | animation controls, not exported |

| Object | Meaning |
|---|---|
| `VIS-` | visual mesh, also gives the mass; `VIS-servo_<name>` must match `SRV-<name>` |
| `COL-` | collider: sphere or cube empty, or mesh |
| `SITE-` | marker; added automatically for sphere colliders |
| `MASS-` | point mass, custom property `kg` |

## Rig rules

- Only the `robot` collection is exported. It holds one armature, and every object is parented to a bone.
- Units are meters, Z up, forward is -Y. Rest pose is joint angle 0.
- Unlocked IK axes are the degrees of freedom; IK limits are the joint limits.
- Model the right side (`.R`) only; the left is mirrored.
- Animate in the animation `.blend`, one Action per clip. Change the rig in the drivetrain `.blend`, then run `make mirror`.
