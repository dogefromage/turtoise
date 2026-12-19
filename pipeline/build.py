"""Stage 2: python -m pipeline.build   (generated/ir -> generated/*.xml + validation_report.md)"""
from pathlib import Path

import yaml

from . import ir, mjcf, validate

ROOT = Path(__file__).resolve().parent.parent


def main():
    cfg, servos, materials = (yaml.safe_load((ROOT / "config" / f"{n}.yaml").read_text())
                              for n in ("export", "servos", "materials"))
    out = ROOT / "generated"
    robot = ir.load(out / "ir", cfg["mirror"])
    b = mjcf.Builder(robot, cfg, servos, materials, out)
    files = b.write()
    rep = out / "validation_report.md"
    st, _ = validate.report(b, files[0], files[1] if len(files) > 1 else None, rep)
    for w in b.warn:
        print("WARNING:", w.replace("`", ""))
    print(f"total mass {1e3 * st['mass']:.0f} g; wrote {', '.join(str(p.relative_to(ROOT)) for p in [*files, rep])}")


if __name__ == "__main__":
    main()
