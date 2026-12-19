BLEND   ?= blender/turtoise_improved_front.blend
BLENDER ?= flatpak run org.blender.Blender
PY      := .venv/bin/python
COLLECTION := $(shell sed -n 's/^collection: *\([^ \#]*\).*/\1/p' config/export.yaml)

.PHONY: export extract build check view fixed

export: build            ## .blend -> generated/
extract: | .venv
	$(BLENDER) -b "$(abspath $(BLEND))" --python-exit-code 1 -P "$(CURDIR)/blender/extract.py" -- "$(CURDIR)/generated/ir" "$(COLLECTION)"
build: extract
	$(PY) -m pipeline.build
check:                   ## reach, clearance and servo load -> generated/drivetrain_report.md
	$(PY) -m pipeline.drivetrain
view:                    ## standing on the floor
	$(PY) -m mujoco.viewer --mjcf=generated/tortoise.xml
fixed:                   ## body bolted in the air, to play with the servo sliders
	$(PY) -m mujoco.viewer --mjcf=generated/tortoise_fixed.xml
.venv:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
