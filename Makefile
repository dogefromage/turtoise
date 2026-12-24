BLEND   ?= blender/turtoise_improved_front.blend
ANIM    ?= blender/tortoise_animation.blend
BLENDER ?= flatpak run org.blender.Blender
PY      := .venv/bin/python
COLLECTION := $(shell sed -n 's/^collection: *\([^ \#]*\).*/\1/p' config/export.yaml)

.PHONY: export extract build check mirror motion walk drive view fixed

export: build            ## .blend -> generated/
extract: | .venv
	$(BLENDER) -b "$(abspath $(BLEND))" --python-exit-code 1 -P "$(CURDIR)/blender/extract.py" -- "$(CURDIR)/generated/ir" "$(COLLECTION)"
build: extract
	$(PY) -m pipeline.build
check:                   ## reach, clearance and servo load -> generated/drivetrain_report.md
	$(PY) -m pipeline.drivetrain
mirror: build            ## drivetrain .blend -> two-sided animation .blend with foot volumes
	$(PY) -m pipeline.volumes
	$(BLENDER) -b "$(abspath $(BLEND))" --python-exit-code 1 -P "$(CURDIR)/blender/mirror.py" -- "$(abspath $(ANIM))" "$(CURDIR)/generated/volumes.json" "$(COLLECTION)"
motion: build            ## animation .blend -> generated/motions/*.npz + motion_report.md; FULL=1 adds clearances + sim
	$(BLENDER) -b "$(abspath $(ANIM))" --python-exit-code 1 -P "$(CURDIR)/blender/extract_motion.py" -- "$(CURDIR)/generated/ir/motions.json" "$(COLLECTION)"
	$(PY) -m pipeline.motion $(if $(FULL),--full)
CLIP    ?= walk
RATE    ?= 1
SPEED   ?= 1
walk:                    ## play an animation on the simulated robot, with battery sliders
	$(PY) -m sim.walk $(CLIP) --rate $(RATE) --speed $(SPEED)
drive:                   ## steer the simulated robot with arrow keys / WASD or by clicking on the floor
	$(PY) -m sim.drive --rate $(RATE) --speed $(SPEED)
view:                    ## standing on the floor
	$(PY) -m mujoco.viewer --mjcf=generated/tortoise.xml
fixed:                   ## body bolted in the air, to play with the servo sliders
	$(PY) -m mujoco.viewer --mjcf=generated/tortoise_fixed.xml
.venv:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
