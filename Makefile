.PHONY: install lint fmt typecheck test test-fast check check-fast check-record docs-sync docs-check synth e2e-cpu acceptance report kaggle-src kaggle-smoke kaggle-push kaggle-status kaggle-output kaggle-promote kaggle-promote-wheels kaggle-promote-wheels-from kaggle-promote-models kaggle-promote-data kaggle-render-all

UV ?= uv
STAGE ?= smoke
SCENE ?= simroom
SUFFIX ?=
TIMEOUT ?= 7200
SMOKE_TIMEOUT ?= 1800

install:            ## create the venv and install core + dev deps
	$(UV) sync

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

fmt:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

typecheck:
	$(UV) run mypy

test:
	$(UV) run pytest

check: lint typecheck test docs-check   ## what CI runs (CPU only)

test-fast:          ## the CPU tests not marked slow (the -m here replaces the addopts' -m 'not gpu')
	$(UV) run pytest -m "not gpu and not slow"

check-fast: lint typecheck test-fast docs-check   ## the edit loop, under 2 minutes (NFR-2; ADR-038, accepted by ADR-040); slow-marked tests run in make check

docs-sync:          ## rewrite the generated blocks (results pages' acceptance gates, README scoreboard)
	$(UV) run world2 docs-sync

docs-check:         ## fail (exit 1, with a diff) when a generated block is stale; writes nothing
	$(UV) run world2 docs-sync --check

check-record:       ## M0.check_green evidence: make check, then (only if it passed) this commit's CI run via gh
	$(MAKE) check
	$(UV) run world2 check-record --out out/validation/check-record.json --local-green

synth:              ## generate the synthetic SimRoom scene (GT program + cameras + CPU renders)
	$(UV) run world2 synth-room --out out/simroom

e2e-cpu:            ## full pipeline on SimRoom with CPU stand-ins, then its acceptance report (fails unless pass)
	$(UV) run world2 e2e-cpu --out out/e2e
	$(UV) run world2 acceptance --scene simroom --evidence-map configs/evidence/simroom.e2e.yaml \
		--evidence-root out/e2e --out out/e2e/acceptance --no-docs

acceptance:         ## acceptance report of SCENE: out/acceptance/<scene>.{json,md} + docs/results copy
	$(UV) run world2 acceptance --scene $(SCENE)

# --- Kaggle (needs KAGGLE_API_TOKEN or KAGGLE_USERNAME/KAGGLE_KEY and www.kaggle.com reachable) ---
kaggle-src:         ## upload the repo snapshot as the private world2-src dataset
	$(UV) run world2 kaggle src

kaggle-smoke:       ## 10-minute T4 probe: versions, gsplat/SAM2/V-JEPA/MuJoCo-EGL/pycolmap, wheel cache
	$(UV) run world2 kaggle push --stage smoke --scene simroom --timeout $(SMOKE_TIMEOUT)

kaggle-push:        ## make kaggle-push STAGE=recon SCENE=mipnerf360_room [TIMEOUT=7200]
	$(UV) run world2 kaggle push --stage $(STAGE) --scene $(SCENE) --timeout $(TIMEOUT)

kaggle-status:
	$(UV) run world2 kaggle status --stage $(STAGE) --scene $(SCENE)

kaggle-output:
	$(UV) run world2 kaggle output --stage $(STAGE) --scene $(SCENE)

kaggle-promote:     ## copy a kernel output into the versioned world2-artifacts-<stage> dataset
	$(UV) run world2 kaggle promote --stage $(STAGE) --scene $(SCENE)

kaggle-promote-wheels:   ## wheels built by the smoke kernel → <user>/world2-wheels
	$(UV) run world2 kaggle promote --stage smoke --scene simroom --subdir wheels --dataset world2-wheels

kaggle-promote-wheels-from:   ## gsplat wheel built by another GPU kernel (wheels/<tag>/) → world2-wheels, keeping the wheels already there: make kaggle-promote-wheels-from STAGE=jepa_plan_eval SCENE=mipnerf360_room SUFFIX=-v9-reloc
	$(UV) run world2 kaggle promote --stage $(STAGE) --scene $(SCENE) --suffix "$(SUFFIX)" --subdir wheels --dataset world2-wheels --merge

kaggle-promote-models:   ## model snapshots from the fetch_models kernel → <user>/world2-models, keeping the models already there
	$(UV) run world2 kaggle promote --stage fetch_models --scene simroom --subdir artifacts/fetch_models/simroom/models --dataset world2-models --flat --merge

kaggle-promote-latents:  ## refiner latent cache of a train kernel → <user>/world2-refiner-latents-<scene> (make kaggle-promote-latents SCENE=mipnerf360_room SUFFIX=-v2); mount it with `world2 kaggle push --dataset world2-refiner-latents-<scene>`
	$(UV) run world2 kaggle promote --stage refiner_train --scene $(SCENE) --suffix "$(SUFFIX)" --subdir artifacts/refiner_train/$(SCENE)/latents --dataset world2-refiner-latents-$(subst _,-,$(SCENE))

kaggle-promote-data:     ## fetched scene (fetch_data kernel) → <user>/world2-data, keeping the scenes already there (make kaggle-promote-data SCENE=mipnerf360_garden)
	$(UV) run world2 kaggle promote --stage fetch_data --scene $(SCENE) --dataset world2-data --merge

kaggle-render-all:       ## regenerate kaggle/kernels/* (committed for reference)
	$(UV) run world2 kaggle render-all

report:                  ## collect pulled Kaggle metrics into docs/results/<scene>.md
	$(UV) run world2 report --artifacts out/kaggle --scene $(SCENE) --out docs/results/$(SCENE).md \
		$(if $(wildcard docs/results/$(SCENE).acceptance.json),--acceptance docs/results/$(SCENE).acceptance.json)

# --- browser viewer (S5; Node lives here only: make check never reaches these, S5-R9) ---
.PHONY: viewer-install viewer-check viewer-build viewer-e2e viewer-e2e-room viewer-e2e-clean

viewer-install:          ## install the viewer's pinned web dependencies from its lockfile (no install scripts)
	cd viewer && npm ci --ignore-scripts

viewer-check: viewer-install   ## viewer: generate, lint, type check, unit tests, build
	cd viewer && npm run gen && npm run lint && npm run typecheck && npm test && npm run build

viewer-build: viewer-install   ## build the viewer into viewer/dist (with dist/build-info.json)
	cd viewer && npm run gen && npm run build

viewer-e2e: viewer-build ## browser smoke test on a SimRoom bundle
	mkdir -p viewer/.e2e
	D=$$(mktemp -d "$(CURDIR)/viewer/.e2e/run-XXXXXX") && \
	$(UV) run world2 viewer synth-workspace --out $$D/ws --image-w 320 --image-h 240 && \
	$(UV) run world2 viewer export --scene simroom --workspace $$D/ws --out $$D/bundle && \
	$(UV) run world2 viewer synth-workspace --out $$D/ws-pair --image-w 320 --image-h 240 && \
	$(UV) run world2 edit --scene simroom --workspace $$D/ws-pair --edits tests/fixtures/viewer_edit_site.json \
		-o renderer=cpu -o image_w=48 -o image_h=36 -o orbit_views=4 -o drive_frames=16 -o fps=8 && \
	$(UV) run world2 viewer export --scene simroom --workspace $$D/ws-pair --edit viewer-site --with-before \
		--out $$D/bundle-pair && \
	cd viewer && W2_E2E_DIR=$$D ./node_modules/.bin/playwright test

viewer-e2e-room: viewer-install ## the room box-corner check on a bundle: make viewer-e2e-room BUNDLE=<dir>
	@test -n "$(BUNDLE)" || { echo "usage: make viewer-e2e-room BUNDLE=<bundle dir>"; exit 2; }
	mkdir -p viewer/.e2e
	D=$$(mktemp -d "$(CURDIR)/viewer/.e2e/room-XXXXXX") && \
	cd viewer && W2_E2E_DIR=$$D W2_BUNDLE=$(BUNDLE) ./node_modules/.bin/playwright test e2e/corners.spec.ts

viewer-e2e-clean:        ## remove the viewer's browser-run folders
	rm -rf viewer/.e2e
