# Runbook — browser viewer (build, export, serve, bench)

- **Status:** S5-A10 measured on the owner’s reference device (ADR-051)
- **Last updated:** 2026-12-15 (video review from T4)
- **Related:** `docs/specs/S5-browser-viewer.md`, `docs/01-architecture.md` §10, `docs/results/viewer.md`, `Makefile`

All commands run from the repo root. The viewer is served from `127.0.0.1` only. The default paths of
`world2 viewer` (`export --out`, `serve --scene`, `bench-record --out`, `results --json/--out`, `schema --out`) are
under the repository root wherever the command runs; a path you pass is taken as given.

For a quick visual check on a busy machine, [download a rendered clip and its matching proxy](kaggle-run.md#review-a-completed-run-on-a-busy-mac)
from the completed private T4 run. The clips can play without Chrome. Reserve the full bundle for
interactive work and the benchmark.

## 1. Set up and build

Node >= 22.12 is needed for the viewer (not for `make check`).

```sh
make viewer-install                  # npm ci in viewer/
(cd viewer && npx playwright install chromium)
make viewer-check                    # biome, tsc, node tests
make viewer-build                    # viewer/dist
make viewer-e2e                      # Playwright smoke, edit round trip and world toggle on SwiftShader
                                     # (synthetic bundles: bundle on 4173, two-world bundle-pair on 4174)
```

The edit schema the viewer validates against is generated from the Python `EditFile` model and
committed; regenerate it after a change to `world2.proxy.edit` (a CPU test fails until you do):

```sh
uv run world2 viewer schema --out viewer/src/generated/edits.schema.json
```

## 2. Export a bundle

SimRoom (synthetic, no real data):

```sh
uv run world2 viewer synth-workspace --out out/s5/sim-ws
uv run world2 viewer export --scene simroom --workspace out/s5/sim-ws --out out/viewer/simroom
```

Room (real scene; inputs pulled beforehand under `out/s5/room-inputs/`):

```sh
R=out/s5/room-inputs
export WORLD2_INPUT_ROOTS=$R/proxy-v2/artifacts:$R/name_objects-v3/artifacts:$R/rollouts-v6-v2/artifacts
mkdir -p out/s5/room-ws
uv run world2 viewer export --scene mipnerf360_room --workspace out/s5/room-ws --out out/viewer/mipnerf360_room
```

Edited world (the after world of a `world2 edit` output, with its own drive clip only):
`uv run world2 viewer export --scene simroom --workspace out/s5/sim-ws --edit NAME` (default
`--out out/viewer/<scene>-edit-<NAME>`).

Both worlds of an edit (the toggle): add `--with-before` (with `--rollouts N` for the first N proxy rollouts in
the before world besides its drive clip). The before world goes under `before/`; the page opens the after world
and shows a Before / After toggle that keeps the camera and, on a drive clip, the frame. `--with-before` without
`--edit` exits 2; a proxy program whose hash differs from the edit's `program_before.json` is refused.

```sh
uv run world2 viewer export --scene simroom --workspace out/s5/sim-ws --edit NAME --with-before
```

Add `--data-only` to leave the built viewer out, `--no-media` to leave out `media/` (rollout clips and edit
drive clips). A track with media shows its clip beside the replay, frame-stepped and never played; a browser
that cannot decode H.264 MP4 shows a note instead. A bundle
carries the place: it is not hosted, not committed, not shared and not uploaded (ADR-025, ADR-026).
`out/` is outside git.

Round trip (S5-A8, `viewer/e2e/roundtrip.spec.ts`, part of `make viewer-e2e`): the spec drags SimRoom's bin
(object 6) on the page, types a yaw, downloads the edit file, runs `world2 edit` on it (CPU, reduced sizes, 180 s
limit) and checks `program_after.json` against the previewed pose (1 mm, 0.1 degree), then runs
`world2 viewer export --edit` and checks the one `edit-<name>-drive-after` track. A failing command's stdout and
stderr are in the failure message (for example `drive_no_route`).

Loading an edit file: on a bundle with editing enabled, *Load an edit file* reads a `world2.edits/1` file. It is
refused when it fails the schema or was made for another scene or program (both hashes are in the message). Its
moves become a preview of pending moves; every operation the page cannot show (remove, duplicate, add, set, a
height change, a tilt, …) is listed as "not previewed here", and Export is blocked while such an operation is loaded, until *Clear loaded file*
drops the preview.
To see such operations, run `world2 edit` on the file and export with `--edit NAME [--with-before]`.

Toggle (`viewer/e2e/toggle.spec.ts`, part of `make viewer-e2e`): the target builds `ws-pair`, runs the fixture
edit `tests/fixtures/viewer_edit_site.json` (CPU, reduced sizes), exports `--edit viewer-site --with-before` to
`bundle-pair`, serves it on port 4174, toggles worlds on a drive clip and checks the hash, track and frame.

Room smoke (S5-A9): `make viewer-e2e-room BUNDLE=out/viewer/mipnerf360_room`.

## 3. Serve

```sh
uv run world2 viewer serve --dir out/viewer/mipnerf360_room --port 8080
```

Open `http://127.0.0.1:8080/`. Check the corners against a rollout with `world2 viewer corners`
(exit 2 unknown rollout, exit 1 too few frames or a missing bundle file).

## 4. Bench (S5-A10), on the reference device

1. Serve the full bundle (viewer included) as above. Close other heavy applications.
2. Open `http://127.0.0.1:8080/?bench=1` in a normal window. The run lasts 10 s at 1280 x 720 CSS px with
   pixel ratio 1. `bench-<hash>.json` downloads and is shown in the page.
3. Record it:

```sh
uv run world2 viewer bench-record --bench ~/Downloads/bench-<hash>.json --bundle out/viewer/mipnerf360_room
uv run world2 viewer results
```

`bench-record` refuses a `duration_s` other than 10, a bundle hash that does not match the bundle, and a
file that is not JSON or lacks a field, naming the file and the field (exit 2, nothing written).
It merges the machine model, the OS, the sizes and today's date (`recorded`) into
`docs/results/viewer.json`; `results` renders `docs/results/viewer.md`, dated by the newest `recorded`. Never edit either by hand; a test keeps the page equal to its JSON.
The reference device is the owner's Apple M1 Pro MacBookPro18,3 with regular Google Chrome (PRD §11 Q8).
The [room result](../results/viewer.md) meets all three `[estimate]` targets of median ≥ 30 fps,
first frame ≤ 10 s and bundle ≤ 100 MB. Check the WebGL renderer and the full bundle hash on each repeat.

## 5. Node-free check (S5-A11)

`make check` must pass with no Node on the path. Command:

```sh
UVDIR=$(dirname "$(command -v uv)")
for c in node npm npx; do [ -e "$UVDIR/$c" ] && { echo "$c in $UVDIR"; exit 9; }; done
env -i HOME="$HOME" PATH="$UVDIR:/usr/bin:/bin" sh -c '
  for c in node npm npx; do command -v "$c" >/dev/null 2>&1 && { echo "$c present"; exit 9; }; done
  echo "node npm npx absent from PATH=$PATH"; time make check'
```

## 6. Owner items

- Re-benchmark when changing device, renderer or bundle. Keep prior measurements under their own hashes.
- CI does not run `make docs-check`; adding it means editing `.github/` (owner).
- CI runs `make viewer-check` only (no browser e2e, no docs-check), so S5-A7, A8 and A9 rest on local runs
  (`make viewer-e2e`, `make viewer-e2e-room`).
