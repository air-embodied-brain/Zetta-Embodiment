# Environments and first rollout

Linux + NVIDIA GPU is required for Isaac rendering/physics. The source host used Isaac Sim 5.1.0. Install Isaac Sim through NVIDIA's supported installation/container; its binaries, driver, CUDA stack and accepted terms are not redistributed. Do not install the standalone `usd-core` wheel into the Isaac interpreter: Kit supplies its matching USD build.

1. Extract the archive and run `python3 tools/relocate.py`. Source `tools/env.sh`.
2. Set `ARX_ISAAC_PYTHON` to an Isaac-supported Python launcher. Install `requirements-runtime.txt` into that environment. Keep its vendor-pinned packages compatible; `manifest/environment-*.json` records source versions.
3. Use `code/openpi/pyproject.toml` and `uv.lock` in a separate Python 3.11 policy environment. `PI05_ARX_PYTHON` selects it. Install `pyzmq>=26,<28` and `msgpack>=1,<2` there. Follow the supplied OpenPI README for JAX/CUDA installation.
4. Supply a compatible Pi0.5 checkpoint via `PI05_ARX_BUNDLE` and its tokenizer via `PI05_TOKENIZER`. Weights, optimizer state, authentication, model caches and real recordings are excluded. A checkpoint needs `params/_METADATA` and `assets/lift/norm_stats.json`; use its own normalization. `PI05_OPENPI_SOURCE` points to the supplied OpenPI code.

```bash
python3 tools/relocate.py
source tools/env.sh
export ARX_ISAAC_PYTHON=/path/to/isaac/python.sh
export PI05_ARX_PYTHON=/path/to/pi05-env/bin/python
export PI05_ARX_BUNDLE=/path/to/pi05-checkpoint
export PI05_TOKENIZER=/path/to/paligemma_tokenizer.model
HOST=127.0.0.1 PORT=15594 bash tools/start_policy.sh
# A second terminal, same environment:
python3 tools/rollout.py --task pen --mode pure-vla --policy-port 15594 --gpu 0 --output output/pen-pure
python3 tools/rollout.py --task pen --mode rule-vla --policy-port 15594 --gpu 0 --output output/pen-rule
```

The public launcher calls the original runner and gateway directly; it adds no motion adapter or intervention gate. `--dry-run` prints the resolved command, scene, limits and controller without executing. Supply `--episode` to select a layout, `--seed` to set reset/inference seeds. Each concurrent simulation needs distinct output and gateway port; start a policy server per worker when collecting independently. The launcher connects to a server you started and does not kill existing servers.

Use `manifest/scenes.json` for scene coverage. `scenes/` contains converted rollout-ready layouts. `reconstructed_episodes/` contains reconstruction inputs and replay command/cache sidecars; these are not automatically interchangeable with native rollout contracts. Selected chair replays are reconstruction bundles. Check `manifest/usd-dependencies.json` and `VALIDATION.md` before running.

Use the native launcher for Water. The optional `export/ManipulationSession` collision-ownership overlay is not compatible with the older Water link naming; see VALIDATION.md.

RAX controllers call the existing `api.runtime.Context` and `services.arx.host`; see `CONTROLLERS.md`. This export does not replace those interfaces with a new motion adapter. RGB-D/VLM-assisted controllers retain their original model/provider dependencies; simulation privileged state is available only where the original controller uses it.

## Lightweight USD representation

Each episode uses a tiny editable binary `scene.usd` root with a relative sublayer reference to `scene.usdz`. Keep both files together. Geometry/material dependencies stay in the USDZ; parameterization and overrides are authored on the root USD. No giant flattened copy is needed. Standard Isaac Sim/OpenUSD can open scene.usd directly.

## Initial-scenes-only distribution

Replay command arrays, trajectory caches and replay sidecar directories have been removed at the user request. Initial scene, robot reset, particle-fluid reset, ink initialization and mesh arrays remain. Historical source/provenance manifests may name excluded replay inputs; they are not part of this distribution. See manifest/replay-removal.json.
