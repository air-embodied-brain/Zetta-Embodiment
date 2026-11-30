from pathlib import Path
import json,os,shutil,subprocess
O=Path('/opt/zetta-rsr')
def write(p,s):
 p=O/p;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf8')
reg={
 'pen':{'runtime':'controllers/agent_vla/pen','runner':'run_v3','critic':'policy_final:factory','spec':'configs/arx/stage_learning/pickup_pen_heartbeat_v2.json'},
 'phone':{'runtime':'controllers/agent_vla/phone','runner':'scripts.deployment.run_arx_heartbeat_rollout','critic':'phone_workflow.rules_round_05:factory','spec':'phone_workflow/gateway.json'},
 'earphone':{'runtime':'controllers/agent_vla/earphone','runner':'scripts.deployment.run_arx_heartbeat_rollout','critic':'runtime.rule_v10:factory','spec':'runtime/spec.json'},
 'pick':{'runtime':'controllers/agent_vla/pick','runner':'scripts.deployment.run_arx_heartbeat_rollout','critic':'study.rules_v04:factory','spec':'study/spec.json'},
 'water':{'runtime':'controllers/agent_vla/water/runs/round-03/runtime','runner':'scripts.deployment.run_arx_evolution_rollout','environment':{'POURWATER_V3_PROTOCOL':'production'}}}
write('controllers/registry.json',json.dumps(reg,indent=2)+'\n')
write('tools/relocate.py','''#!/usr/bin/env python3
"""Relocate text/config references after extracting this bundle. Does not touch USDZ or arrays."""
from pathlib import Path
import json
R=Path(__file__).resolve().parents[1]
p=R/'manifest/install-root.json';old=json.loads(p.read_text())['root'];new=str(R)
count=0
for f in R.rglob('*'):
 if not f.is_file() or f.suffix not in {'.py','.sh','.json','.yaml','.yml','.toml','.md','.txt','.xml','.urdf','.usda','.usd'}:continue
 try:s=f.read_text()
 except (UnicodeError,OSError):continue
 if old!=new and old in s:f.write_text(s.replace(old,new));count+=1
p.write_text(json.dumps({'root':new},indent=2)+'\\n')
print('Relocated',count,'files to',new)
''')
write('manifest/install-root.json',json.dumps({'root':str(O)},indent=2)+'\n')
write('tools/env.sh','''#!/usr/bin/env bash
# Source from any directory; keep Isaac and JAX policy interpreters separate.
ZETTA_BUNDLE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export ZETTA_BUNDLE_ROOT
export PYTHONPATH="$ZETTA_BUNDLE_ROOT/code/Agentic-Embodied:$ZETTA_BUNDLE_ROOT/code/rax${PYTHONPATH:+:$PYTHONPATH}"
export PI05_OPENPI_SOURCE="$ZETTA_BUNDLE_ROOT/code/openpi"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
''')
write('requirements-runtime.txt','''numpy<3
scipy
pydantic>=2,<3
fastapi>=0.110
uvicorn>=0.27
httpx>=0.27
msgpack>=1
pyzmq>=26,<28
PyYAML==6.0.2
Pillow
imageio
imageio-ffmpeg
opencv-python-headless
trimesh
mcp>=1.27,<2
pydantic-ai-slim[anthropic,openai]>=2.1
''')
write('SETUP.md','''# Environments and first rollout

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

RAX controllers call the existing `api.runtime.Context` and `services.arx.host`; see `CONTROLLERS.md`. This export does not replace those interfaces with a new motion adapter. RGB-D/VLM-assisted controllers retain their original model/provider dependencies; simulation privileged state is available only where the original controller uses it.
''')
write('tools/start_policy.sh','''#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${PI05_ARX_BUNDLE:?Set checkpoint directory}"
: "${PI05_ARX_PYTHON:?Set policy Python interpreter}"
: "${PI05_TOKENIZER:?Set tokenizer file}"
export PI05_OPENPI_SOURCE="${PI05_OPENPI_SOURCE:-$ROOT/code/openpi}"
exec bash "$ROOT/code/Agentic-Embodied/scripts/deployment/start_pi05_arx_server.sh" "$@"
''')
write('AGENT.md','''# Agent+VLA simulation learning

Work locally in this extracted bundle. No H20 alias, remote broker, private home directory or shared experiment journal is required. Use a fresh isolated workspace under `output/` for each experiment; existing results and fitted rules are reference artifacts, not unseen evaluation data.

Read `code/Agentic-Embodied/.agents/skills/vla-failure-analysis/SKILL.md` as the main workflow. Its inspection, review, adjustment, rollback, takeover and tool references define the learning behavior. Read the task stage graph first. Stages are Contact, Interaction and Release only, with task-specific semantics; transit is not a stage. Pen has Contact–Release. PourWater has Contact–Interaction–Release–Contact.

Inspect all assigned original layouts and write stage tables with one decisive pre-stage sentence and the stage result. Persist hypotheses as risk chains and rules with stage, linked hypotheses, check timing, risk criterion and adjustment/controller behavior. Run five exploration rounds with ten randomized layouts each, paired pure-VLA/rule+VLA reset states and seeds; review and revise after each completed round, then evaluate on original layouts. Do not run all rounds without reviews.

Detections are online. A triggered intervention pauses VLA, executes the original gateway `move_eef`/`set_gripper` interface (a sequence or closed-loop controller may own control), then resumes VLA. Use `arx.zeva` for VLA. Do not insert experiment-side feasibility, wall-clock-window or step-budget motion rejection layers. Preserve the gateway's actual contracts. A controller should hand back or use its fallback on a local exception, not terminate the episode prematurely.

Adjustment refines a risky pre-stage state; rollback physically restores a retryable safe state; takeover executes a stage where VLA is inherently weak. The agent should explore substantive risk-reducing corrections, not only tiny changes. Risk detection requires action. Review timing, general risk coverage, successful execution and cohort-level effects; revise hypotheses and rules accordingly. Keep successful original recordings; merged replays remain disabled.

Use the bundled deterministic rollout/runtime entries documented in SETUP.md and CONTROLLERS.md. Keep checkpoint, physics, calibration, stage exits and scoring fixed across comparisons. Report infrastructure failures separately from task outcomes.
''')
write('.agents/skills/real2sim-construction/SKILL.md','''---
name: real2sim-construction
description: Reconstruct calibrated LIFT manipulation episodes from synchronized real observations and measured robot trajectories, then verify native physical replay.
---

# Real2sim construction

Read the episode manifest, calibrated camera/robot conventions and all three synchronized views before editing. Start from the matching bundled room/robot scene. Reuse validated room, camera and finger geometry; estimate task object geometry and per-episode placement independently.

1. Identify task objects, initial state, grasp/release events and the physical part grasped. Use measured grasp/release poses with a calibrated object-to-gripper offset as constraints; validate position, orientation, scale and occlusion against all three views. Use external renders for ambiguous contact geometry. Do not inherit another episode's object placement without checking it.
2. Use metres, radians and `quaternion_wxyz`; label world, robot-base, EEF, object and camera frames explicitly. Keep a single +0.30 m lift adaptation unless the task-specific validated scene documents a different offset. Do not apply it twice. Preserve the supplied camera calibration and patch provenance; wrist cameras must follow the correct wrist link. Estimate calibration from fixed rack/object evidence rather than an unreliable table edge.
3. Build recognizable meshes with accurate curves, dimensions, materials and textures. Omit irrelevant objects. Use CAD-derived qualified finger colliders: 153/157 pieces are the screening counts; inspect link-local alignment. Legacy 5/7 boxes require repair. Do not add gripper pads. Real close events map to fully closed simulated targets in new reconstruction work. Preserve established task-specific physics until a change is justified.
4. Use the existing initializer and physical replay scripts in `code/astra-real2sim-refinement/scripts/`; `init_pen_scene.py` and `replay_lift_isaac.py` illustrate the two-step path. Read `code/astra-real2sim-refinement/docs/pen_scene_init.md` for pen-specific details; task-specific placement files override the reference layout. Calibrate other objects' grasp offsets from an accepted episode.
5. Replay measured commands with original timestamps. Verify pickup, held stability, intended interaction, release and final support with task scores and three-view/external evidence. Keep physics faults separate from placement faults. Record edits, uncertainty, source IDs, time maps, score and render paths. Export a self-contained scene/reset/configuration and replay sidecars. Do not relabel failures as successes.

Calibration files are under `calibration/`, per-scene calibration directories and `code/Agentic-Embodied/robots/arx/pi05/profiles/`. See SETUP.md for environments. Existing accepted results are reference baselines; create new output directories for changes.
''')
write('CONTROLLERS.md','''# Controller and harness entries

`controllers/registry.json` identifies executable rule+VLA entries for the portable launcher. Each task retains the runtime with which it was collected; do not combine its gateway implementation with another task snapshot.

| Task | Executable rule | Notes |
|---|---|---|
| Pen | `controllers/agent_vla/pen/policy_final.py:factory` | Final v14 Release takeover, matching `run_v3` / `serve_v3`. |
| Phone | `phone_workflow.rules_round_05:factory` | Five-round reviewed controller; matching heartbeat runner. |
| Earphone | `runtime.rule_v10:factory` | Later release exploration retains earlier pregrasp rule; all explored versions and round knowledge are included. Initial five-round selection is separately documented in its knowledge. |
| PickEraser | `study.rules_v04:factory` | Collected R4 rule; other explored versions are retained. |
| Water | `runs/round-03/runtime` with `POURWATER_V3_PROTOCOL=production` | Validated production runtime; pure control protocol is `pure-control`. Batch helper remains under `runs/batch-tools`. |
| WipeWhiteboard | `wipe_workflow/` | Closed-loop stage takeover and qualified variants; native recipe lives in its workflow files. Preserved as source, not silently translated into another controller interface. |

`code/Agentic-Embodied` contains the common tools gateway, Pi0.5 server, characterization, recording and native trial runner. The main skill tree and AGENT.md govern inspection, five exploration rounds with reviews, and deployment. Provider keys must be supplied by the operator at runtime.

`controllers/pure_agent/` contains RAX controllers/collectors and local helpers, including phone, earphone, trash, water and wiping variants where present in the source. `code/rax/services/arx/host.py` is their original tool host; `code/rax/api/runtime.py` is the client Context. Run in a freshly generated RAX task workspace using the bundled harness and robot-interface skills. These controllers expect that host's observation/command API and may use RGB-D localization or an optional configured VLM. They are not plain callbacks to the VLA gateway. No Gemini service or grounding API is supplied by this release.

The included historical batch scripts record original selection/sealing behavior and may require scene/model reconfiguration. Use `tools/rollout.py` for the documented portable single-trial path rather than running an old host-specific collection command unchanged. Controllers, task outcomes and required dependencies remain explicit; presence in the bundle is not a claim that every controller succeeds on every task.
''')
write('README.md','''# Zetta-RSR simulation and agent-interface learning export

A portable source/scene release candidate assembled from the established Isaac Sim LIFT experiments. Original repositories and validated runs are unchanged.

- **Simulation + tools:** `code/Agentic-Embodied/{robots/arx,export,scripts/deployment}`; Pi0.5 server source and OpenPI code included, checkpoint weights excluded.
- **Agentic learning:** `AGENT.md` and `code/Agentic-Embodied/.agents/skills/` (main workflow, tool/rule references, inspection, review, adjustment, rollback, takeover).
- **Controllers:** `controllers/agent_vla/` and `controllers/pure_agent/`; matching runtimes retained. See `CONTROLLERS.md`.
- **Construction:** `.agents/skills/real2sim-construction/SKILL.md`, `calibration/`, and reconstruction scripts.
- **Scenes/episodes:** `scenes/` for native rollout contracts; `reconstructed_episodes/` for additional reconstructed task layouts and replay sidecars. `manifest/scenes.json` is the inventory.

Start with **SETUP.md**, then `tools/rollout.py --help`. `VALIDATION.md` reports what was actually checked. `manifest/` contains source/selection provenance, asset closure, environment packages and hashes. Scenes and controller snapshots retain their scientific configuration; portability edits only rebase paths and provide launch glue.

This is a local release bundle, not a published repository. See `LICENSE_STATUS.md` and `THIRD_PARTY_NOTICES.md` before public distribution. NVIDIA Isaac binaries, VLA weights/tokenizer, caches, personal credentials and real-robot source recordings are not included.
''')
write('LICENSE_STATUS.md','''# Distribution status

No blanket license was invented for this combined export. The source repositories did not provide a root LICENSE file although their metadata refers to one. Original copyright notices and third-party notices are preserved. OpenPI includes its upstream LICENSE and LICENSE_GEMMA.txt. Isaac Sim is an external NVIDIA dependency. Robot CAD, room/object textures and reconstructed meshes retain their source provenance and must be assigned appropriate redistribution terms by the owners before public publication. This assembled bundle is a release candidate; it is not a claim that all assets already carry an OSI-approved license.
''')
notices=[]
for p in [O/'code/Agentic-Embodied/THIRD_PARTY_NOTICES.md',O/'code/astra-real2sim-refinement/third_party_notices.md']:
 if p.exists():notices.append(p.read_text())
write('THIRD_PARTY_NOTICES.md','\n\n'.join(notices))
for key,exe in [('isaac','/home/user/miniconda3/envs/zetta-isaacsim/bin/python'),('policy','/opt/external/Agentic-Embodied/.pi05-venv/bin/python')]:
 p=subprocess.run([exe,'-m','pip','list','--format=json'],capture_output=True,text=True)
 if p.returncode==0:write('manifest/environment-'+key+'.json',p.stdout)
# The historical runtime used a default private checkpoint. Require an explicit public input instead.
p=O/'code/Agentic-Embodied/scripts/deployment/start_pi05_arx_server.sh';s=p.read_text();s=s.replace('BUNDLE="${PI05_ARX_BUNDLE:-/opt/external/pi05-lift-rtc-v2-7000}"',': "${PI05_ARX_BUNDLE:?Set checkpoint directory}"\nBUNDLE="$PI05_ARX_BUNDLE"');p.write_text(s)
# Match custom v3 runner as a module, not a shell path.
write('manifest/packaging-notes.json',json.dumps({'weights_included':False,'real_recordings_included':False,'originals_modified':False,'source_runtime_variants_preserved':True},indent=2)+'\n')
print('DOCUMENTATION_AND_LAUNCHERS_READY',flush=True)
