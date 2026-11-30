# 3D Modeling Agent

A local Python scheduler for robot-scene reconstruction with Codex CLI and
Blender, with optional video comparison and MuJoCo evaluation tools.

[中文说明](readme.zh-cn.md) | [Configuration](docs/configuration.md) |
[Input/output contract](docs/data-contract.md) | [MuJoCo](docs/mujoco.md)

The scheduler runs an ordered task queue, keeps a workspace and checkpoint for
each task, enforces an attempt budget and validates returned artifacts. Codex
does the modeling work using the tools installed on the execution machine.
The project has no service, database or embedded API credential requirement.

## Install and Try Offline

Python 3.11 or newer is required. From a cloned or extracted repository:

```bash
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS, or
`.venv\Scripts\Activate.ps1` in PowerShell. Then:

```bash
python -m pip install -e ".[dev]"
modeling-agent doctor --config configs/demo.json
modeling-agent run --config configs/demo.json
modeling-agent status --config configs/demo.json
modeling-agent run --config configs/demo.json
python -m pytest -q
```

The five mock tasks produce explicitly labeled text receipts. The second run
skips accepted tasks. This path requires no Codex login, Blender, dataset or GPU
and does not create real scenes or physics results.

## Run Real Modeling Tasks

The repository includes [one real PickUpTestTube episode](data/PickUpTestTube/readme.md)
under `data/`: three 10-second videos and 300 recorded state/action rows,
approximately 7.4 MB in total. Check the sample without a model request:

```bash
python -m pip install -e ".[sample]"
python scripts/verify_sample_data.py
modeling-agent run --config configs/pickup.example.json --dry-run
```

`configs/pickup.example.json` runs only this episode. Supply Blender and the
matching X5A URDF/meshes as described in the sample README before a real run.

Install [Codex CLI](https://developers.openai.com/codex/cli/) and Blender, and
make `codex` and `blender` available on PATH. Configure and authenticate Codex
on that machine using its normal setup. Model/provider selection and relay
credentials remain in your own Codex environment; this repository does not
ship or rewrite them. The CLI interface was exercised with version 0.145.0.

Place your own inputs under `data/` or another local directory. Copy
`configs/arx.example.json` to `configs/tasks.local.json`, edit the ordered
task list and input paths, and describe the Blender executable, robot assets
and dataset format in `shared_context`. Then:

```bash
modeling-agent doctor --config configs/tasks.local.json
modeling-agent run --config configs/tasks.local.json --dry-run
modeling-agent run --config configs/tasks.local.json
modeling-agent status --config configs/tasks.local.json
modeling-agent stop --config configs/tasks.local.json
```

Paths in JSON are relative to that JSON file. `run_root` and input directories
must be separate. The default sandbox is `workspace-write`; execution is
noninteractive. Input access, installed tools and network availability remain
subject to the local Codex sandbox. `doctor` checks configuration, executable
discovery and authentication readiness, not actual model connectivity.

For a small real CLI check before modeling, use `configs/smoke.example.json`.
It makes one model invocation to create/read a text receipt, uses your configured
provider and may incur model usage charges. It is not part of the offline tests.

Default budget: **three attempts per task including the first, interrupted
attempts and crashed attempts**. Restarting never adds budget. Failed or blocked
tasks are skipped on ordinary resume. Only explicitly running
`run --config ... --retry-failed` grants another configured budget to failed or
blocked tasks. Completed tasks remain skipped; existing logs are preserved.

## Optional Tools

```bash
python -m pip install -e ".[media]"
modeling-agent-stitch --source-artifacts runs/example/tasks/Task/workspace/artifacts --output comparisons/Task.mp4
python -m pip install -e ".[mujoco]"
python scripts/migrate_mujoco.py --config configs/migration.example.json --dry-run
```

Edit migration paths before executing it. Scene/motion replay and rigid-body
simulation are separate modes. The rigid adapters currently support the five
documented task schemas; they are **not a general blend-to-physics converter**.
Apart from the selected real input episode, full datasets, Blender scenes,
URDF/STL assets, generated video results and simulation caches are not included.
See [the migration guide](docs/mujoco.md).

Each queue is serial. Independent configurations with distinct run roots can
run concurrently, including on separate SSH machines. There is no distributed
worker pool, automatic SSH provisioning or automatic credential forwarding.
See [remote operation](docs/operations.md).

## Acceptance and Limits

A task succeeds only when its executor exits normally, the structured result
passes validation, required nonempty artifacts exist, reported checks pass,
and any configured independent validator exits successfully. Artifact hashes
are recorded. Model-reported checks alone do not prove visual or physical
correctness. The offline demo, replay migration and rigid physics each report
their actual scope separately.

The rigid examples use contact-driven free props and finite-force joint motors,
but omit fluid dynamics and robot upper-arm/self collision. Existing parameter
estimates and reconstruction errors remain limitations. Tests of the scheduler
are not certification of any reconstructed experiment.

## Repository

```text
modeling_agent/   scheduler, CLI, process lifecycle, validation, prompts
configs/          portable examples only
examples/         mock input and smoke prompt
data/             one real PickUpTestTube episode and provenance
scripts/          Blender export, MuJoCo replay/physics, media and release tools
tests/            scheduler, subprocess, migration and media regressions
docs/             contracts, operation, migration and verification
.github/          CI, issue and pull-request templates
```

Generated runs, local settings, auth files, other datasets and media are ignored
by Git. The source release builder checks tracked files and pins the reviewed
sample binaries by SHA256 before producing a ZIP.
See [contributing.md](contributing.md) for development and packaging.

No open-source license has been selected for this delivery. Do not infer an
open-source permission grant from repository visibility. Third-party libraries
and externally supplied assets retain their own licenses. Architectural
references are listed in [third_party_notices.md](third_party_notices.md).
