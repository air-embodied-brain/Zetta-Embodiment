# Zetta-RSR: Scaling VLA Post-Training with Interface-Guided Real–Sim–Real Data Collection

<video src="media/demo.mp4" controls width="100%"></video>

[Watch the demo](media/demo.mp4)

Zetta-RSR, built on the Zetta evolution framework, enables automatic collection of out-of-distribution manipulation data in both simulation and real world for embodied self-evolution through an Agent-VLA interface.

<video src="media/method.mp4" controls width="100%"></video>

[Watch the method video](media/method.mp4)

## Quickstart

### Install

Use Linux with an NVIDIA GPU, **Isaac Sim 5.1**, and `uv`. Keep Isaac Sim and Pi0.5 in separate Python environments. Supply a compatible Pi0.5 checkpoint and its tokenizer; weights are not included.

From the bundle root:

```bash
python3 tools/relocate.py
source tools/env.sh

export ARX_ISAAC_PYTHON=/path/to/isaac/python.sh
"$ARX_ISAAC_PYTHON" -m pip install -r requirements-runtime.txt

export PI05_ARX_BUNDLE=/path/to/pi05-checkpoint
export PI05_TOKENIZER=/path/to/paligemma_tokenizer.model
export PI05_ENV_DIR="$PWD/.pi05-venv"
bash code/Agentic-Embodied/scripts/deployment/setup_pi05_arx_env.sh
export PI05_ARX_PYTHON="$PI05_ENV_DIR/bin/python"
```

For environment details and vendor dependency constraints, see [SETUP.md](SETUP.md).

### Run a controller

Start the policy server:

```bash
HOST=127.0.0.1 PORT=15594 bash tools/start_policy.sh
```

In another terminal with the same environment, run the final Pen controller:

```bash
python3 tools/rollout.py \
  --task pen --mode rule-vla --gpu 0 --policy-port 15594 \
  --output output/pen-rule
```

Use `--mode pure-vla` for the baseline. Use a new output directory for each run. Available rule+VLA tasks are `pen`, `water`, `phone`, `earphone`, `pick`, and `wipe`; the last two mean PickEraser and WipeWhiteboard. `--episode ID` chooses a layout, and `--dry-run` prints the launch plan.

[Scene inventory](manifest/scenes.json) · [Controller entries](CONTROLLERS.md) · [Validation results](manifest/code-validation.json)

## Simulation construction

A simulated scene can be constructed from three-view rgb observations and robot states of a real ARX Lift execution episode. Fit task-object geometry and placement against synchronized front and wrist views. Use measured grasp/release poses as placement constraints, then replay robot commands with their original timestamps. Check appearance and physical behavior in all three views before exporting the initial scene and reset configuration.

Read the [short construction guide](code/astra-real2sim-refinement/readme.md) or load the [construction skill](.agents/skills/real2sim-construction/SKILL.md). Calibration is under `calibration/` and each scene’s calibration directory. Real source recordings must be supplied separately.

## Learning entrypoints

### Fine-tune Pi0.5

Use the [training guide](training/pi05/README.md) to prepare ARX LIFT LeRobot v3 datasets and fully fine-tune the official `pi05_base` checkpoint with the bundled OpenPI JAX trainer. It exports EMA parameters, LIFT normalization statistics, and model metadata for the policy server.

The [ARX LIFT deployment guide](deployment/arx_lift/README.md) covers exporting the trained checkpoint, installing it on the robot's NUC, previewing live predictions, and running through the existing real-robot supervisor.

### Agent + VLA

Give a fresh agent the bundle-root [AGENT.md](AGENT.md). Its main entrypoint is the [Agent+VLA workflow skill](code/Agentic-Embodied/.agents/skills/vla-failure-analysis/SKILL.md), which links inspection, review, adjustment, rollback, takeover, and tool references.

A starting instruction:

> Read AGENT.md and the main workflow skill. Use the Pen initial scenes and my configured Pi0.5 checkpoint. Create a fresh experiment workspace. Inspect the original episodes, then complete five exploration rounds with ten randomized layouts per round. Review each round and revise the hypotheses and rules before continuing. Finally evaluate the selected rules on the original layouts. Use online detection and the native gateway for interventions.

The agent develops the rules; deterministic code runs rollouts and executes interventions. Hypotheses, rules, stage tables, and reviews stay in the experiment workspace. Existing controllers are under `controllers/agent_vla/`.

### Pure Agent (RAX)

Start the existing RAX simulation host with a scene. This example uses the Pen scene; choose a unique session name:

```bash
BUNDLE="$PWD"
cd code/rax
"$ARX_ISAAC_PYTHON" -m services.arx.host start \
  --name pen-explore \
  --episode "$BUNDLE/scenes/pen/pen--episode043" \
  --export-path "$BUNDLE/code/Agentic-Embodied/export" \
  --host-python "$ARX_ISAAC_PYTHON" \
  --agent-python "$PI05_ARX_PYTHON" \
  --mode manual --gpu 0
```

Use the returned session’s agent workspace. Tell the agent to read its generated `AGENTS.md`, check robot status, explore the task through the tools, and write a closed-loop controller. Follow the generated robot-interface and autonomous-control skills. Pure Agent uses its own controller rather than a VLA; no `--zeva-config` is supplied here.

Existing RAX controllers are under `controllers/pure_agent/`. The [autonomous-control skill](code/rax/agent_skills/task/autonomous-control/SKILL.md) describes controller development, and [learn-from-demo](code/rax/agent_skills/task/learn_from_demo/SKILL.md) covers demonstration-guided learning. Model credentials and optional visual-grounding providers are configured separately.

---

[Setup](SETUP.md) · [Validation](manifest/code-validation.json) · [License status](LICENSE_STATUS.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
