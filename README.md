# Zetta-RSR: Scaling VLA Post-Training with Interface-Guided Real–Sim–Real Data Collection

[![arXiv](https://img.shields.io/badge/arXiv-2611.41455-b31b1b.svg)](https://arxiv.org/abs/2611.41455)
[![Project Page](https://img.shields.io/badge/Project-Website-2088FF?logo=googlechrome&logoColor=white)](https://air-embodied-brain.github.io/zetta-rsr/)
[![Model](https://img.shields.io/badge/🤗_Hugging_Face-Model-FFD21E)](https://huggingface.co/fredzheng/zetta-rsr-pi05-v14-replay1800)

https://github.com/user-attachments/assets/8d147a62-8ae7-4e4b-b432-2d1154e27469

Zetta-RSR, built on the Zetta evolution framework, enables automatic collection of out-of-distribution manipulation data in both simulation and real world for embodied self-evolution through an Agent-VLA interface.

https://github.com/user-attachments/assets/d7c95775-62a1-4565-a5fd-4261764449ae

## Quickstart

### Install

Use Linux with an NVIDIA GPU, **Isaac Sim 5.1**, and `uv`. Keep Isaac Sim and Pi0.5 in separate Python environments. Use our [v14 replay-finetuned Pi0.5 checkpoint](https://huggingface.co/fredzheng/zetta-rsr-pi05-v14-replay1800), trained for 45,000 steps on 10 real-world indoor tasks and finetuned for 1,800 steps on simulated replays. Download the weights separately and supply the compatible PaliGemma tokenizer.

From the bundle root:

```bash
python3 tools/relocate.py
source tools/env.sh

export ARX_ISAAC_PYTHON=/path/to/isaac/python.sh
"$ARX_ISAAC_PYTHON" -m pip install -r requirements-runtime.txt

# Download the published checkpoint (requires the Hugging Face CLI).
# Install with: python3 -m pip install -U huggingface_hub
hf download fredzheng/zetta-rsr-pi05-v14-replay1800 \
  --local-dir output/pi05-v14-replay1800
export PI05_ARX_BUNDLE="$PWD/output/pi05-v14-replay1800"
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

### Real-robot inference on ARX LIFT

Use an ARX LIFT with the ARX SDK, three RGB cameras, and the existing `chenfu-control.service` and `chenfu-policy.service` running on the robot's NUC. Start with a completed LIFT checkpoint from the [Pi0.5 training guide](training/pi05/README.md). The policy reads head and wrist RGB plus 17 values of robot feedback, and predicts dual-arm end-effector and gripper targets at 20 Hz.

1. **Export and transfer.** On the training machine, package the EMA weights, normalization, and trained task prompts. Transfer the resulting directory to a staging location on the NUC.

   ```bash
   python3 deployment/arx_lift/model_bundle.py export \
     --checkpoint output/pi05-rsr/checkpoints/30000 \
     --output output/pi05-rsr-30000
   rsync -a --partial output/pi05-rsr-30000/ arx-nuc:~/chenfu/transfers/pi05-rsr-30000/
   ```

2. **Install and preview.** From a copy of this repository on the NUC, install the bundle. Open `http://127.0.0.1:8765/policy` on the NUC, load `pi05-rsr-30000`, and choose a trained task. Use **Single prediction preview** to check a prediction with live camera images and feedback before moving the robot.

   ```bash
   python3 deployment/arx_lift/model_bundle.py install \
     --bundle ~/chenfu/transfers/pi05-rsr-30000
   ```

3. **Run on the robot.** Prepare the robot and task area at the console, set the task's initial head and lift pose, and select the execution arm or arms. Confirm locally and click **Start real inference**. The existing NUC supervisor executes the policy through the ARX SDK and handles feedback checks, the control lease, and stopping.

See the [ARX LIFT deployment guide](deployment/arx_lift/README.md) for terminal commands, SSD installation, and optional rollout recording.

## Simulation construction

A simulated scene can be constructed from three-view rgb observations and robot states of a real ARX Lift execution episode. Fit task-object geometry and placement against synchronized front and wrist views. Use measured grasp/release poses as placement constraints, then replay robot commands with their original timestamps. Check appearance and physical behavior in all three views before exporting the initial scene and reset configuration.

Read the [short construction guide](code/astra-real2sim-refinement/readme.md) or load the [construction skill](.agents/skills/real2sim-construction/SKILL.md). Calibration is under `calibration/` and each scene’s calibration directory. Real source recordings must be supplied separately.

## Learning entrypoints

### Fine-tune Pi0.5

Use the [training guide](training/pi05/README.md) to prepare ARX LIFT LeRobot v3 datasets and fully fine-tune the official `pi05_base` checkpoint with the bundled OpenPI JAX trainer. It exports EMA parameters, LIFT normalization statistics, and model metadata for the policy server.

After training, follow the [real-robot inference quickstart](#real-robot-inference-on-arx-lift) to use the checkpoint on the ARX LIFT.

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
