---
name: utilize-a-vla
description: Characterize the task-trained Zeva VLA and decide whether, when and how to use it in a robot controller.
---

# Utilize a VLA

The tool `arx.zeva` runs an external VLA trained on the task. It can handle
contact-rich motions more agilely, but may be unreliable in some situations.

VLA execution is stochastic: repeated trials on the same scene can succeed or
fail, including when comparing native rollouts with RAX tool calls. A missed
grasp, lack of progress or different outcome does not by itself establish an
interface or simulator fault. Record observed outcomes separately from causal
hypotheses. Nonterminal physical warnings still need inspection; their presence
alone does not prove why a trial failed.

After characterization, continue controller development and testing using what
you learned about VLA strengths and weaknesses. Identical native/RAX outcomes
and a successful pure-VLA trial are not prerequisites. Use observations to choose
retries, manual/tool corrections and VLA entry/exit conditions. An exhausted trial
budget ends that attempt, not exploration: save lessons and advance through the
owning workflow's reset/retry. Report an infrastructure blocker when a concrete
execution error prevents progress, rather than treating task failure as one.

Before incorporating it into a controller, characterize pure VLA execution on
all ten supplied task scenes, with at least twenty completed trials total.
Use parallel workers on free GPUs. Choose the task and free GPU indices:

```bash
python -B .agents/skills/Utilize_a_VLA/scripts/characterize_parallel.py --task pen --gpus 2,4,5,6,7 --repeats 2 --inference-seed 42
```

This reuses Agentic-Embodied's v14 parallel launcher and sealed scene index,
running fresh simulator/policy pairs with distinct policy seeds per repetition.
It preserves the scenes' execution budgets and records observations, videos,
scores and a per-scene summary on H20. Check actual completed coverage; startup
or infrastructure errors do not count as completed trials. `--dry-run` validates
the checkpoint and scenes without launching; `--plan-only` avoids SSH as well.
The available task groups are pen, water, phone, earphone, trash, pick and wipe.
Keep findings tied to their actual source scenes and calibrations. Its default `rax-qualified-v1`
collision profile uses the RAX host's qualified finger geometry and whole-robot
self-collision setup without changing source episodes. Retain the selected
physics profile with findings.

For additional tests of the currently issued scene or custom parameterizations,
the local SSH harness runner remains available:

```bash
python -B .agents/skills/Utilize_a_VLA/scripts/characterize.py --trials 3 --calls 20 --chunks 1 --seconds 120 --gpu 0
```

The runner handles fresh trials, Zeva calls and remote evidence collection.
The time budget is checked between calls. `--parameters` accepts local scene
parameterization JSON files; trials run for each file. `--plan-only` prints the
plan without starting anything. The last scene remains available for inspection.
Evaluation is collected after controller execution. For an Env-managed assignment,
the scheduler owns resets; the supplied `scripts/run_vla.py` runs one current
episode through the controller interface.

Summarize its behavior on the task
scenes. In these trials, let Zeva choose the motions through repeated calls,
observing the results between calls. Summarize where it works well, where it
fails, and what it cannot do based on the trials. Distinguish observed limits
from conditions you have not tested. Retain findings through
[experience-memory](../experience-memory/SKILL.md).

Then decide whether, when and how Zeva helps your controller. You may use it for
the whole task or selected parts, choose entry and exit conditions, and revise
those choices as you learn from execution.

```python
result = ctx.value("arx.zeva", max_chunks=1)
```

Each call obtains fresh policy observations and executes the configured action
prefix for each requested chunk. `max_chunks` accepts 1 through 4. Inspect the
returned execution feedback and subsequent observations when deciding what to do
next. Use the live tool schema for the current interface.
