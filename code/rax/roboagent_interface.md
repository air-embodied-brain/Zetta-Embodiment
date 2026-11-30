Normal Task interface

1. TASK.md

Pick up the pen and place it on the rack. Release it so it remains supported by the
rack, then move the gripper clear.

Use the demonstrations supplied in EXPLORATION_MODE.md to learn the pickup,
transfer, placement and release strategy. Follow the full demo-mode exploration
workflow: inspect the demonstrations, preserve the evidence-to-code plan, write an
observation-driven controller and validate/refine it on fresh trials. A successful
manual episode is not required before writing code.

Verify completion with fresh visual evidence and the configured
pen_rack_progress_v1 evaluator. Preserve its raw output and distinguish partial
progress, assisted completion and unattended controller success. Keep all
conditions required by the evaluator; similarity to the demonstration alone does
not establish task success.

2. parameterization.json

{
  "schema_version": "rax.task_issue.v1",
  "source_episode": "/opt/zetta-rsr/code/Agentic-Embodied/runs/pi05_aligned_pen_room_test1/episode_000000",
  "objects": {},
  "robot_state": {}
}

Start simulation from parameterization, issue the task to agent with "prompt Complete the task in TASK.md. Read AGENTS.md and follow its full exploration workflow." in the first turn, or "continue verify and refine on the new parameterization" in later turns.

Reset Task Interface

1. Last_end_scene.

Simulation scene stored by the last RoboAgent turn
A fresh isaacsim Env for the reset task should resume from the state

2. TASK.md

Reset the task scene. Reset to following poses:
Object 1: [...,...]
Object 2: [...,...]
...
Robot: [...,...]

3. Success Evaluator
The success criterion for the reset task (check the position alignment with the goal of each object)

Start new simulation with resumed scene state and Reset success evaluator, issue the task to agent with "prompt Complete the task in TASK.md. Read AGENTS.md and follow its full exploration workflow." in the first turn, or "continue verify and refine on the new parameterization" in later turns.


Env Agent provide:
next reset parameters

Start entry deal with: 
1. Distribute the parameters to parameterization.json, TASK.md, and success Evaluator
2. Start two Robo Agents with each one's task

Need to implement:
1. Save end simulation state before a Robo Agent exits
2. Success Evaluator for evaluate:
evaluate relevent object placements for each task-specific object within an error threshold
3. Startup mechanism for the reset Robo Agent

## Implemented data4/local entry points

See [Robo work interface](docs/arx/ROBO_WORK_INTERFACE.md) for `start-normal`, `resume-normal`, `start-reset`, `resume-reset`, `finish`, and `status`. Implementation: `services.arx.work`; local SSH entry: `harness/robo_work.py` in the Rax client project. Env owns two persistent reasoning sessions and dispatches returned prompts; no model session runs on H20. Fluid reset is out of scope.
