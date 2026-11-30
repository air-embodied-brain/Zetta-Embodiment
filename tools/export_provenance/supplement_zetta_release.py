from pathlib import Path
import os,shutil,json,hashlib,re
O=Path('/opt/zetta-rsr');R=Path('/opt/external/rax/artifacts')
for cur,ds,fs in os.walk(R):
 depth=len(Path(cur).relative_to(R).parts)
 ds[:]=[x for x in ds if depth<4 and x not in ['frames','rgb','depth','cameras','rollouts','runtime','home','__pycache__','lerobot','export','logs'] and not x.startswith('.')]
 for n in fs:
  if not n.endswith('.py'):continue
  p=Path(cur)/n;d=O/'controllers/pure_agent/source'/p.relative_to(R);d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,d)
# Copy the combined room as a standalone scene and preserve its rerender guide.
src=Path('/opt/external/Agentic-Embodied/runs/complete-six-task-room-20261126/rerender')
dst=O/'scenes/complete_room';dst.mkdir(exist_ok=True)
for n in ['scene.usdz','RERENDER_GUIDE.md']:
 if (src/n).is_file():shutil.copy2(src/n,dst/n)
# Preserve original main tools reference as historical documentation, replace stale host status.
p=O/'code/Agentic-Embodied/.agents/skills/vla-failure-analysis/references/tools.md'
h=O/'docs/history';h.mkdir(parents=True,exist_ok=True);shutil.copy2(p,h/'tools-before-export.md')
p.write_text('''# Tools, observations and controller ownership

Run locally from the selected runtime snapshot in controllers/registry.json. SETUP.md and tools/rollout.py resolve the native runner. Do not use a local-to-H20 SSH wrapper. The code/Agentic-Embodied copy is the common baseline; controller snapshots carry their matching live intervention implementations.

## Querying evidence

Use `python -m scripts.characterization.probe_vla_journal inventory JOURNAL` and `trace JOURNAL --start N --end M --signal /geometry/task_objects --signal /intent/target --signal /evaluation/measured_state`. Inventory before choosing fields. The journal records committed observations, measured poses, intended policy targets, contacts, task geometry, control ownership, actions and receipts. Availability differs by the task snapshot; inspect its recorded schema. Use source observation IDs and simulation time to align states to video.

## Online intervention

Detection executes online at committed observations, before the next VLA action is committed. A triggered critic pauses VLA, invalidates its queued prediction as implemented by the native runner, owns control while its controller issues motion tools, and hands back for fresh VLA inference. Do not replace this with offline detection.

The execution interfaces are `arx.move_eef`, `arx.set_gripper` and `arx.zeva`. Read-only observations/state queries and episode lifecycle operations are separate. Use the native tool's supported arguments and coordinate semantics; world, robot-base and tool frames are not interchangeable. Relative motion targets resolve from the current EEF using the selected runtime's measured/command conventions. Preserve the original controller convention rather than silently changing it during export.

For v3, the critic may return an object with `next(commit, observation, receipt=None)`. It emits `phase: action` plus the tool name, arguments and reason, then reads the committed result/receipt to choose another tool or complete. `phase: complete` ends controller ownership. A local `phase: failed` hands control back according to the runner; controller exceptions must use the implemented fallback/handback instead of ending the episode prematurely. See `controllers/agent_vla/pen/policy_final.py` and its matching `robots/arx/gateway/heartbeat.py` for the exact executable contract. Water retains its own production runner protocol; do not transplant it into an incompatible gateway.

Adjustment improves the pre-stage state and returns control. Rollback performs physical return/retry motions; it does not restore a simulator snapshot to hide failed physical behavior. Takeover uses a sequence or closed-loop script to complete a stage and then returns control. Detection must lead to action when risk is present. Do not add extra time-window, available-step, step-size or experiment-side feasibility rejection checks.

Record trigger, intervention type, requested and completed tool actions, verification, handback, stage result and final task score. Keep original successful recordings; merged replay is disabled. Every exploration round requires a fresh review before the next round.
''')
p=O/'code/Agentic-Embodied/.agents/skills/vla-failure-analysis/SKILL.md';s=p.read_text();s=s.replace('Record unsupported interventions as offline proposals. Count only executed interventions when evaluating benefit or qualifying takeover.','Detections and interventions run online through the selected native runtime. Count executed interventions when evaluating benefit or qualifying takeover.');p.write_text(s)
# Portable top-level instructions take priority over legacy SSH runbooks retained as provenance.
p=O/'code/Agentic-Embodied/docs/agent/AGENT.md';p.write_text('# Local bundle entry\n\nRead the bundle-root AGENT.md and SETUP.md. Use the main vla-failure-analysis skill and selected task runtime; no SSH alias is required. Historical v1/v2 documentation is retained for provenance, not as the current workflow.\n')
print('ADDITIONAL_CONTROLLERS_AND_PORTABLE_SKILLS_READY')
