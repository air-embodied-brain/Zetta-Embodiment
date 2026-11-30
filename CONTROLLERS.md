# Controller and harness entries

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
