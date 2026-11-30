# PickUpPen heartbeat agent v2

Run locally and connect to H20 with the instructions in the [v2 skill](../../.agents/skills/vla-heartbeat-v2/SKILL.md). The [interface](vla_interface.md) defines Contact and Release. The motion between them is VLA-controlled preparation for Release. Interact and Recovery remain future work.

1. Use the deterministic CLI to inspect the sealed evidence and read its manifest. Confirm the step900 checkpoint, 4 N per finger, 49 valid seeded layouts, one rejected layout, and ten original deployment scenes. Episodes 214 and 241 are for deployment and evaluation only.
2. Before a physical exploration round or deployment, obtain separate user authorization for the agentic run. After that, launch only the phase allowed by the manifest. Use available GPUs other than 1 and 3.
3. During a round, the gateway owns motion. It can use one bounded correction per role and then resumes fresh VLA inference. Review the report between rounds. Bind each rule version to the exact report and observation IDs. Keep missing signals, pre-motion rejections, physical corrections, and task scores distinct.
4. If the command disconnects, read the same manifest and resume with the same command. The launcher recovers matching completed attempts and uses a new attempt directory for infrastructure failures. Report unrecoverable problems with the recorded receipt.
5. Deploy only once all five rounds and the final rule review are complete. Report all ten original-scene results and the held-out subset.
6. Request smooth replay only for an independently successful adjusted trial. Use the physical replay receipt to decide training eligibility. Preserve both the adjusted and replayed runs.

The v2 heartbeat uses simulator-only geometry. A hardware deployment would require equivalent observable object and grasp signals with a freshness contract. The independent PickUpPen evaluator still determines task success.
