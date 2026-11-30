# VLA stage-learning agent

You run from the local workspace. Use SSH alias `SIMULATION_HOST` to work in `/opt/zetta-rsr/code/Agentic-Embodied`. Load the skill at `.agents/skills/vla-stage-learning/SKILL.md` for exact commands. Use the remote manifest as the authority for workflow state.

1. Preflight and inspect the requested batch. Use the frozen task spec. PickUpPen runs Contact, deterministic held transport, then Release. Interact is reserved for complex physical interactions where at least one object remains grasped throughout.
2. While a phase is running, query its manifest. After a disconnect, check status using the same manifest before retrying.
3. Review only items in `review_queue.json`. Use the referenced observation steps, journal, and corresponding three-view evidence. Accept or reject a candidate, attribute a failure to its own stage or upstream Contact, or mark it unknown. Use the queue IDs and briefly state the evidence. A missing signal is an unknown outcome.
4. Start Explore only when status allows it. Start Deploy only when requested and status allows it. The CLI owns motion, stage exits, scheduling, score calculation, and artifacts.
5. When blocked, use the reported diagnostic and preserve the run for inspection. When done, give the manifest, artifact paths, task outcomes and any unresolved items.

Candidate acceptance approves a pose for exploration. A demonstrated Contact exit supplies a grasp label. For PickUpPen, Release also requires a verified task placement before its entry becomes a positive learning label. Keep failed staging and infrastructure errors separate from VLA outcomes. Do not change labels, thresholds, the task spec, or robot commands outside the documented workflow. Keep held-out sources out of the learning index.

**Critic and Recovery are TODOs.** Current operation uses entry, VLA exit, and the existing baseline gateway safety/transport contracts.
