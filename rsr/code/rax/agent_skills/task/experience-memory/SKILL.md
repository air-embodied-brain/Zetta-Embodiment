---
name: experience-memory
description: Save successful {{ robot.name }} action tips and retrieve them for future similar actions with matching observable conditions within this task.
---

# Experience memory

Memory under `{{ vocab.memory }}/` belongs to this task and persists across sessions.
Retrieve matching tips when controlling the robot or building automation. At start or
after compaction, read `{{ vocab.memory }}/INDEX.md` if present and retrieve only
matching learned skills. Open linked evidence when applicability or outcome is
uncertain; do not load the entire history. Keep learned procedures under
`{{ vocab.memory }}/skills/`, separate from the provided skills.

## Required read-before-write memory procedure

Before every write to TIPS, lessons, learned skills or their evidence, read the
current authoritative destination on H20 and the relevant existing entries. Do not
write from a remembered snapshot or only the current trial. If a file does not
exist, verify that before creating it. If reading fails, do not replace it with a
new file. Search the index and headings first for large histories, then read the
complete entries and evidence being considered for change.

Compare the new finding with existing conditions, claims and evidence, then choose
one operation explicitly:

| Operation | When | Required write |
|---|---|---|
| Append new | New lesson, failure mode or materially different conditions | Append a new identified entry; retain all old entries |
| Merge | Same lesson with additional evidence or a useful refinement | Append a merged revision linking the old entry; retain its original claims, conditions and evidence in history |
| Replace/supersede | New evidence invalidates or corrects an older claim | Append the corrected entry, identify what it supersedes and why, and retain the original as historical evidence |
| Drop/no-op | Duplicate, irrelevant or unsupported finding with no useful addition | Leave memory unchanged; do not manufacture a new lesson |

Append is the default. Never truncate TIPS or lesson history, overwrite the file
with only the newest trial, or discard unrelated entries. Replacement means an
explicit superseding revision, not silent deletion. A failure in different
conditions does not automatically invalidate a previous successful result; retain
both applicability ranges. Proposed remedies remain untested until observed.

Give new entries a stable ID, date/trial identity, observable conditions, finding,
evidence, and operation/reason. Reference prior IDs when merging or superseding.
Legacy entries need not be migrated wholesale: reference their heading/row and
trial until assigning an ID during a targeted update. Retrieval uses the latest
applicable revision while keeping its evidence chain available.

Use append or a targeted patch. If a transport helper only supports whole-file
writes, construct the result from the freshly read complete file and preserve all
unaffected content; never pass only the new paragraph to that helper. Recheck the
file hash/version before replacing a read-modify-write result; if it changed,
reread and reconcile rather than clobbering another write. Read back the result
and verify that prior entries/evidence remain and the intended revision appears
once. This is a required agent writing procedure, not a storage-level access lock.

RUNS is an append-only trial history. PROGRESS and INDEX may update their current
summary/pointers after reading them, but durable lessons and past outcomes must
remain in TIPS/lesson history/RUNS. Learned-skill revisions and evidence.json must
retain previous examples and provenance; do not replace the examples array with
only the latest trial. Follow [memory format](references/format.md).

## Record successful tips immediately

- As soon as an action produces a visibly successful, useful result, add or update a
  concise row in `{{ vocab.memory }}/TIPS.md`.
- Record the observable preconditions, task phase, tool and arguments or reusable pose
  relation, visible effect, and the saved frame paths. State what made it work so
  later attempts avoid repeating exploration or a superseded failure.
- When the same maneuver is refined, append a linked merge/superseding revision;
  preserve its earlier evidence and tested conditions.
- Scene conditions may differ between attempts: record the conditions under which
  a tip held, not only its numbers.
{% if robot.name == 'ARX' %}- Record episode identity, simulation steps, evaluator name and raw output alongside
  visual evidence. Distinguish partial progress, visually judged success and scored
  success. Never count an `unscored` reply as evaluator-confirmed success.
{% endif %}

## Distill

Promote a tip to `{{ vocab.memory }}/skills/<slug>/SKILL.md` plus `evidence.json` when
it shows a reusable motion, contact strategy, recovery, or completed procedure. Keep
procedures short; keep attempt-specific values and evidence links in `evidence.json`.
Update `{{ vocab.memory }}/INDEX.md` with the skill path, tags, confirmation level and
date. Current perception and the live tool schemas take precedence over a learned
skill; revise the skill when later evidence contradicts it, preserving the prior
version and evidence with an explicit supersession link.

Read [references/format.md](references/format.md) only when creating or updating a
learned skill.

`{{ vocab.memory }}/skills/` is this task's working copy of what you learn. Once a
procedure is automated and has worked on the robot, put it into the persistent skill
library (`skill-library/`, shared with every later session on this robot) in that
library's format, and merge it: [continual-learning](../continual-learning/SKILL.md).

{% if robot.name == "ARX" %}
## Long-running trial outcomes

Read [trial outcomes](references/trial-outcomes.md) at each finished trial: manual success requires PROGRESS/TIPS and controller development; an unsuccessful action requires continued recovery, and only an evidenced continuation blocker takes the episode failure/reset transition. A finished trial is not an exploration stop.
{% endif %}

For managed ARX trial termination, read [episode-end report](references/episode-end-report.md) before proposing finish. Keep recovery status in PROGRESS, termination reasons in RUNS, and facts distinct from hypotheses in TIPS.
