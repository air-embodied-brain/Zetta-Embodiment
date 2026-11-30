# Learned memory format

Store learned skills only below `{{ vocab.memory }}/skills/`, each under a lowercase
hyphenated slug.

## `TIPS.md`

Read existing memory before writing; use the append/merge/supersede/drop decision
procedure in the parent skill. New lessons and revisions are appended. Do not
replace the entire table with the newest lesson. The following schema is for new
entries; do not rewrite legacy history merely to convert its formatting.

```markdown
| ID | Date / trial | Operation / prior ID | Conditions | Finding | Evidence | Reason |
|---|---|---|---|---|---|---|
| tip-<trial>-01 | <date / trial> | append | <observable conditions> | <result or failure lesson> | <frame/evaluator refs> | <new information> |
| tip-<trial>-02 | <date / trial> | merge: tip-<older>-01 | <conditions and limits> | <combined/refined lesson> | <old and new refs> | <what was added> |
| tip-<trial>-03 | <date / trial> | supersedes: tip-<older>-02 | <corrected applicability> | <corrected claim> | <supporting refs> | <why old claim is invalid here> |
```

The latest applicable linked revision is current; previous rows remain historical.
A drop/no-op adds no entry. Do not turn duplicate observations into repetitive tips;
a useful new independent confirmation can instead extend the evidence via a merge.
For a learned SKILL.md whose active text changes, retain the old version in its
history and append the revision reason/provenance. Append evidence examples rather
than replacing them. RUNS entries are never rewritten to hide earlier failures.

## `INDEX.md`

```markdown
| Skill | Tags | Confirmation | Last confirmed |
|---|---|---|---|
| `skills/<slug>/SKILL.md` | <tags> | observed | <date> |
```

`Confirmation` is `observed` for a clear local visual effect, or `task-confirmed`
when the procedure contributed to an attempt in which every `TASK.md` condition was
checked in fresh images.

## Generated `SKILL.md`

```markdown
---
name: learned-<slug>
description: <maneuver and when this experience applies>
---

# <name>

- Applies when: <observable conditions>
- Avoid when: <observable mismatch>
- Executed action: <tool and exact arguments>
- Pose recipe: <anchor, frame, offset>
- Actions: <compact ordered procedure>
- Expected effect: <visible result>
- Recovery: <evidence-backed alternative>
```

Do not copy tool documentation or global limits into a learned skill, and do not
encode inferred task success or an unobserved object pose.

## `evidence.json`

```json
{
  "schema_version": 1,
  "skill": "learned-<slug>",
  "examples": [
    {
      "task": "<task>",
      "date": "<ISO date>",
      "confirmation": "observed | task-confirmed",
      "frames": ["{{ vocab.frames }}<file>.png"],
      "executed_action": {"tool": "<tool>", "arguments": {}},
      "pose_recipe": "<anchor, frame, offset>",
      "point_reacquisition": "<visible feature, offset, {% if metric_localization %}the `{{ robot.pixel }}` call{% else %}the RGB alignment procedure{% endif %} and preferred views>",
      "observed_effect": "<visible change>"
    }
  ]
}
```

{% if robot.name == 'ARX' %}
## Failure lessons and trial identity

TIPS may also record observed failures: identify the action and conditions that failed,
the visible effect, evidence and the proposed change. Label a proposed remedy as
untested until observed; do not turn an unsuccessful action into a successful recipe.
Record the trial/instance ID with frame paths so copied memory can resolve ancestor
archives. PROGRESS states the next phase: manual_retry, controller_development or
controller_testing. A completed manual trial alone does not complete exploration.
{% endif %}
