# Architecture

```mermaid
flowchart LR
  C[Task JSON] --> S[Serial scheduler]
  S --> E[Codex CLI subprocess]
  E --> W[Task workspace and checkpoint]
  W --> B[Blender and task scripts]
  B --> A[Artifacts]
  A --> V[Result and independent validation]
  V --> S
  S --> D[Manifest, state and attempt logs]
  A --> M[Optional MuJoCo evaluation]
```

`config.py` checks fields, task identifiers and directory separation.
`storage.py` freezes the manifest, writes state atomically and owns the OS
file lock. `scheduler.py` enforces order, budgets, stopping and recovery.
`executors.py` builds the prompt and adapts Codex CLI or the explicit Mock.
`process.py` handles timeouts and descendant process cleanup; `windows_job.py`
adds Windows Job Object ownership. `validation.py` checks results and runs an
optional independent validator. `doctor.py` reports executable/provider
readiness without exposing provider endpoints or credential values.

```text
runs/<queue>/
  manifest.json
  state.json
  events.jsonl
  summary.md
  tasks/<task>/
    workspace/checkpoint.md
    workspace/artifacts/
    attempts/0001/
      prompt.md
      command.json
      result-schema.json
      codex.events.jsonl
      stderr.log
      result.json
      execution.json
      validation.json
```

Every attempt retains its own logs; retries reuse only the task workspace.
States progress from pending to running to succeeded, failed or blocked.
An interrupted execution returns to pending when budget remains; otherwise it
becomes failed. Status is not inferred merely from the presence of a blend file.

The core package depends only on psutil. Graphics and dataset dependencies are
optional extras. Migration command planning imports no graphics libraries;
Blender extraction runs inside Blender's Python, while MuJoCo runs in the
calling virtual environment. There is no scheduler-owned simulation engine.

Multiple independent queues can run concurrently. An optional manually
maintained `external_assignments.json` map in a run root causes named tasks to
be skipped locally as assigned; it does not execute, monitor or import results
from a remote machine. Keep this experimental bookkeeping distinct from a
distributed scheduler.
