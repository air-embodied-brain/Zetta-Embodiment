# Configuration

JSON paths resolve relative to the configuration file. Copy an example to a
`*.local.json` file before adding machine-specific settings. Such files are
ignored by Git and rejected by the source release builder.

| Field | Default | Meaning |
| --- | --- | --- |
| `schema_version` | required: `1` | Configuration format |
| `run_root` | `../runs/modeling` | State, workspaces and attempt logs |
| `tasks` | required | Ordered nonempty list of tasks |
| `tasks[].id` | required | Unique, case-insensitive ASCII identifier |
| `tasks[].input_dir` | required | Read-only source directory |
| `tasks[].episode` | `0` | Nonnegative episode index |
| `tasks[].instruction` | reconstruct/replay | Task-specific instructions |
| `shared_context` | empty | Dataset, tools and reusable asset information |
| `prompt_file` | packaged prompt | Optional replacement prompt file |
| `executor.kind` | `codex` | `codex` or offline `mock` |
| `executor.command` | `["codex"]` | Argument array, not a shell string |
| `executor.model` | `null` | Inherit local CLI model unless overridden |
| `executor.reasoning_effort` | `null` | Inherit local CLI setting |
| `executor.sandbox` | `workspace-write` | CLI execution permission mode |
| `executor.timeout_seconds` | `21600` | Per-attempt process timeout |
| `executor.heartbeat_seconds` | `30` | Heartbeat and cancellation interval |
| `policy.max_attempts` | `3` | Total attempts per task per granted budget |
| `policy.retry_delay_seconds` | `5` | Delay between failed attempts |
| `policy.stop_on_failure` | `false` | Stop queue on terminal failure/blocker |
| `acceptance.required_files` | scene + six videos + reports | Nonempty artifact paths |
| `acceptance.required_checks` | video_alignment, visual_review, physics | Required reported checks |
| `acceptance.validator_command` | `[]` | Optional independent validator argv |
| `acceptance.validator_timeout_seconds` | `300` | Validator timeout |

`read-only` and `danger-full-access` are also accepted CLI sandbox values.
The latter runs with the current user's broad privileges; enable it only for
an execution environment you intend to grant those privileges. Validators run
as ordinary local subprocesses outside the Codex sandbox.

CLI command and validator arrays are passed without shell interpolation.
Use absolute executable/script paths in those arrays when they are not on PATH;
they are not automatically resolved relative to the JSON file. Use environment
variables for provider credentials, never inline tokens in an argument array
or task instruction: commands/prompts are part of the saved run record.

## Resume and Retry

The first invocation freezes configuration, prompt and result schema into a
manifest. A changed manifest requires a new `run_root`. Local Codex provider
settings are not copied or frozen, so changing your external provider remains
possible between invocations.

Ordinary resume skips success, failure and blocked states. Pending tasks use
only their remaining budget. Interrupted and crashed executions count toward
the original maximum; a reconnect cannot create unlimited attempts. Recovery
starts a fresh Codex session that reads `checkpoint.md` and files, not an
in-memory conversation. A task's own caches determine whether it can resume a
simulation halfway through.

```bash
# Explicitly grant another max_attempts budget to failed/blocked tasks.
modeling-agent run --config configs/tasks.local.json --retry-failed
```

Missing inputs block only that task unless stop-on-failure is enabled. One
OS file lock permits only one scheduler per run root. A still-live executor
prevents recovery until it stops. Terminal status codes are 0 for all accepted,
1 for failed/blocked or externally assigned tasks, 2 for configuration errors,
and 130 for an explicit interruption.
