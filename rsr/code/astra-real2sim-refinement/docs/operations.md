# Operation and Troubleshooting

## Background Queues

PowerShell:

```powershell
.\scripts\start.ps1 -Config configs/tasks.local.json -Background
.\scripts\start.ps1 -Config configs/tasks.local.json -Command status
.\scripts\start.ps1 -Config configs/tasks.local.json -Command stop
```

Activate the desired Python environment first. The launcher prints its PID
and stdout/stderr paths. Linux:

```bash
mkdir -p runs/launcher
nohup .venv/bin/python -u run_agent.py run --config configs/tasks.local.json > runs/launcher/queue.log 2>&1 < /dev/null &
.venv/bin/python run_agent.py status --config configs/tasks.local.json
.venv/bin/python run_agent.py stop --config configs/tasks.local.json
```

These are background processes, not system services. Sleep or shutdown stops
computation. A stop request is checked at the next heartbeat; Ctrl+C also
cancels foreground execution and cleans up owned child processes. Restart the
same command to use remaining budget and saved task files.

## SSH and Parallel Queues

Clone or extract the source on your worker, create its Python environment,
install Blender/Codex, and configure authentication directly on that worker.
Transfer authorized input data and robot assets separately. Run `doctor` using
the worker's configuration before launching a task.

```bash
ssh your-worker
cd /path/to/modeling-agent
source .venv/bin/activate
modeling-agent doctor --config configs/worker.local.json
modeling-agent run --config configs/worker.local.json
```

To run concurrently, split tasks into configurations with different run roots
and launch one process for each. Assign GPU and CPU resources explicitly via
environment settings and task instructions. No automated host-specific setup
or credential-copying script is shipped.

## Common Problems

| Symptom | Check |
| --- | --- |
| Command not found | Activate venv; use `python -m modeling_agent` or `python run_agent.py` |
| Codex auth unavailable | Configure login/provider on the executing machine; inspect `doctor` |
| Relay environment key missing | Export it in the parent process; Windows terminals may need restarting |
| Model cannot access input | Check actual filesystem and Codex sandbox permissions |
| Blender absent | Put it on PATH or name its full path in shared context/migration config |
| Configuration changed | Use a fresh run root; do not rewrite historical state to bypass the manifest |
| Another scheduler is running | Stop the owner of the run root; file locks are not stale marker files |
| Resume makes no new request | Task is accepted, blocked or out of budget; inspect status and attempts |
| Video looks corrupted in a player | Decode with FFmpeg; RGB 4:4:4 may need a separate yuv420p playback copy |
| EGL initialization fails | Check GPU driver/device allocation or use a working display/GLFW backend |
| Physics adapter cannot find objects/files | The task schema differs; provide metadata or adapt the builder |

Run logs can contain dataset paths, prompts and model-visible content. They
remain local and are excluded from release archives. Before sharing a bug
report, include a small sanitized configuration and the relevant error, not
auth files, full environment dumps or private episode data.
