# TRELLIS mesh cleanup sessions

Run one GPT-6-Astra session per generated object/variant. The runner attaches
the isolated input and TRELLIS preview, points the agent to the original photo,
conditioning image, source GLB and Blender file, and explicitly requires Blender
topology repair, removal of mask artifacts, and evidence-preserving simplification.
Source TRELLIS outputs are never the destination.

```bash
python scripts/trellis_mesh_cleanup_session.py run kettle trellis2-1024 \
  --function "Water kettle: retain hollow body, fitted lid, pouring spout and graspable handle"
```

The command runs in the foreground. In another terminal, inspect progress:

```bash
python scripts/trellis_mesh_cleanup_session.py status kettle trellis2-1024
python scripts/trellis_mesh_cleanup_session.py watch kettle trellis2-1024
```

State, heartbeat, Codex thread ID, JSONL events, stderr and the exact prompt
are in `runs/trellis-assets/cleanup/kettle/trellis2-1024/`. To request a stop
or continue a stopped/failed session:

```bash
python scripts/trellis_mesh_cleanup_session.py stop kettle trellis2-1024
python scripts/trellis_mesh_cleanup_session.py resume kettle trellis2-1024
```

The agent writes `result/mesh_clean.blend`, `mesh_clean.glb`, `preview.png`, and
`cleanup_report.json`. The runner marks a session complete only if those files
exist, the report has the required fields, and Blender reopens both mesh files
with geometry and packed images in the `.blend`. Visual inspection and the
report still matter: automated validation does not prove topology or shape is
correct. The process uses Codex's `workspace-write` sandbox and does not grant
unrestricted filesystem access. Codex CLI must be installed and authenticated.
