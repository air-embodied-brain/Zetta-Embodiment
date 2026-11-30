"""Manage one GPT-6-Astra mesh-cleanup session and validate its deliverables."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "runs/trellis-assets"
BLENDER = ROOT / ".runtime/blender-4.5.3-linux-x64/blender"
OBJECTS = ("kettle", "cup", "charger", "multimeter", "pen")
VARIANTS = ("trellis1", "trellis2-512", "trellis2-1024", "trellis2-1536")


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def paths(args):
    source = ASSETS / "output" / args.object / args.variant
    session = ASSETS / "cleanup" / args.object / args.variant
    return source, session


def prompt_for(args, source, session):
    image = ASSETS / "input" / args.object / "object_rgba.png"
    photo = ROOT / "assets" / f"{args.object}.jpg"
    return f"""You are cleaning one TRELLIS-generated visual mesh, not rebuilding the scene.
Object: {args.object}; expected function: {args.function or 'infer from the photos and preserve only evidence-supported features'}.
Generator: {args.variant}. The mesh is in arbitrary normalized units.

Inspect these sources first:
- Original photo: {photo}
- Isolated object image: {image}
- TRELLIS conditioning image: {source / 'conditioning.png'}
- TRELLIS preview: {source / 'preview.png'}
- Original Blender file: {source / 'mesh.blend'}
- Original textured GLB: {source / 'mesh.glb'}
- Geometry/seed metadata: {source / 'mesh_manifest.json'}

Use Blender at {BLENDER} (headless via `-b --python` is available). You may
write helper scripts inside {session}. Keep the source files unchanged.
Write deliverables only under {session / 'result'}:
`mesh_clean.blend` with packed textures, `mesh_clean.glb`,
`preview.png`, and `cleanup_report.json`.

Work requirements:
1. Diagnose the object's functional geometry from the photo, not just the mesh.
   Fix supported topological defects: openings, cavities, handles, supports,
   disconnected fragments and intersections. Preserve functional openings and
   thin parts; do not indiscriminately close every boundary or force watertightness.
2. Remove background/mask-error geometry and unrelated components. Distinguish
   an intentional detached component from an artifact using the source image.
3. Simplify as far as practical while retaining silhouette, functional topology,
   and PBR/UV appearance. Compare at least two reduction strengths or explain
   why further reduction breaks visible/functional details. Apply modifiers and
   export the final evaluated mesh. Do not claim a target polygon count alone
   proves quality.
4. Render a comparable preview using this repo's `scripts/preview_trellis_mesh.py`
   or an equivalent Blender camera. Inspect the result before finalizing.
5. In `cleanup_report.json`, record source and final triangle counts, retained
   mesh parts, removed artifacts, topology repairs, simplification method,
   known limitations, and paths to outputs. Be honest about single-view ambiguity.

Do not alter the source photo, TRELLIS assets, unrelated repository files,
scene scale, pose, collision, mass, or physics. Do not download models or run
TRELLIS again. If an essential functional detail is not inferable, preserve the
source shape and document uncertainty rather than inventing a confident repair.
Finish only after the GLB and Blender file reopen with nonempty geometry and
packed materials. Report the results concisely.
"""


def check_inputs(args):
    source, session = paths(args)
    required = [ROOT / "assets" / f"{args.object}.jpg",
                ASSETS / "input" / args.object / "object_rgba.png",
                *(source / name for name in ("mesh.blend", "mesh.glb", "preview.png",
                                               "conditioning.png", "mesh_manifest.json")), BLENDER]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("Missing inputs:\n" + "\n".join(missing))
    return source, session


def validate(session):
    result = session / "result"
    required = [result / name for name in ("mesh_clean.blend", "mesh_clean.glb",
                                           "preview.png", "cleanup_report.json")]
    if any(not path.is_file() or path.stat().st_size == 0 for path in required):
        return False, "missing or empty deliverable"
    report = json.loads((result / "cleanup_report.json").read_text())
    for key in ("source_triangles", "final_triangles", "removed_artifacts",
                "topology_repairs", "simplification_method", "known_limitations"):
        if key not in report:
            return False, f"report missing {key}"
    verify = subprocess.run([str(BLENDER), "-b", str(result / "mesh_clean.blend"),
                             "--python", str(ROOT / "scripts/verify_trellis_blend.py")],
                            cwd=ROOT, capture_output=True, text=True, timeout=120)
    (session / "blend_validation.log").write_text(verify.stdout + verify.stderr)
    if verify.returncode:
        return False, "Blender file did not reopen with packed textures"
    glb = subprocess.run([str(BLENDER), "-b", "--python-expr",
                          "import bpy; bpy.ops.import_scene.gltf(filepath=" + repr(str(result / "mesh_clean.glb")) + "); "
                          "assert any(o.type == 'MESH' and len(o.data.polygons) for o in bpy.data.objects)"],
                         cwd=ROOT, capture_output=True, text=True, timeout=120)
    (session / "glb_validation.log").write_text(glb.stdout + glb.stderr)
    if glb.returncode:
        return False, "GLB did not reopen with geometry"
    return True, "validated"


def run(args):
    source, session = check_inputs(args)
    session.mkdir(parents=True, exist_ok=True)
    with (session / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Session already running: {session}")
        state_path = session / "state.json"
        old = json.loads(state_path.read_text()) if state_path.exists() else None
        if old and old["status"] == "complete" and not args.resume:
            raise SystemExit("Already complete; use status to inspect outputs")
        if args.resume and (not old or not old.get("thread_id")):
            raise SystemExit("No Codex thread to resume")
        if not args.resume:
            (session / "prompt.md").write_text(prompt_for(args, source, session))
        image = ASSETS / "input" / args.object / "object_rgba.png"
        preview = source / "preview.png"
        command = ["codex", "-a", "never", "exec"]
        if args.resume:
            command += ["resume", old["thread_id"]]
        command += ["--json", "--model", "gpt-6-astra", "-c", 'model_reasoning_effort="high"']
        if not args.resume:
            command += ["--sandbox", "workspace-write", "--cd", str(ROOT)]
        else:
            command += ["-c", 'sandbox_mode="workspace-write"']
        command += ["--image", str(image), "--image", str(preview),
                    "--output-last-message", str(session / "last_message.txt"), "-"]
        state = dict(object=args.object, variant=args.variant, source=str(source),
                     session=str(session), model="gpt-6-astra", status="running",
                     started_at=timestamp(), heartbeat_at=timestamp(), thread_id=(old or {}).get("thread_id"),
                     last_event=None, pid=None, resume=bool(args.resume))
        with (session / "prompt.md").open() as prompt, (session / "events.jsonl").open("a") as events:
            process = subprocess.Popen(command, cwd=ROOT, stdin=prompt, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, bufsize=1,
                                       start_new_session=True)
            state["pid"] = process.pid
            save_json(state_path, state)
            import selectors
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ, "stdout")
            selector.register(process.stderr, selectors.EVENT_READ, "stderr")
            try:
                with (session / "stderr.log").open("a") as stderr:
                    while selector.get_map():
                        for key, _ in selector.select(timeout=10):
                            line = key.fileobj.readline()
                            if not line:
                                selector.unregister(key.fileobj)
                                continue
                            if key.data == "stderr":
                                stderr.write(line)
                                stderr.flush()
                                continue
                            events.write(line)
                            events.flush()
                            try:
                                event = json.loads(line)
                                state["last_event"] = event.get("type")
                                if event.get("type") == "thread.started":
                                    state["thread_id"] = event.get("thread_id")
                                if event.get("type") in ("item.completed", "turn.completed", "turn.failed"):
                                    print(f"{timestamp()} {state['last_event']}", flush=True)
                            except json.JSONDecodeError:
                                pass
                        state["heartbeat_at"] = timestamp()
                        save_json(state_path, state)
                code = process.wait()
            except KeyboardInterrupt:
                os.killpg(process.pid, signal.SIGTERM)
                code = process.wait()
        state["exit_code"] = code
        state["finished_at"] = timestamp()
        state["pid"] = None
        try:
            ok, reason = validate(session) if code == 0 else (False, f"Codex exit code {code}")
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            ok, reason = False, f"validation error: {exc}"
        state["status"] = "complete" if ok else "failed"
        state["validation"] = reason
        save_json(state_path, state)
        print(f"{state['status']}: {reason}; {session}", flush=True)
        return 0 if ok else 1


def status(args):
    _, session = paths(args)
    path = session / "state.json"
    if not path.exists():
        raise SystemExit("No session found")
    print(path.read_text(), end="")


def stop(args):
    _, session = paths(args)
    path = session / "state.json"
    if not path.exists():
        raise SystemExit("No session found")
    state = json.loads(path.read_text())
    pid = state.get("pid")
    if state["status"] != "running" or not pid:
        raise SystemExit("No running session")
    command = Path(f"/proc/{pid}/cmdline")
    if not command.exists() or b"codex" not in command.read_bytes() or os.getpgid(pid) != pid:
        raise SystemExit("Recorded process no longer matches the Codex session; not signaling it")
    os.killpg(pid, signal.SIGTERM)
    print(f"Requested stop for {session}; check status after the runner exits")


def watch(args):
    import time
    _, session = paths(args)
    state_path = session / "state.json"
    if not state_path.exists():
        raise SystemExit("No session found")
    last = None
    while True:
        state = json.loads(state_path.read_text())
        current = (state["status"], state.get("heartbeat_at"), state.get("last_event"))
        if current != last:
            print(f"{current[1]} {current[0]} {current[2] or ''}", flush=True)
            last = current
        if state["status"] != "running":
            print(f"Result: {state.get('validation', state['status'])}; {session}")
            return
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "resume", "status", "watch", "stop"))
    parser.add_argument("object", choices=OBJECTS)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--function", help="Optional object-specific functional geometry guidance")
    args = parser.parse_args()
    if args.command in ("run", "resume"):
        args.resume = args.command == "resume"
        raise SystemExit(run(args))
    if args.command == "status":
        status(args)
    elif args.command == "watch":
        watch(args)
    else:
        stop(args)


if __name__ == "__main__":
    main()
