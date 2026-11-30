"""Local-first API for evidence-driven shared-scene refinement."""
from __future__ import annotations
import os
from pathlib import Path
import secrets
import subprocess
import sys
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from .bundle import sha, inventory, read, digest
from .schemas import ProjectSpec, RefinementRequest, Proposal, LibraryRefinementRequest
from .store import Store, Conflict
from modeling_agent import __version__

REPO = Path(__file__).resolve().parents[2]

def create_app(root=None, *, launch_workers=True):
    root = Path(root or os.environ.get("ASTRA_SERVICE_ROOT", REPO / "runs/api")).resolve()
    if not root.is_relative_to(REPO):
        raise ValueError("Service outputs must remain inside the repository")
    store = Store(root)
    async def authorize(authorization: str | None = Header(default=None)):
        token = os.environ.get("ASTRA_SERVICE_TOKEN")
        if token and not secrets.compare_digest(authorization or "", "Bearer " + token):
            raise HTTPException(401, "Invalid service token")
    app = FastAPI(title="Astra Real2Sim Refinement", version=__version__, dependencies=[Depends(authorize)])
    app.state.store = store

    def input_path(value, *, directory=True):
        path = Path(value).resolve()
        if not path.is_relative_to(REPO):
            raise HTTPException(422, "Input must be staged inside the repository")
        if not (path.is_dir() if directory else path.is_file()):
            raise HTTPException(422, f"Missing input: {path}")
        return path

    def project_or_404(pid):
        try:
            return store.project(pid)
        except KeyError:
            raise HTTPException(404, "Project not found")

    def job_or_404(jid):
        try:
            return store.job(jid)
        except KeyError:
            raise HTTPException(404, "Job not found")

    def launch(job):
        if not launch_workers:
            return
        directory = root / "projects" / job["project_id"] / "jobs" / job["id"]
        directory.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MUJOCO_GL="egl",
                   CUDA_DEVICE_ORDER="PCI_BUS_ID", ASTRA_RENDER_DEVICE=os.environ.get("ASTRA_RENDER_DEVICE", "4"),
                   MUJOCO_EGL_DEVICE_ID=os.environ.get("ASTRA_RENDER_DEVICE", "4"),
                   PYTHONPATH=str(REPO), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
        with (directory / "worker.log").open("a") as output:
            process = subprocess.Popen(
                [sys.executable, "-m", "modeling_agent.service.worker", "--store", str(root), "--job", job["id"]],
                cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        store.set_job_pid(job["id"], process.pid)

    @app.get("/health")
    def health():
        return {"status": "ok", "store": str(root)}

    @app.get("/v1/capabilities")
    def capabilities():
        return {"backends": ["pickup_locked"],
                "providers": ["coordinate", "api", "inbox"],
                "fitting_stages": ["lighting", "label_geometry", "render_quality", "static_background", "surface_albedo"],
                "photometric_objectives": ["whole_frame", "foreground_balanced"],
                "robot_refinement": False,
                "asset_proposals": "Self-contained nonrobot MJCF/mesh/texture bundles under project artifacts; immutable robots, resets and actions",
                "renderers": ["mujoco_native"],
                "pointcloud_loss": "library available; requires confidence-qualified world observations",
                "bootstrap": "Requires an existing Astra/MuJoCo seed bundle",
                "sam": "optional observation preprocessing; predictions require QA"}

    @app.post("/v1/projects", status_code=201)
    def create_project(spec: ProjectSpec):
        if spec.backend != "pickup_locked":
            raise HTTPException(422, "Only pickup_locked is currently installed; see capabilities")
        from .pickup_backend import BOUNDS
        for key, value in spec.environment_parameters.items():
            if key not in BOUNDS or not BOUNDS[key][0] <= value <= BOUNDS[key][1]:
                raise HTTPException(422, f"Unknown, locked or out-of-bounds environment prior: {key}")
        seed = input_path(spec.seed_bundle)
        dataset = input_path(spec.dataset)
        if spec.observations:
            input_path(spec.observations)
        if spec.world_observations:
            from .world_observations import validate_world_store
            world = input_path(spec.world_observations)
            try:
                validate_world_store(world, spec.episode_ids)
            except (ValueError, KeyError, FileNotFoundError) as exc:
                raise HTTPException(422, str(exc))
            spec.world_observations = str(world)
        for required in ("scene/scene.xml", "runtime_config.json"):
            input_path(str(seed / required), directory=False)
        spec.seed_bundle = str(seed); spec.dataset = str(dataset)
        cfg = read(seed / "runtime_config.json")
        if not set(spec.episode_ids) <= set(cfg["episode_ids"]):
            raise HTTPException(422, "Seed does not contain all requested episode resets")
        revision = digest({"scene": sha(seed / "scene/scene.xml"), "config": cfg, "environment_parameters": spec.environment_parameters})
        try:
            return store.create_project(spec.model_dump(), revision)
        except Conflict as exc:
            raise HTTPException(409, str(exc))

    @app.get("/v1/projects/{pid}")
    def get_project(pid: str):
        return project_or_404(pid)

    @app.get("/v1/projects/{pid}/scene")
    def get_scene(pid: str):
        project = project_or_404(pid)
        path = root / "projects" / pid / "head.json"
        bundle = read(path)["bundle"] if path.exists() else project["spec"]["seed_bundle"]
        return inventory(bundle, project["spec"]["locked_body_prefixes"])

    @app.get("/v1/projects/{pid}/history")
    def history(pid: str, after: int = 0):
        project_or_404(pid)
        return store.history(pid, after=after)

    @app.post("/v1/projects/{pid}/refinements", status_code=202)
    def refine(pid: str, request: RefinementRequest):
        project_or_404(pid)
        try:
            job = store.create_job(pid, request.model_dump())
        except Conflict as exc:
            raise HTTPException(409, str(exc))
        try:
            launch(job)
        except Exception as exc:
            store.update_job(job["id"], "failed", error=str(exc))
            raise HTTPException(500, "Worker launch failed")
        return store.job(job["id"])

    @app.get("/v1/jobs/{jid}")
    def get_job(jid: str):
        return job_or_404(jid)

    @app.get("/v1/jobs/{jid}/result")
    def result(jid: str):
        job = job_or_404(jid)
        path = root / "projects" / job["project_id"] / "jobs" / jid / "result.json"
        if not path.exists():
            raise HTTPException(409, "Job has no completed result")
        return read(path)

    @app.get("/v1/jobs/{jid}/scene.zip")
    def download(jid: str):
        data = result(jid)
        path = Path(data["scene_zip"]).resolve()
        if not path.is_relative_to(root):
            raise HTTPException(500, "Invalid export path")
        return FileResponse(path, filename="scene_bundle.zip", media_type="application/zip")

    @app.post("/v1/jobs/{jid}/proposal", status_code=202)
    def proposal(jid: str, value: Proposal):
        job = job_or_404(jid)
        if job["status"] != "waiting_for_proposal":
            raise HTTPException(409, "Job is not waiting for a proposal")
        project = project_or_404(job["project_id"])
        if value.base_revision != project["revision"]:
            raise HTTPException(409, "Stale proposal")
        from .bundle import write
        path = root / "projects" / job["project_id"] / "jobs" / jid / "proposal.json"
        write(path, value.model_dump())
        try:
            store.update_job(jid, "queued")
        except Exception:
            path.unlink(missing_ok=True)
            raise HTTPException(409, "Another job is active")
        launch(store.job(jid))
        return store.job(jid)


    @app.post("/v1/refine", status_code=202)
    def refine_library(request: LibraryRefinementRequest):
        dataset = input_path(request.dataset)
        manifest = dataset / "refinement.json"
        if not manifest.is_file():
            raise HTTPException(422, "Library lacks refinement.json: register its calibrated seed and observations first")
        value = read(manifest)
        if value.pop("schema_version", None) != 1:
            raise HTTPException(422, "Unsupported episode library schema")
        for key in ("seed_bundle", "observations", "world_observations"):
            if value.get(key):
                value[key] = str(input_path(str(dataset / value[key])))
        value["dataset"] = str(dataset)
        for key in ("episode_ids", "export_episode_ids", "photometric_objective"):
            if getattr(request,key) is not None:
                value[key] = getattr(request,key)
        value["environment_parameters"] = request.environment_parameters
        identity = {k:v for k,v in value.items() if k != "name"}
        value["name"] = request.name or "library-" + digest(identity)[:20]
        try:
            spec = ProjectSpec.model_validate(value)
        except ValueError as exc:
            raise HTTPException(422,str(exc))
        with store.connect() as db:
            found = db.execute("SELECT id FROM projects WHERE name=?",(spec.name,)).fetchone()
        if found:
            project = store.project(found["id"])
            if ProjectSpec.model_validate(project["spec"]).model_dump() != spec.model_dump():
                raise HTTPException(409,"This name belongs to a different library/cohort/prior contract")
        else:
            project = create_project(spec)
        job = refine(project["id"], request.refinement)
        return {"project_id":project["id"],"job_id":job["id"],"status":job["status"],
                "result_url":f"/v1/jobs/{job['id']}/result",
                "scene_url":f"/v1/jobs/{job['id']}/scene.zip"}

    @app.post("/v1/jobs/{jid}/resume",status_code=202)
    def resume(jid: str):
        import fcntl
        job=job_or_404(jid)
        directory=root/"projects"/job["project_id"]
        directory.mkdir(parents=True,exist_ok=True)
        with (directory/"worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                raise HTTPException(409,"Project worker is still active")
            job=store.job(jid)
            if job["status"] not in {"failed","interrupted","running"}:
                raise HTTPException(409,"Only interrupted or failed jobs can resume")
            if job["pid"]:
                command=Path(f"/proc/{job['pid']}/cmdline")
                if command.exists() and jid.encode() in command.read_bytes():
                    raise HTTPException(409,"Job process is still alive")
            try:
                store.update_job(jid,"queued")
            except Exception as exc:
                raise HTTPException(409,"Another project job is active") from exc
            store.event(job["project_id"],jid,"resumed",{"previous_status":job["status"]})
        try:
            launch(store.job(jid))
        except Exception as exc:
            store.update_job(jid,"failed",error=str(exc))
            raise HTTPException(500,"Worker launch failed")
        return store.job(jid)

    return app
