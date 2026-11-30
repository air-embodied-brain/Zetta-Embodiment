"""ARX pickup adapter; shared properties and per-episode resets stay separate."""
from __future__ import annotations
import copy
import os
import shutil
from pathlib import Path
import sys
import numpy as np
from .bundle import read, write, snapshot, digest, inventory, robot_contract, export_episodes, sha
from ..refinement.world_loss import task_loss, combine_losses

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT

# Bounds are explicit priors, never inferred real measurements.
BOUNDS = {
    "green_label_z": (-.025, .025), "blue_label_z": (-.025, .025), "pink_label_z": (-.025, .025),
    "green_label_height": (.5, 1.5), "blue_label_height": (.5, 1.5), "pink_label_height": (.5, 1.5),
    "green_color_scale": (.6, 1.4), "blue_color_scale": (.6, 1.4), "pink_color_scale": (.6, 1.4),
    "ambient_delta": (-.12, .12), "diffuse_scale": (.7, 1.3),
    "wall_scale": (.6, 1.4), "table_scale": (.5, 1.5),
    "pink_friction": (.1, 1.5), "pink_mass_scale": (.5, 1.5),
    "pink_radius_scale": (.9, 1.1), "green_radius_scale": (.9, 1.1),
}
STEP = {k: (.002 if k.endswith("_z") else .1) for k in BOUNDS}
STEP.update(ambient_delta=.03, pink_radius_scale=.02, green_radius_scale=.02)
from .appearance import DEFAULT as APPEARANCE_DEFAULT, BOUNDS as APPEARANCE_BOUNDS, STEP as APPEARANCE_STEP
BOUNDS.update(APPEARANCE_BOUNDS)
STEP.update(APPEARANCE_STEP)

class PickupBackend:
    def __init__(self, project, directory):
        self.project = project
        self.spec = project["spec"]
        self.directory = Path(directory)
        self.run = self.directory / "run"
        self.run.mkdir(parents=True, exist_ok=True)
        self.anchor_revision = None
        self.anchor_parameters = None
        os.environ["ASTRA_PICKUP_RUN"] = str(self.run)
        os.environ["ASTRA_DATASET"] = self.spec["dataset"]
        os.environ["ASTRA_PICKUP_ROBOT_BUNDLE"] = self.spec["seed_bundle"]
        os.environ.setdefault("ASTRA_RENDER_DEVICE", "4")
        os.environ.setdefault("MUJOCO_GL", "egl")
        sys.path.insert(0, str(REPO / "scripts"))
        import pickup_locked_refinement as locked
        import pickup_locked_search as search
        self.locked, self.search = locked, search
        # A backend lives in one worker process. These assignments also support library tests.
        locked.RUN = self.run; search.RUN = self.run
        self.controller_source = Path(self.spec["seed_bundle"])
        locked.BASE = self.controller_source

    def initialize(self):
        base = self.run / "base"
        if not (self.directory / "head.json").exists():
            staging = self.run / "base_staging"
            if not base.exists():
                if staging.exists():
                    shutil.rmtree(staging)
                snapshot(self.spec["seed_bundle"], staging, controller_source=self.controller_source)
                staging.rename(base)
            cfg = read(base / "runtime_config.json")
            if not set(self.spec["episode_ids"]) <= set(cfg["episode_ids"]):
                raise ValueError("Seed bundle lacks initial states/actions for some input episodes")
            cfg["episode_ids"] = self.spec["episode_ids"]
            write(base / "runtime_config.json", cfg)
            obs = Path(self.spec["observations"]).resolve() if self.spec["observations"] else None
            if obs is None or not obs.is_dir():
                raise ValueError("This adapter requires prepared real-only masks/RGB; run observation preprocessing first")
            observation_link = self.run / "observations"
            if not observation_link.exists():
                observation_link.symlink_to(obs, target_is_directory=True)
            elif observation_link.resolve() != obs:
                raise ValueError("Observation store differs from immutable project input")
            reference_protocol = read(Path(__file__).with_name("pickup_loss_protocol.json"))
            reference_protocol["controller_source_sha256"] = sha(base / "bench_env.py")
            reference_protocol["observations_sha256"] = {
                str(path.relative_to(obs)): sha(path)
                for eid in self.spec["episode_ids"]
                for view in ("front", "left", "right")
                for path in (obs / f"episode_{eid:06d}/{view}.npz",
                             obs / f"episode_{eid:06d}/{view}_rgb.npy")}
            reference_protocol.update(version=2, episodes=self.spec["episode_ids"],
                objective={"task": .6, "world_if_available": .2, "visual_without_world": .4,
                           "view_independent": ["task", "world_motion", "world_pointcloud"],
                           "view_dependent": ["mask_iou", "psnr", "ssim"]},
                camera_proposals=0,
                gate_thresholds={"physical_total_improvement":.0002, "appearance_total_improvement":.00002})
            if self.spec.get("photometric_objective", "whole_frame") == "foreground_balanced":
                reference_protocol.update(version=3, photometric_objective="foreground_balanced",
                    photometric="0.5*(0.65*MSE+0.35*(1-SSIM)/2)+0.5*class-weighted real-mask foreground RGB MSE",
                    foreground_regions="Frozen qualified real masks; independent of candidate geometry; missing classes excluded")
            if self.spec.get("world_observations"):
                from .world_observations import validate_world_store
                world_manifest = validate_world_store(self.spec["world_observations"], self.spec["episode_ids"])
                reference_protocol["world_observations"] = world_manifest
            write(self.run / "protocol.json", reference_protocol)
            locks = {"robot": self.locked.robot_lock(base / "scene/scene.xml", cfg),
                     "cameras": self.locked.camera_lock(base / "scene/scene.xml"),
                     "asset_contract": robot_contract(base, self.spec["locked_body_prefixes"])}
            write(self.run / "locks.json", locks)
            parameters = {**self.search.DEFAULT, **APPEARANCE_DEFAULT}
            import mujoco
            initial_model = mujoco.MjModel.from_xml_path(str(base / "scene/scene.xml"))
            target = initial_model.body("pink_labelled_target_tube").id
            collision = np.flatnonzero((initial_model.geom_bodyid == target) &
                                       (initial_model.geom_contype | initial_model.geom_conaffinity))
            values = initial_model.geom_friction[collision, 0]
            if len(values) and np.allclose(values, values[0]):
                parameters["pink_friction"] = float(values[0])
            parameters.update(self.spec.get("environment_parameters", {}))
            initial = self.candidate(parameters) if self.spec.get("environment_parameters") else base
            write(self.run / "prior_provenance.json", {
                "source": "user-supplied initial priors; not learned or gate-promoted",
                "parameters": self.spec.get("environment_parameters", {}),
                "seed_bundle": self.spec["seed_bundle"]})
            write(self.directory / "head.json", {
                "revision": self.project["revision"], "bundle": str(initial),
                "parameters": parameters})
            write(self.directory / "scene_parameters.json", inventory(initial))
        head = read(self.directory / "head.json")
        head["parameters"] = {**APPEARANCE_DEFAULT, **head["parameters"]}
        if head.get("kind") == "artifact" and not head.get("parameter_anchor"):
            head = self.anchor_artifact(head)
            write(self.directory / "head.json", head)
        if head.get("parameter_anchor"):
            self.activate_anchor(head)
        return head

    def anchor_artifact(self, head):
        """Start neutral numeric controls on top of the accepted immutable artifact."""
        import mujoco
        parameters = {**self.search.DEFAULT, **APPEARANCE_DEFAULT}
        model = mujoco.MjModel.from_xml_path(str(Path(head["bundle"]) / "scene/scene.xml"))
        bid = model.body("pink_labelled_target_tube").id
        ids = np.flatnonzero((model.geom_bodyid == bid) &
                            (model.geom_contype | model.geom_conaffinity))
        if len(ids):
            parameters["pink_friction"] = float(model.geom_friction[ids[0], 0])
        return {**head, "parameters": parameters,
                "parameter_anchor": head["revision"],
                "parameter_anchor_bundle": head["bundle"],
                "parameter_anchor_parameters": parameters.copy()}

    def activate_anchor(self, head):
        original_run = self.directory / "run"
        anchor = self.directory / "parameter_anchors" / head["parameter_anchor"]
        base = anchor / "base"
        if not base.exists():
            staging = anchor / "base_staging"
            if staging.exists():
                shutil.rmtree(staging)
            snapshot(head["parameter_anchor_bundle"], staging,
                     controller_source=self.controller_source)
            if robot_contract(staging, self.spec["locked_body_prefixes"]) != read(
                    original_run / "locks.json")["asset_contract"]:
                raise ValueError("Accepted artifact changes the robot/runtime contract")
            staging.rename(base)
        for name in ("protocol.json", "locks.json"):
            if not (anchor / name).exists():
                shutil.copy2(original_run / name, anchor / name)
        observation = anchor / "observations"
        if not observation.exists():
            observation.symlink_to(Path(self.spec["observations"]), target_is_directory=True)
        self.run = anchor
        self.locked.RUN = anchor
        self.search.RUN = anchor
        os.environ["ASTRA_PICKUP_RUN"] = str(anchor)
        self.anchor_revision = head["parameter_anchor"]
        self.anchor_parameters = head["parameter_anchor_parameters"]
        files = {str(p.relative_to(base)): sha(p) for p in sorted(base.rglob("*")) if p.is_file()}
        anchor_record = anchor / "anchor.json"
        if anchor_record.exists() and read(anchor_record).get("files") != files:
            raise ValueError("Accepted parameter anchor integrity changed")
        if not anchor_record.exists():
            write(anchor_record, {
                "revision": self.anchor_revision, "source": head["parameter_anchor_bundle"],
                "neutral_parameters": self.anchor_parameters, "files": files,
                "semantics": "scales and offsets are relative to this accepted artifact; friction is absolute"})

    def candidate_key(self, parameters):
        from .geometry import CANDIDATE_SCHEMA
        return digest({"candidate_schema": CANDIDATE_SCHEMA, "anchor": self.anchor_revision, "parameters": parameters})

    def evaluate(self, bundle, directory, *, stride=1, video=False):
        result = self.locked.evaluate(Path(bundle), Path(directory), stride=stride, video=video, workers=max(1,min(8,int(os.environ.get("ASTRA_RENDER_WORKERS","4")))))
        config = read(Path(bundle) / "runtime_config.json")
        world_metrics = {}
        if self.spec.get("world_observations"):
            from .world_observations import validate_world_store, evaluate_world_episode
            validate_world_store(self.spec["world_observations"], self.spec["episode_ids"])
            env = self.locked.env_class()(root=bundle, image_observations=False)
            try:
                for episode in result["episodes"]:
                    eid = episode["episode"]; env.reset(options={"episode_id": eid})
                    world_metrics[eid] = evaluate_world_episode(
                        env, Path(result["physics_cache"]) / f"episode_{eid:06d}.npz",
                        Path(self.spec["world_observations"]) / f"episode_{eid:06d}.npz")
            finally:
                env.close()
        for episode in result["episodes"]:
            world = world_metrics.get(episode["episode"], {"available": False, "loss": None})
            episode["world"] = world
            episode["appearance_loss"] = episode["mean_loss"]
            episode["objective"] = combine_losses(episode["appearance_loss"],
                task_loss(episode["physics"], lift_m=config["success_proxy"]["lift_m"]),
                world=world["loss"])
        result["appearance_loss"] = result["mean_loss"]
        result["mean_loss"] = float(np.mean([x["objective"]["total"] for x in result["episodes"]]))
        result["task_loss"] = float(np.mean([x["objective"]["task"] for x in result["episodes"]]))
        result["replay_success_rate"] = float(np.mean([x["physics"]["success_proxy"] for x in result["episodes"]]))
        result["world_loss_available"] = any(x["available"] for x in world_metrics.values())
        result["world_loss_kind"] = "sparse_world_label_motion" if result["world_loss_available"] else None
        result["world_loss_reason"] = (
            "Sparse triangulated label motion with fixed calibrated rig; not dense 4D point clouds"
            if result["world_loss_available"] else "No qualified metric world observations configured")
        write(Path(directory) / "evaluation.json", result)
        return result

    def candidate(self, parameters):
        unknown = set(parameters) - BOUNDS.keys()
        if unknown:
            raise ValueError(f"Unknown or locked parameters: {sorted(unknown)}")
        if set(parameters) != set(BOUNDS):
            raise ValueError("Candidate must contain the entire shared parameter vector")
        for name, value in parameters.items():
            lo, hi = BOUNDS[name]
            if not np.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"{name} must be in [{lo}, {hi}]")
        preserve_friction = bool(self.anchor_parameters and
            parameters["pink_friction"] == self.anchor_parameters["pink_friction"])
        candidate = self.search.make_candidate(parameters, preserve_base_friction=preserve_friction)
        cfg = read(candidate / "runtime_config.json")
        cfg["scene_revision"] = self.candidate_key(parameters)
        write(candidate / "runtime_config.json", cfg)
        from .appearance import apply_material_parameters
        apply_material_parameters(candidate / "scene/scene.xml", self.run / "base/scene/scene.xml", parameters)
        # Include controller in the candidate so the stronger content contract compares it.
        for name in ("bench_env.py", "policies.py", "evaluate.py", "load_scene.py", "requirements.txt"):
            p = candidate / name
            if not p.exists():
                p.symlink_to(self.run / "base" / name)
        expected = read(self.run / "locks.json")["asset_contract"]
        if robot_contract(candidate, self.spec["locked_body_prefixes"]) != expected:
            raise ValueError("Candidate changes a locked robot, controller, success rule or camera")
        return candidate

    def propose(self, head, history, evaluation, *, phase="automatic"):
        tested = {event["payload"].get("candidate") for event in history if event["kind"] == "candidate_gate"}
        params = head["parameters"]
        # Prioritize physical candidates when actions fail, then appearance residuals.
        physical = ["pink_friction", "pink_mass_scale", "pink_radius_scale", "green_radius_scale"]
        appearance = [k for k in BOUNDS if k not in physical]
        names = physical + appearance if evaluation["replay_success_rate"] < .9 else appearance + physical
        if phase == "appearance":
            names = list(APPEARANCE_DEFAULT) + [k for k in appearance if k not in APPEARANCE_DEFAULT]
        elif phase == "physics":
            names = physical
        for name in names:
            for sign in (-1, 1):
                proposed = dict(params)
                proposed[name] = round(params[name] + sign * STEP[name], 8)
                lo, hi = BOUNDS[name]
                if not lo <= proposed[name] <= hi or self.candidate_key(proposed) in tested:
                    continue
                return {
                    "base_revision": head["revision"],
                    "rationale": f"Test {name} against the frozen replay/appearance objective; finite coordinate proposal, not a learned measurement.",
                    "evidence": [str(Path(evaluation["evidence_dir"]) / "evaluation.json")],
                    "parameters": proposed, "scope": "shared_objects",
                }
        return None

    @staticmethod
    def gate(before, after, *, min_improvement=.0002):
        reasons = []
        if before["protocol_sha256"] != after["protocol_sha256"]:
            reasons.append("observation/loss protocol changed")
        if before["robot_lock"] != after["robot_lock"] or before["camera_lock"] != after["camera_lock"]:
            reasons.append("locked parameter changed")
        if before["stride"] != 1 or after["stride"] != 1:
            reasons.append("promotion requires all frames")
        a = {x["episode"]: x for x in before["episodes"]}
        b = {x["episode"]: x for x in after["episodes"]}
        if set(a) != set(b):
            reasons.append("episode coverage changed")
        improvement = before["mean_loss"] - after["mean_loss"]
        if not np.isfinite(improvement) or improvement < min_improvement:
            reasons.append("insufficient total improvement")
        if after["replay_success_rate"] < before["replay_success_rate"]:
            reasons.append("action-replay task success regression")
        if after["appearance_loss"] > before["appearance_loss"] + .02:
            reasons.append("appearance regression")
        for eid in a.keys() & b.keys():
            x, y = a[eid], b[eid]
            if x["frames"] != y["frames"] or x["mask_coverage"] != y["mask_coverage"]:
                reasons.append(f"observation coverage changed ep{eid}")
            if y["objective"]["total"] > x["objective"]["total"] + .08:
                reasons.append(f"episode regression ep{eid}")
            ph = y["physics"]
            if ph["warnings"] or ph["force_limit_violations"]:
                reasons.append(f"physical instability ep{eid}")
            if ph["max_contact_penetration_m"] > max(.002, x["physics"]["max_contact_penetration_m"]) + .002:
                reasons.append(f"penetration regression ep{eid}")
        return {"passed": not reasons, "reasons": reasons, "improvement": float(improvement),
                "minimum_improvement": min_improvement,
                "before_task_sr": before["replay_success_rate"], "after_task_sr": after["replay_success_rate"],
                "scope": "all input episodes, all source frames, all three views"}

    def export(self, head, output, *, videos=None):
        return export_episodes(head["bundle"], output, self.spec["export_episode_ids"],
                               controller_source=self.controller_source, videos=videos)
