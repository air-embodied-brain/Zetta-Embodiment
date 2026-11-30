"""Deterministic staged rollout runner, isolated from the legacy runner."""
import json
import os
from pathlib import Path
import sqlite3

from robots.arx.deployment.runner import RolloutRunner
from robots.arx.evolution_result import authoritative_success
from robots.arx.initialized_staging import residual
from scripts.characterization.stage_records import (
    encode, entry_goal, features, frames, load_spec, pre_release,
    rank, relative, transform,
)
from zetta.evolution.jsonio import atomic_write_json


class StageWorkflowRunner(RolloutRunner):
    def __init__(self, trial, output, job):
        super().__init__(trial, output)
        self.job = job
        self.spec = load_spec(os.environ["ARX_STAGE_LEARNING_SPEC"])
        self.entries = []
        self.staging_observations = []
        self.last_staging_result = None

    def geometry(self):
        self.collect()
        observed = self.snapshot["observation"]
        path = self.output / "private/gateway/journal.sqlite3"
        with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as db:
            data = db.execute("SELECT payload FROM records WHERE kind='rollout_geometry' ORDER BY sequence DESC LIMIT 1").fetchone()
        value = json.loads(data[0])
        if (value["step_index"], value["observation_id"]) != (observed["step_index"], observed["observation_id"]):
            raise ValueError("stale staging geometry")
        return value, frames(value["geometry"], self.spec)

    def save_stage(self, state, **detail):
        atomic_write_json(self.output / "stage_workflow.json",
                          {"state": state, "entries": self.entries,
                           "staging_observations": self.staging_observations,
                           "last_staging_result": self.last_staging_result, **detail}, overwrite=True)

    def move(self, goal):
        if self.counts.tool_attempts >= self.trial.runner_limits.max_tool_attempts:
            return False
        result = self.dispatch("arx.move_gripper_pose", {
            "gripper_pose_world": encode(goal), "motion_steps": 20,
            "max_joint_step_rad": self.spec.staging_max_joint_step_rad, "settling_steps": 5,
        }, "runner", {"rationale": "Clearance-checked native staging"})
        self.last_staging_result = result
        outcome = result.get("result") or {}
        return (result["status"] == "completed" and outcome.get("completion") == "plan_exhausted"
                and outcome.get("command_target_reached") is not False)

    def arrive(self, role, candidate):
        sample, f = self.geometry()
        goal = entry_goal(role, f, candidate["features"], self.spec)
        grasp = relative(f["g"], f["a"])
        base = f["r"]
        start = f["m"].copy()
        if role == "release":
            if not all(sample["geometry"]["stage_pen_finger_contacts"]):
                return None
            pos, angle = residual(f["m"], goal)
            pen_pos, pen_angle = residual(relative(f["b"], f["a"]), transform(candidate["features"]["b_a"]))
            if pos <= .002 and angle <= .01 and pen_pos <= .004 and pen_angle <= .025 and pre_release(f, self.spec):
                return sample, f
            # Keep the pen above the rim during the traverse. The native
            # planner screens every waypoint segment against scene proxies.
            floor = f["b"][2, 3] + self.spec.pen_half_length_m + .06
            height = max(start[2, 3], goal[2, 3], floor)
            raise_goal = start.copy()
            raise_goal[2, 3] = height
            traverse = start.copy()
            traverse[:2, 3] = goal[:2, 3]
            traverse[2, 3] = height
            # Prefer the shortest checked path when the staged approach
            # itself has clearance. A validation rejection writes no motion.
            if self.move(goal):
                waypoints = [None]
            elif (self.last_staging_result or {}).get("status") == "rejected":
                waypoints = [raise_goal, traverse, None]
            else:
                return None
        else:
            waypoints = [None]
        for waypoint in waypoints:
            for _ in range(8):
                sample, f = self.geometry()
                base_error = residual(f["r"], base)
                if base_error[0] > .002 or base_error[1] > .01:
                    return None
                if role == "release":
                    drift = residual(relative(f["g"], f["a"]), grasp)
                    if (not all(sample["geometry"]["stage_pen_finger_contacts"])
                            or drift[0] > self.spec.slip_m or drift[1] > self.spec.slip_rad):
                        return None
                target = waypoint if waypoint is not None else entry_goal(role, f, candidate["features"], self.spec)
                pos, angle = residual(f["m"], target)
                self.staging_observations.append({
                    "role": role, "candidate_id": candidate["candidate_id"],
                    "step": sample["step_index"], "observation_id": sample["observation_id"],
                    "target": encode(target), "actual": encode(f["m"]),
                    "position_error_m": pos, "rotation_error_rad": angle,
                    "grasp_drift": drift if role == "release" else None})
                if pos <= .002 and angle <= .01:
                    break
                if not self.move(target):
                    return None
            else:
                return None
        if role == "release":
            pos, angle = residual(relative(f["b"], f["a"]), transform(candidate["features"]["b_a"]))
            if pos > .004 or angle > .025 or not pre_release(f, self.spec):
                return None
        return sample, f

    def loop(self):
        for role in self.spec.stages:
            _, live = self.geometry()
            context = self.job.get("provenance", {}).get("context_id")
            candidates = [row for row in self.job["candidates"]
                          if not row.get("provenance") or row["provenance"]["context_id"] == context]
            if self.job["mode"] == "explore":
                candidates = [row for row in candidates if row["candidate_id"] == self.job["assigned"][role]]
            else:
                history = [row for row in self.job["history"]
                           if not row.get("provenance") or row["provenance"]["context_id"] == context]
                candidates = rank(role, live, candidates, history, self.spec)
            if not candidates:
                self.save_stage("insufficient_evidence", role=role)
                return "insufficient_evidence"
            for candidate in candidates[:4]:
                arrival = self.arrive(role, candidate)
                if arrival:
                    break
                # After a physical attempt, resampling a held grasp can hide
                # transport damage. Keep the failure attributed to staging.
                if role == "release":
                    break
            if not arrival:
                self.save_stage("staging_failed", role=role, candidate_id=candidate["candidate_id"])
                return "staging_failed"
            sample, f = arrival
            entry = {"schema_version": "arx.stage_entry.v1", "role": role,
                     "candidate_id": candidate["candidate_id"], "episode": self.job["episode"],
                     "attempt_id": f"{self.job['episode']}-{role}",
                     "entry_observation_id": sample["observation_id"], "entry_step": sample["step_index"],
                     "features": features(role, f, self.spec), "raw_geometry": sample["geometry"],
                     "proposed_features": candidate["features"], "success": None,
                     "provenance": self.job.get("provenance")}
            self.entries.append(entry)
            self.save_stage("running", role=role)
            requested = self.spec.contact_steps if role == "contact" else self.spec.release_steps
            steps = min(requested, self.snapshot["budget_remaining"]["steps"])
            if steps <= 0:
                self.save_stage("gateway_budget", role=role)
                return "gateway_budget"
            result = self.dispatch("arx.stage_vla", {"stage": role, "max_steps": steps}, "runner",
                                   {"rationale": "Execute the verified stage entry"})
            evidence = (result.get("result") or {}).get("stage_evidence")
            entry["exit"] = evidence
            expected = "grasp_held" if role == "contact" else "released_into_cup"
            if evidence and evidence["reason"] == expected:
                entry["success"] = True
            elif evidence and evidence["reason"] == "stage_timeout" and role == "contact":
                entry["success"] = False
            self.save_stage("stage_complete" if entry["success"] else "stage_stopped", role=role)
            if entry["success"] is not True:
                return evidence["reason"] if evidence else "stage_without_exit"
        # The VLA has exited. Advance only the held robot command briefly so
        # the independent task evaluator can finish its one-second dwell.
        for _ in range(2):
            self.collect()
            if self.snapshot["state"] == "ENDED":
                break
            steps = min(15, self.snapshot["budget_remaining"]["steps"])
            if steps <= 0 or self.counts.tool_attempts >= self.trial.runner_limits.max_tool_attempts:
                break
            result = self.dispatch("arx.hold", {"steps": steps}, "runner",
                                   {"rationale": "Measure task stillness after Release exit"})
            if result["status"] != "completed":
                break
        task_success = authoritative_success(self.output / "private/gateway/journal.sqlite3")
        self.entries[-1]["success"] = True if task_success is True else None
        self.save_stage("completed", task_success=task_success)
        return "stage_workflow_complete"

    def run(self):
        result = super().run()
        if result.status == "completed":
            success = authoritative_success(self.output / "private/gateway/journal.sqlite3")
            result = result.model_copy(update={"outcome": result.outcome.model_copy(update={"task_success": success})})
            atomic_write_json(self.output / "result.json", result.model_dump(), overwrite=True)
        return result
