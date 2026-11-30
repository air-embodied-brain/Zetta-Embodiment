"""Build and physically verify a raised-cosine replay of a successful v2 correction."""
import argparse
import hashlib
import json
import math
import random
import secrets
from pathlib import Path
import sqlite3

import numpy as np
from scipy.spatial.transform import Rotation
from robots.arx.control import ActionProcessor, as_action
from robots.arx.gateway.journal import Journal
from robots.arx.gateway.public import CAMERAS, ImageStore
from robots.arx.gateway.session_core import _json_value
from robots.arx.gateway.stage_clearance import BoundedStageKinematics, ClearanceCheck
from robots.arx.initialized_staging import residual
from scripts.characterization.characterize_heartbeat import load_steps
from scripts.characterization.heartbeat_records import HeartbeatSpec
from scripts.characterization.stage_records import contact_score_frame, frames, relative, transform
from zetta.evolution.jsonio import atomic_write_json


ARM = slice(7, 13)
OTHER = np.r_[0:7, 13]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tcp(solver, command):
    p, r, _ = solver.fk(command[ARM])
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, p
    return t


def blend_pose(frame, nominal, delta, progress):
    """Apply the measured local-frame correction with zero endpoint ramp speeds."""
    if not 0 <= progress <= 1:
        raise ValueError("ramp progress is outside its interval")
    weight = (1 - math.cos(math.pi * progress)) / 2
    target = relative(frame, nominal)
    target[:3, 3] += weight * delta[:3, 3]
    angle = Rotation.from_matrix(delta[:3, :3]).as_rotvec()
    target[:3, :3] = Rotation.from_rotvec(weight * angle).as_matrix() @ target[:3, :3]
    return frame @ target


def approach_interval(start, trigger, removed, length):
    if not all(type(value) is int for value in (start, trigger, removed, length)):
        raise ValueError("source step bounds must be integers")
    if not (0 <= start < trigger < trigger + removed < length - 1) or trigger - start < 3:
        raise ValueError("correction has insufficient approach or suffix")
    return range(start + 1, trigger + 1), range(trigger + 1, trigger + removed + 1)


def choose_merge_start(trigger, earliest, rng, validate):
    """Choose a safe anchor 30–60 source steps before pre-stage."""
    candidates = list(range(max(earliest, trigger - 60), trigger - 29))
    rng.shuffle(candidates)
    last_error = None
    for start in candidates:
        try:
            validate(start)
        except ValueError as error:
            last_error = error
        else:
            return start
    raise ValueError("no safe 30–60-step merge window before pre-stage") from last_error


def check_seam(solver, incoming, endpoint, correction_end, suffix, dt, cap):
    position, rotation = residual(tcp(solver, endpoint), tcp(solver, correction_end))
    joint = float(np.max(np.abs(endpoint[ARM] - correction_end[ARM])))
    velocity_jump = float(np.max(np.abs(
        (suffix[ARM] - endpoint[ARM]) - (endpoint[ARM] - incoming[ARM])
    )) / dt)
    if (position > .003 or rotation > .035 or joint > cap
            or np.max(np.abs(suffix[ARM] - endpoint[ARM])) > cap + 1e-6
            or velocity_jump > 2 * cap / dt + 1e-5):
        raise ValueError(f"exit seam pose {position:.5f} m / {rotation:.5f} rad, "
                         f"joint error {joint:.5f} rad, velocity jump {velocity_jump:.5f} rad/s "
                         f"exceeds tolerance (joint step cap {cap:.5f} rad)")
    return dict(position_m=position, rotation_rad=rotation, joint_rad=joint,
                velocity_jump_rad_s=velocity_jump)


def protect(role, actual, contacts, jaw, anchor, task):
    if len(contacts) != 2 or any(type(value) is not bool for value in contacts) or not np.isfinite(jaw):
        raise ValueError("missing measured jaw or finger-contact state")
    rack_position, rack_rotation = residual(actual["b"], anchor["b"])
    if rack_position > .003 or rack_rotation > .02:
        raise ValueError("rack moved in modified approach")
    if role == "contact":
        if any(contacts) or jaw > task.open_gripper_max or residual(actual["a"], anchor["a"])[0] > .004:
            raise ValueError("premature contact or pen movement in modified approach")
    else:
        drift = residual(relative(actual["g"], actual["a"]), relative(anchor["g"], anchor["a"]))
        if not all(contacts) or jaw < task.closed_gripper_min or drift[0] > task.slip_m or drift[1] > task.slip_rad:
            raise ValueError("held grasp slipped during modified release approach")


def load_source(rollout, journal):
    result = json.loads((rollout / "result.json").read_text())
    if result["status"] != "completed" or result["outcome"]["task_success"] is not True:
        raise ValueError("smooth replay requires a completed successful adjusted rollout")
    rows = list(load_steps(journal))
    if (len(rows) < 2 or not rows[-1][2]["environment_ended"]
            or rows[-1][3]["evaluation"]["evaluation"]["success"] is not True):
        raise ValueError("source journal lacks an authoritative terminal success")
    with sqlite3.connect(journal.resolve().as_uri() + "?mode=ro", uri=True) as db:
        receipts = [json.loads(payload) for payload, in db.execute(
            "SELECT payload FROM records WHERE kind='heartbeat_correction_receipt' ORDER BY sequence")]
    achieved = [receipt for receipt in receipts if receipt["decision"] == "achieved"]
    if not achieved:
        raise ValueError("source journal lacks an executed correction")
    correction_steps = set()
    trigger_steps = set()
    for row in achieved:
        trigger, removed = row["step_index"], row["executed_steps"]
        _, segment = approach_interval(0, trigger, removed, len(rows))
        if trigger in trigger_steps or trigger in correction_steps or correction_steps.intersection(segment):
            raise ValueError("overlapping correction windows")
        trigger_steps.add(trigger)
        if (row["role"] not in {"contact", "release"} or rows[trigger][0]["observation_id"] != row["observation_id"]
                or any(rows[i][1]["tool"] not in {"arx.heartbeat_correct", "arx.move_eef"} for i in segment)):
            raise ValueError("correction receipt does not match recorded command intervals")
        requests = {rows[i][1]["request_id"] for i in segment}
        if len(requests) != 1 or any(
                rows[i][1]["request_id"] in requests
                for i in range(1, len(rows)) if i not in segment):
            raise ValueError("correction receipt has an inconsistent write count")
        if any(not np.array_equal(as_action(rows[i][2]["command"])[OTHER],
                                  as_action(rows[trigger][2]["command"])[OTHER]) for i in segment):
            raise ValueError("removed correction changed a non-right-arm command")
        correction_steps.update(segment)
    if {i for i in range(1, len(rows)) if rows[i][1]["tool"] in {"arx.heartbeat_correct", "arx.move_eef"}} != correction_steps:
        raise ValueError("journal contains unverified correction writes")
    return rows, achieved


def plan(rows, receipts, solver, task, initial, max_step, dt, rng):
    requested = {i: as_action(row[1]["target"]).copy() for i, row in enumerate(rows) if i}
    original = np.asarray([initial, *(as_action(row[2]["command"]) for row in rows[1:])])
    desired = original.copy()
    removed, modified, seams = set(), {}, []
    earliest = 0
    for receipt in sorted(receipts, key=lambda row: row["step_index"]):
        trigger, count = receipt["step_index"], receipt["executed_steps"]
        role = receipt["role"]

        def validate(start):
            anchor = frames(rows[start][0]["geometry"], task)
            for index in range(start, trigger + 1):
                row, intent, _, measurement = rows[index]
                if index > start and intent["tool"] not in {"arx.heartbeat_vla", "arx.zeva"}:
                    raise ValueError("merge window crosses another operation")
                geometry = row["geometry"]
                state = measurement["measured_state"] if index else initial
                protect(role, frames(geometry, task), geometry["stage_pen_finger_contacts"],
                        state[13], anchor, task)

        start = choose_merge_start(trigger, earliest, rng, validate)
        interval, segment = approach_interval(start, trigger, count, len(rows))
        earliest = trigger + count + 1
        f_trigger = frames(rows[trigger][0]["geometry"], task)
        f_after = frames(rows[trigger + count][0]["geometry"], task)
        frame_of = (lambda f: contact_score_frame(f, task)) if role == "contact" else (lambda f: f["b"])
        before = relative(frame_of(f_trigger), f_trigger["m"])
        after = relative(frame_of(f_after), f_after["m"])
        # The first fixed Contact smoke used a legacy false public arrival
        # flag. Re-verify every receipt from measured poses and the commanded
        # endpoint, including those recorded after the flag was corrected.
        if (receipt["reason"] != "measured_arrival" or receipt["completion"] != "plan_exhausted"
                or receipt["last_committed_step"] != trigger + count):
            raise ValueError("correction receipt lacks a measured complete arrival")
        pos, angle = residual(transform(receipt["requested"]), f_after["m"])
        if pos > .003 or angle > .035:
            raise ValueError("measured correction arrival exceeds endpoint tolerances")
        for field, actual in (("start", f_trigger["m"]), ("actual", f_after["m"])):
            pos, angle = residual(transform(receipt[field]), actual)
            if pos > 1e-5 or angle > 1e-5:
                raise ValueError("correction poses do not match committed geometry")
        delta = np.eye(4)
        delta[:3, 3] = after[:3, 3] - before[:3, 3]
        delta[:3, :3] = after[:3, :3] @ before[:3, :3].T
        # Align the commanded splice after accounting for tracking lag. The
        # measured correction remains the source of the physical pose delta.
        def command_gripper(index, f):
            measured = as_action(rows[index][3]["measured_state"])
            tool = relative(f["r"] @ tcp(solver, measured), f["m"])
            return f["r"] @ tcp(solver, original[index]) @ tool, tool

        endpoint = trigger + count
        source_end, _ = command_gripper(endpoint, f_after)
        source_trigger, _ = command_gripper(trigger, f_trigger)
        trigger_frame = frame_of(f_trigger)
        predicted = relative(trigger_frame, blend_pose(trigger_frame, source_trigger, delta, 1.))
        splice = relative(frame_of(f_after), source_end)
        lag_pos, lag_angle = residual(predicted, splice)
        if lag_pos > .005 or lag_angle > .035:
            raise ValueError("correction tracking lag exceeds splice tolerance")
        delta[:3, 3] += splice[:3, 3] - predicted[:3, 3]
        delta[:3, :3] = (splice[:3, :3] @ predicted[:3, :3].T) @ delta[:3, :3]

        seed = original[start, ARM].astype(float)
        for index in interval:
            geom = rows[index][0]["geometry"]
            f = frames(geom, task)
            world, tcp_to_gripper = command_gripper(index, f)
            goal = blend_pose(frame_of(f), world, delta, (index - start) / (trigger - start))
            target = relative(f["r"], goal) @ np.linalg.inv(tcp_to_gripper)
            seed = solver.solve(seed, target[:3, 3], target[:3, :3])
            desired[index, ARM] = seed
            solver.fk(desired[index, ARM])
            if np.max(np.abs(desired[index, ARM] - desired[index - 1, ARM])) > max_step + 1e-6:
                raise ValueError("corrected approach exceeds the configured joint step limit")
            modified[index] = (role, start)
        correction_end = trigger + count
        entry_position, entry_rotation = residual(tcp(solver, desired[start]), tcp(solver, original[start]))
        entry_velocity_change = float(np.max(np.abs(
            desired[start + 1, ARM] - original[start + 1, ARM])) / dt)
        if entry_position > 1e-6 or entry_rotation > 1e-6 or entry_velocity_change > max_step / dt:
            raise ValueError("corrected trajectory exceeds entry seam pose or rate tolerance")
        seams.append(dict(role=role, source_start=start, source_trigger=trigger,
                          merge_lead_steps=trigger - start, removed_steps=list(segment), entry_position_m=entry_position,
                          entry_rotation_rad=entry_rotation, entry_velocity_change_rad_s=entry_velocity_change,
                          command_alignment_m=lag_pos, command_alignment_rad=lag_angle,
                          **check_seam(solver, desired[trigger - 1], desired[trigger],
                                       original[correction_end], original[correction_end + 1], dt, max_step)))
        removed.update(segment)
    return requested, desired, modified, removed, seams


def simulate(rows, receipts, execution, backend, output, report):
    env = backend.env
    task = backend.stage_spec
    solver = BoundedStageKinematics(execution.config.calibration.right.kinematics)
    clear = ClearanceCheck(task)
    reset = backend.reset()
    initial = as_action(reset.command)
    start_frames = frames(reset.geometry, task)
    source_reset = frames(rows[0][0]["geometry"], task)
    for name in start_frames:
        pos, angle = residual(start_frames[name], source_reset[name])
        if pos > .002 or angle > .02:
            raise ValueError(f"replay reset does not match source {name} frame")
    control = env.task.control
    dt = 1 / execution.config.policy_hz
    max_step = min(control.max_joint_delta, control.max_joint_step or math.inf)
    if control.arm_filter_alpha <= 0:
        raise ValueError("arm filter is not invertible")
    requested, desired, modified, removed, seams = plan(
        rows, receipts, solver, task, initial, max_step, dt, random.Random(report["merge_seed"]))
    report["seams"] = seams
    report["source_steps"] = len(rows) - 1
    report["scheduled_replay_steps"] = len(rows) - 1 - len(removed)
    preview = ActionProcessor(env.task, initial)
    applied, anchors, current = {}, {}, reset
    first_edit = min(modified)
    first_suffix = {max(seam["removed_steps"]) + 1 for seam in seams}
    for index, target in requested.items():
        if index in removed:
            continue
        if index in modified or (index in first_suffix and control.arm_filter_alpha != 1):
            target[ARM] = preview.previous[ARM] + (
                desired[index, ARM] - preview.previous[ARM]) / control.arm_filter_alpha
        # Check all raw and applied commands before the first replay write.
        raw = as_action(target)
        for j, (value, channel) in enumerate(zip(raw, execution.config.calibration.state_channels, strict=True)):
            if not channel.command_limits[0] - 1e-6 <= value <= channel.command_limits[1] + 1e-6:
                raise ValueError(f"replay target exceeds channel {j} limits at source step {index}")
        command, _ = preview.process(raw)
        if not np.allclose(command[OTHER], desired[index, OTHER], atol=1e-6, rtol=0):
            raise ValueError("smooth replay changed the source jaw or left-arm command")
        if not np.allclose(command[ARM], desired[index, ARM], atol=1e-5, rtol=0):
            raise ValueError("arm filter or suffix cannot reproduce the planned command")
        applied[index] = command
    journal = Journal(output / "journal.sqlite3")
    images = ImageStore(output / "public/images")

    def publish(index, commit):
        observation = f"obs-{index}"
        refs, _ = images.publish(commit.policy.images)
        journal.record("rollout_geometry", dict(observation_id=observation, step_index=index,
                       simulation_time_s=commit.simulation_time_s, geometry=commit.geometry))
        journal.record("ObservationPublished", dict(observation_id=observation, step_index=index,
                       simulation_time_s=commit.simulation_time_s, cameras=refs), public=True)
    try:
        if any(np.std(reset.policy.images[name]) < 1 for name in CAMERAS):
            raise ValueError("replay requires three rendered RGB camera streams")
        publish(0, reset)
        for replay_step, index in enumerate(applied, 1):
            if index in modified:
                role, anchor_step = modified[index]
                anchor = anchors.setdefault(anchor_step, frames(current.geometry, task))
                f = frames(current.geometry, task)
                protect(role, f, current.geometry["stage_pen_finger_contacts"], current.policy.state[13], anchor, task)
                clear(env, solver, f["r"], current.policy.state[ARM], [applied[index][ARM]])
            request_id = f"smooth-{replay_step}"
            journal.record("step_intent", dict(step=replay_step, source_step=index,
                           request_id=request_id, target=requested[index].tolist(), tool="heartbeat_smooth_replay"))
            current = backend.step(requested[index])
            journal.record("step_commit", dict(step=replay_step, source_step=index, request_id=request_id,
                           command=current.command.tolist(), geometry=current.geometry,
                           environment_ended=current.environment_ended))
            journal.record("private_evaluation", dict(step=replay_step, measured_state=current.policy.state.tolist(),
                           evaluation=_json_value(current.private_evaluation)))
            publish(replay_step, current)
            report["step_map"].append({"source": index, "replay": replay_step,
                                       "simulation_time_s": current.simulation_time_s})
            if not np.allclose(current.command, applied[index], atol=1e-6, rtol=0):
                raise ValueError("applied command diverged from checked replay plan")
            if index == first_edit - 1:
                source_state = as_action(rows[index][3]["measured_state"])
                if not np.allclose(current.policy.state, source_state, atol=.003, rtol=0):
                    raise ValueError("physical replay diverged before the first edited command")
            if index in modified:
                protect(role, frames(current.geometry, task), current.geometry["stage_pen_finger_contacts"],
                        current.policy.state[13], anchor, task)
            if current.environment_ended:
                break
        report["final_evaluation"] = _json_value(current.private_evaluation.get("evaluation", {}))
        report["task_success"] = report["final_evaluation"].get("success") is True
        if not report["task_success"] or not current.environment_ended:
            raise ValueError("independent replay evaluator did not pass")
        if not set(modified).issubset(row["source"] for row in report["step_map"]):
            raise ValueError("replay ended before all corrected intervals were verified")
        report["replay_verified"] = True
        report["training_admission"] = True
    finally:
        journal.close()
        report["replay_journal_sha256"] = sha(output / "journal.sqlite3")


def replay(rollout, spec_path, output, *, merge_seed=None):
    rollout = rollout.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(rollout):
        raise ValueError("smooth replay output must be outside its source rollout")
    output.mkdir(parents=True, exist_ok=False)
    source = rollout / "private/gateway/journal.sqlite3"
    trial_path = rollout / "private/trial.json"
    report = dict(schema_version="arx.vla.heartbeat.replay_receipt.v2", source_rollout=str(rollout),
                  source_journal_sha256=None, replay_verified=False, task_success=None,
                  training_admission=False, rejection_reason=None, step_map=[],
                  merge_seed=secrets.randbits(64) if merge_seed is None else merge_seed)
    backend = None
    try:
        report.update(source_journal_sha256=sha(source), trial_sha256=sha(trial_path), spec_sha256=sha(spec_path))
        rows, receipts = load_source(rollout, source)
        if sha(source) != report["source_journal_sha256"]:
            raise ValueError("source journal changed while being read")
        spec = HeartbeatSpec.model_validate_json(spec_path.read_bytes())
        trial = json.loads(trial_path.read_text())["environment"]
        from robots.arx.gateway.policy import load_policy_contract
        from robots.arx.gateway.stage_backend import StageBackend
        from robots.arx.pi05.execution import load_execution

        execution = load_execution(load_policy_contract(Path(trial["model_contract"])))
        backend = StageBackend(scene=Path(trial["scene"]), mapping=Path(trial["mapping"]),
                               task=Path(trial["task"]), seed=trial["seed"], backend="isaacsim",
                               stage_spec=spec.task, policy_execution=execution)
        simulate(rows, receipts, execution, backend, output, report)
    except Exception as exc:
        report["rejection_reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        atomic_write_json(output / "replay_receipt.json", report)
        if backend is not None:
            try:
                backend.close()
            finally:
                backend.shutdown_runtime()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--merge-seed", type=int, help="repeat randomized merge window selection")
    args = parser.parse_args()
    try:
        report = replay(args.rollout, args.spec, args.output, merge_seed=args.merge_seed)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

