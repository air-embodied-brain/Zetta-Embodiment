"""Run one explicitly opted-in PickUpPen heartbeat v2 Isaac trial."""
import argparse
import json
import os
from pathlib import Path
import shutil

from robots.arx.deployment.contracts import EXIT_CODES, Trial
from robots.arx.deployment.heartbeat_workflow import HeartbeatWorkflowRunner
from robots.arx.evolution_result import authoritative_success
from robots.arx.contracts import load_task_manifest
from scripts.deployment.run_arx_evolution_rollout import _render_policy_views
from zetta.evolution.jsonio import atomic_write_json


class IsolatedHeartbeatRunner(HeartbeatWorkflowRunner):
    gateway_module = "scripts.deployment.serve_arx_heartbeat_gateway"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sim-backend", choices=("isaacsim",), default="isaacsim")
    parser.add_argument("--render-side-front", choices=("none", "left", "right"), default="right")
    parser.add_argument("--no-render-videos", action="store_true")
    args = parser.parse_args()
    args.video_fps = 20
    mode = os.environ.get("ARX_HEARTBEAT_V2_MODE")
    rule = os.environ.get("ARX_HEARTBEAT_V2_RULE")
    critic = os.environ.get("ARX_HEARTBEAT_V2_CRITIC")
    if ((not os.environ.get("ARX_HEARTBEAT_V2_SPEC") and mode != "critic") or mode not in {"shadow", "handoff", "correct", "critic"}
            or (mode == "correct") != bool(rule) or (mode == "critic") != bool(critic)):
        parser.error("heartbeat v2 requires a spec and explicit mode with its matching rule or critic")
    if any(os.environ.get(key) for key in (
            "ARX_STAGE_LEARNING_JOB", "ARX_STAGE_LEARNING_SPEC", "ARX_ENABLE_NATIVE_STAGING")):
        parser.error("heartbeat v2 and v1 are separate entry points")
    trial = Trial.model_validate_json(args.trial_config.read_bytes())
    if (trial.mode != "baseline" or trial.agent or trial.candidate or trial.environment.privileged
            or trial.environment.calibration):
        parser.error("heartbeat v2 requires a baseline trial without an agent, critic, or alternate calibration")
    output = args.output.resolve()
    if output.exists():
        parser.error("output must be a new attempt directory")
    from robots.arx.arm_control import ARM_CONTROL_ENV

    for variable in (*ARM_CONTROL_ENV.values(), "ARX_ISAAC_SIDE_VIDEO", "ARX_ARM_TRACKING_PATH",
                     "ARX_SYNC_SETTLED_RESET", "ARX_ISAAC_NO_CAMERAS", "ARX_ISAAC_PHYSICS_ONLY"):
        os.environ.pop(variable, None)
    os.environ.update(ARX_SIM_BACKEND="isaacsim", ARX_ISAAC_MOTION_BLUR_SECONDS="0",
                      ARX_RENDER_TIMING_PATH=str(output / "render_timings.jsonl"))
    if args.render_side_front != "none":
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            bundled = Path("/home/user/miniconda3/envs/zetta-mujoco/lib/python3.10/"
                           "site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2")
            ffmpeg = str(bundled) if bundled.is_file() else None
        if ffmpeg is None:
            parser.error("external recording requires ffmpeg")
        os.environ["ARX_ISAAC_SIDE_VIDEO"] = json.dumps({
            "output": str(output / "rollout_video/external_side_front.mp4"), "fps": args.video_fps,
            "resolution": [640, 360], "side": args.render_side_front,
            "eye": None, "target": None, "ffmpeg": ffmpeg})
    runner = IsolatedHeartbeatRunner
    if os.environ.get("ARX_HEARTBEAT_EXPERIMENT_V3") == "1":
        from robots.arx.deployment.heartbeat_v3_workflow import V3WorkflowRunner

        class IsolatedV3Runner(V3WorkflowRunner):
            gateway_module = IsolatedHeartbeatRunner.gateway_module

        runner = IsolatedV3Runner
    result = runner(trial, output).run()
    if result.status == "completed":
        success = authoritative_success(output / "private/gateway/journal.sqlite3")
        result = result.model_copy(update={
            "outcome": result.outcome.model_copy(update={"task_success": success,
                "evaluator_id": load_task_manifest(trial.environment.task).success["evaluator"]})})
        atomic_write_json(output / "result.json", result.model_dump(), overwrite=True)
    _render_policy_views(output, args)
    print(json.dumps({"result_path": str(output / "result.json"), "attempt_id": result.attempt_id}))
    return EXIT_CODES[result.status]


if __name__ == "__main__":
    raise SystemExit(main())

