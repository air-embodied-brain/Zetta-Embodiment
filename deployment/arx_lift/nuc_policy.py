"""Client for the existing ARX LIFT Pi0.5 supervisor on the NUC loopback."""
import argparse
from http.client import HTTPConnection
import json
import math
import signal
import sys
import time
import uuid

PROTOCOL = "arx.lift.agentic.v1"


def request(path, data=None, timeout=3):
    conn = HTTPConnection("127.0.0.1", 8767, timeout=timeout)
    try:
        conn.request("GET" if data is None else "POST", path,
                     body=None if data is None else json.dumps(data, allow_nan=False),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError("unexpectedly large policy response")
        result = json.loads(raw)
        if response.status != 200 or result.get("ok") is False:
            raise RuntimeError(result.get("message", f"HTTP {response.status}"))
        return result
    finally:
        conn.close()


def require_protocol():
    info = request("/agent/info")
    if info.get("protocol") != PROTOCOL or info.get("execution") != "existing_nuc_rtc_supervisor":
        raise RuntimeError("the NUC must run the compatible ARX policy supervisor")


def load(model, timeout):
    state = request("/state")
    entry = next((item for item in state["models"] if item["id"] == model), None)
    if not entry or not entry.get("ready") or entry.get("architecture") != "pi05":
        raise ValueError("select a ready Pi0.5 catalog ID from status")
    if state.get("active") or state.get("starting") or state.get("busy"):
        raise RuntimeError("finish the active NUC operation before loading")
    if state.get("model") == model and state.get("phase") == "ready":
        return state
    request("/load", {"model": model})
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = request("/state")
        if state.get("model") != model:
            raise RuntimeError("another client changed the selected model")
        if state.get("phase") == "error":
            raise RuntimeError(state.get("message", "model load failed"))
        if state.get("phase") == "ready" and not state.get("busy"):
            return state
        time.sleep(1)
    raise TimeoutError("model is still loading; check status on the NUC")


def ready_task(model, task):
    state = request("/state")
    if (state.get("phase") != "ready" or state.get("model") != model or state.get("architecture") != "pi05"
            or state.get("active") or state.get("starting") or state.get("busy")):
        raise RuntimeError("load the selected Pi0.5 model and finish any active operation")
    if task not in {entry["id"] for entry in state.get("loaded_tasks", [])}:
        raise ValueError("task does not belong to the loaded model")
    return state


def preview(model, task):
    ready_task(model, task)
    result = request("/agent/predict", {"model": model, "task": task}, timeout=75)
    observation = result["observation"]
    actions = result["actions"]
    if (result.get("protocol") != PROTOCOL or result.get("model") != model
            or result.get("motor_commands_sent") is not False
            or len(observation["state"]) != 17 or len(actions) != 50 or any(len(row) != 16 for row in actions)
            or set(observation["images"]) != {"head", "left_wrist", "right_wrist"}):
        raise RuntimeError("unexpected NUC prediction contract")
    return {"model": model, "task": task, "prompt": result["prompt"], "infer_ms": result["infer_ms"],
            "state": observation["state"], "action_shape": [50, 16], "actions": actions,
            "camera_frames": {name: value.get("frame") for name, value in observation["images"].items()},
            "motor_commands_sent": False}


def run(model, task, arms, seconds, *, confirmed, record=False):
    if confirmed is not True or not .05 <= seconds <= 600:
        raise ValueError("physical execution needs confirmation and a bounded duration")
    state = ready_task(model, task)
    if not state.get("realtime_ready") or state.get("action_horizon") != 50 or state.get("control_hz") != 20:
        raise RuntimeError("NUC policy is outside the validated Pi0.5 execution contract or latency budget")
    run_id = str(uuid.uuid4())
    # The supervisor handles fresh feedback, position mode, RTC, SDK limits, and exit.
    # An ambiguous start response receives no heartbeat and is never retried.
    started = request("/agent/start", {
        "run_id": run_id, "model": model, "task": task, "active_arms": arms,
        "confirmed": True, "max_steps": math.ceil(seconds * 20), "max_duration_s": seconds,
        "auto_body_pose": False, "record_rollout": record,
    }, timeout=.4)
    if started.get("protocol") != PROTOCOL or started.get("run_id") != run_id:
        raise RuntimeError("unexpected execution session")
    lease = {"session": started["session"]}
    try:
        next_state = 0.0
        deadline = time.monotonic() + 60 + seconds
        while time.monotonic() < deadline:
            if time.monotonic() >= next_state:
                outcome = request("/agent/state", lease, timeout=.20)
                if outcome.get("ended"):
                    return outcome
                next_state = time.monotonic() + 1
            try:
                request("/agent/heartbeat", lease, timeout=.20)
            except RuntimeError:
                outcome = request("/agent/state", lease, timeout=.20)
                if outcome.get("ended"):
                    return outcome
                raise
            time.sleep(.15)
        raise TimeoutError("run exceeded its startup and execution budget")
    finally:
        try:
            request("/agent/stop", lease, timeout=2)
        except Exception as exc:
            print(f"Stop acknowledgement unavailable: {exc}. Heartbeats have ceased.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    loader = commands.add_parser("load")
    loader.add_argument("--model", required=True)
    loader.add_argument("--timeout", type=int, default=900)
    predictor = commands.add_parser("preview")
    executor = commands.add_parser("run")
    for command in (predictor, executor):
        command.add_argument("--model", required=True)
        command.add_argument("--task", required=True)
    executor.add_argument("--arms", choices=("left", "right", "both"), required=True)
    executor.add_argument("--seconds", type=float, required=True)
    executor.add_argument("--record-rollout", action="store_true")
    executor.add_argument("--confirm-on-robot", action="store_true",
                          help="confirm the task area is clear and the robot is prepared for physical motion")
    args = parser.parse_args()
    if args.command == "run":
        if not args.confirm_on_robot or not .05 <= args.seconds <= 600:
            parser.error("run requires --confirm-on-robot and a duration between 0.05 and 600 s")
        if not sys.stdin.isatty():
            parser.error("physical execution requires a local interactive operator")
        if input(f"Type {args.task} to start physical motion: ").strip() != args.task:
            parser.error("task confirmation did not match")
        def terminate(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, terminate)
    require_protocol()
    if args.command == "status":
        result = request("/state")
    elif args.command == "load":
        result = load(args.model, args.timeout)
    elif args.command == "preview":
        result = preview(args.model, args.task)
    else:
        arms = ["left", "right"] if args.arms == "both" else [args.arms]
        result = run(args.model, args.task, arms, args.seconds, confirmed=True, record=args.record_rollout)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
