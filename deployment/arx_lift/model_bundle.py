"""Export a Pi0.5 policy and publish it to the existing ARX NUC model catalog."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

CONTRACT = {"architecture": "pi05", "state_dim": 17, "action_dim": 16, "action_horizon": 50, "fps": 20}
REQUIRED = ("MODEL_INFO.json", "params/_METADATA", "params/manifest.ocdbt", "assets/lift/norm_stats.json")
MANIFEST = "bundle_manifest.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def inventory(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"unexpected link or special file: {path}")
        if path.is_file() and path != root / MANIFEST:
            files[path.relative_to(root).as_posix()] = path.stat().st_size
    return files


def check_model(root):
    for name in REQUIRED:
        path = root / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"checkpoint file is missing or empty: {path}")
    info = read_json(root / "MODEL_INFO.json")
    if any(info.get(key) != value for key, value in CONTRACT.items()) or info.get("weight_type", "full") != "full":
        raise ValueError("expected a full Pi0.5 LIFT checkpoint (state17, EEF16, horizon50, 20 Hz)")
    rtc, delay = info.get("rtc_trained"), info.get("rtc_training_max_delay")
    if type(rtc) is not bool or type(delay) is not int or delay != (10 if rtc else 0):
        raise ValueError("the current NUC runtime accepts RTC max delay 10 or non-RTC max delay 0")
    tokenizer_hash = info.get("tokenizer_sha256", "")
    if not isinstance(tokenizer_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", tokenizer_hash):
        raise ValueError("missing training tokenizer SHA256")
    name = info.get("model", "")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,126}", name):
        raise ValueError("model name cannot be used as a NUC catalog ID")
    tasks = info.get("tasks")
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= 64:
        raise ValueError("checkpoint needs trained task IDs and instructions")
    seen = set()
    for task in tasks:
        if not isinstance(task, dict):
            raise ValueError("invalid deployment task entry")
        task_id, prompt = task.get("id", ""), task.get("prompt", "")
        if (not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", task_id)
                or task_id == "custom" or task_id in seen):
            raise ValueError("invalid or duplicate deployment task ID")
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 300:
            raise ValueError("invalid training prompt")
        if "active_arms" in task and task["active_arms"] not in (["left"], ["right"], ["left", "right"]):
            raise ValueError("invalid active arm selection in checkpoint")
        seen.add(task_id)
    stats = read_json(root / "assets/lift/norm_stats.json")["norm_stats"]
    for key, dimension in (("state", 17), ("actions", 16)):
        low, high = stats[key]["q01"], stats[key]["q99"]
        if len(low) != dimension or len(high) != dimension or any(
                not (math.isfinite(a) and math.isfinite(b) and a < b) for a, b in zip(low, high)):
            raise ValueError(f"invalid {key} normalization")
    return info


def export(checkpoint, output):
    checkpoint = checkpoint.resolve(strict=True)
    output = output.resolve()
    if output.exists() or checkpoint in output.parents:
        raise ValueError("export needs a new directory outside the source checkpoint")
    info = check_model(checkpoint)
    selected = ["MODEL_INFO.json", "params", "assets/lift/norm_stats.json"]
    selected += [name for name in ("initial_body_poses", "initial_body_states_sdk.json")
                 if (checkpoint / name).exists()]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as scratch:
        stage = Path(scratch) / "bundle"
        stage.mkdir()
        for name in selected:
            source, target = checkpoint / name, stage / name
            for component in (source, *source.parents):
                if component == checkpoint:
                    break
                if component.is_symlink():
                    raise ValueError(f"checkpoint contains a symbolic link: {component}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                inventory(source)
                shutil.copytree(source, target)
            else:
                shutil.copyfile(source, target)
        check_model(stage)
        write_json(stage / MANIFEST, {"schema": "rsr.arx-lift.policy-bundle.v1", "model": info["model"],
                                     "files": inventory(stage)})
        stage.rename(output)
    return output


def install(bundle, models, tokenizer, *, move=False):
    bundle = bundle.resolve(strict=True)
    models = models.resolve(strict=True)
    if not models.is_dir() or bundle == models or bundle in models.parents or models in bundle.parents:
        raise ValueError("use a staging source outside the model catalog")
    transferred = inventory(bundle)
    info = check_model(bundle)
    if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != info["tokenizer_sha256"]:
        raise ValueError("the NUC policy tokenizer differs from the training tokenizer")
    manifest = read_json(bundle / MANIFEST)
    expected = manifest.get("files")
    if (manifest.get("schema") != "rsr.arx-lift.policy-bundle.v1" or manifest.get("model") != info["model"]
            or transferred != expected or "TRANSFER_VERIFIED.json" in expected):
        raise ValueError("bundle file inventory or byte counts do not match the export")
    output = models / info["model"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    receipt = {"status": "passed", "method": "file inventory, byte lengths and checkpoint metadata",
               "file_count": len(expected), "total_bytes": sum(expected.values())}
    if move:
        if bundle.stat().st_dev != models.stat().st_dev:
            raise ValueError("--move requires staging on the same filesystem as the model catalog")
        marker = bundle / "TRANSFER_VERIFIED.json"
        try:
            write_json(marker, receipt)
            bundle.rename(output)
        except BaseException:
            if marker.exists():
                marker.unlink()
            raise
        return output
    with tempfile.TemporaryDirectory(dir=models, prefix=".incoming-rsr-") as scratch:
        stage = Path(scratch) / "model"
        shutil.copytree(bundle, stage)
        if inventory(stage) != expected:
            raise ValueError("the staged NUC copy differs from the bundle inventory")
        write_json(stage / "TRANSFER_VERIFIED.json", receipt)
        stage.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    exporter = commands.add_parser("export")
    exporter.add_argument("--checkpoint", required=True, type=Path)
    exporter.add_argument("--output", required=True, type=Path)
    receiver = commands.add_parser("install")
    receiver.add_argument("--bundle", required=True, type=Path)
    receiver.add_argument("--models", type=Path, default=Path.home() / "chenfu/models")
    receiver.add_argument("--tokenizer", type=Path, default=Path.home() / "chenfu/pi05-runtime/paligemma_tokenizer.model")
    receiver.add_argument("--move", action="store_true", help="publish staging in place on the same filesystem")
    args = parser.parse_args()
    if args.command == "export":
        print(export(args.checkpoint, args.output))
    else:
        print(install(args.bundle, args.models, args.tokenizer, move=args.move))


if __name__ == "__main__":
    main()
