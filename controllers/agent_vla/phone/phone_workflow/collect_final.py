"""Collect fresh ChargePhone rollouts using the reviewed Round 5 critic."""
import argparse
from importlib import import_module
import signal
from threading import Event

from phone_workflow import batch
from phone_workflow.evidence import cohort

CRITIC = "phone_workflow.rules_round_05:factory"
FINAL = batch.WORK / "round-05"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026111801)
    parser.add_argument("--gpus", type=int, nargs="+", default=batch.GPUS)
    parser.add_argument("--tag", default="phone-final-50")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.count < 1 or len(set(args.gpus)) != len(args.gpus) or set(args.gpus) - set(batch.GPUS):
        parser.error("set a positive count and use distinct GPUs from 0, 2, 4, 5, 6, 7")
    if args.tag in ("", ".", "..") or "/" in args.tag:
        parser.error("--tag must be a single directory name")

    frozen = batch.read(FINAL / "frozen.json")
    if frozen["critic"] != CRITIC:
        raise ValueError("Round 5 critic differs from the selected final review")
    for path, expected in frozen["sha256"].items():
        if batch.digest(batch.ROOT / path) != expected:
            raise ValueError(f"Frozen dependency changed: {path}")
    module, _, factory = CRITIC.partition(":")
    if not callable(getattr(import_module(module), factory)):
        raise ValueError(f"Invalid critic: {CRITIC}")
    sources = sorted(p.name for p in (batch.RUN / "phone").iterdir()
                     if p.is_dir() and p.name not in batch.HELD_OUT)
    if len(sources) != 8:
        raise ValueError(f"Expected eight fitting reset scenes, found {len(sources)}")
    out = batch.WORK / "collections" / args.tag
    if out.exists():
        raise FileExistsError(out)
    blocks = [min(10, args.count - first) for first in range(0, args.count, 10)]
    print(f"{args.count} rule+VLA rollouts on GPUs {args.gpus}, critic {CRITIC}, output {out}", flush=True)
    if args.dry_run:
        return 0

    out.mkdir(parents=True)
    batch.write(out / "collection.json", {"count": args.count, "seed": args.seed, "sources": sources,
                                          "block_sizes": blocks, **frozen})
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    results = []
    scores = {}
    for index, count in enumerate(blocks, 1):
        block = out / f"block-{index:02d}"
        block.mkdir()
        batch.plan_layouts(block, args.seed + index - 1, count=count)
        batch.run_arm(block, "rules", CRITIC, args.gpus, stop)
        for row in batch.read(block / "rules/batch_result.json"):
            results.append({"block": block.name, **row})
        scores.update({f"{block.name}/{episode}": score
                       for episode, score in cohort(block / "rules").items()})
        batch.write(out / "batch_result.json", results)
        batch.write(out / "scores.json", scores)
        if stop.is_set():
            return 130
    return int(len(results) != args.count or any(r["status"] != "completed" or r["exit_code"] for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
