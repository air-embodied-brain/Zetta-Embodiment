"""Show per-phase scores and live committed steps for this workspace only."""
import json
from pathlib import Path
import sqlite3


ROOT = Path(__file__).resolve().parent
INSPECTION = ROOT.parent / "runs/pi05_multitask_v14_replay7_step1800/rollouts/wipe/inspection"


def inspection_row(episode):
    journal = episode / "private/gateway/journal.sqlite3"
    result = episode / "result.json"
    data = {"phase": episode.name, "status": "starting", "step": 0}
    if result.exists():
        contents = json.loads(result.read_text())
        data["status"] = contents["status"]
        data["success"] = contents["outcome"]["task_success"]
    if journal.exists():
        try:
            with sqlite3.connect(f"file:{journal}?mode=ro", uri=True) as conn:
                r = conn.execute(
                    "SELECT payload FROM records WHERE kind='private_evaluation' ORDER BY sequence DESC LIMIT 1"
                ).fetchone()
        except sqlite3.DatabaseError:
            return data
        if r:
            entry = json.loads(r[0])
            if data["status"] == "starting":
                data["status"] = "running"
            data["step"] = entry["step"]
            data["ink_remaining"] = entry["evaluation"]["evaluation"]["criteria"]["ink_remaining_fraction"]
    return data


def describe(prefix, root):
    for episode in sorted(p for p in root.iterdir() if p.is_dir()):
        row = inspection_row(episode)
        ink = f'{row["ink_remaining"]:.1%}' if "ink_remaining" in row else "unknown"
        outcome = ("pass" if row["success"] else "fail") if row.get("success") is not None else ""
        print(prefix, row["phase"], row["status"], row["step"], ink, outcome)


def main():
    if INSPECTION.is_dir():
        describe("inspect", INSPECTION)
    for root in sorted(p for p in ROOT.glob("round-[0-9][0-9]") if p.is_dir()):
        for arm in ("pure", "rule"):
            attempt = root / "results" / "wipe" / arm
            if attempt.exists():
                describe(f"{root.name}/{arm}", attempt)
        if (root / "review.md").is_file():
            print(root.name, "review saved")


if __name__ == "__main__":
    main()
