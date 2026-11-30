"""Complete ChargePhone inspection and five reviewed exploration rounds."""
from pathlib import Path
import subprocess
import sys
import time

from phone_workflow.batch import HELD_OUT, INSPECTION, WORK, read, write
from phone_workflow.evidence import cohort
from phone_workflow.review import document, format_table

INITIAL = {
    "contact_enabled": True, "contact_limit_m": .025,
    "release_enabled": True, "release_y_m": [-.027, .008], "release_x_m": .029,
    "speed_m_s": .028,
}


def wait_for(path, timeout):
    deadline = time.monotonic() + timeout
    while not path.is_file():
        if time.monotonic() > deadline:
            raise TimeoutError(f"Expected completion receipt missing: {path}")
        time.sleep(10)


def main():
    batch = INSPECTION / "batch_result.json"
    probe = WORK / "live-tool-probe/rules/L01/heartbeat_handoffs.json"
    print(f"Waiting for {batch}", flush=True)
    wait_for(batch, 2300)
    wait_for(probe, 700)
    handoff = read(probe)
    if not any(a["correction"]["status"] == "completed" and
               (a["correction"].get("result") or {}).get("completion") == "plan_exhausted" for a in handoff):
        raise RuntimeError("Live move_eef qualification failed")
    wait_for(WORK / "live-tool-probe/rules/batch_result.json", 1200)
    initial = cohort(INSPECTION)
    if len(initial) != 10 or sum(row["outcome"] in ("success", "failure") for row in initial.values()) < 8:
        raise RuntimeError("The inspection cohort lacks sufficient scored episodes")
    write(WORK/"inspection.summary.json", initial)
    (WORK/"inspection.md").write_text(
        "# ChargePhone inspection\n\nLayout IDs 090 and 100 are described here and reserved from exploration fitting.\n\n"
        + format_table(initial, "Initial pure VLA"))
    snapshot = dict(parameters=INITIAL, hypotheses=read(WORK/"initial_hypotheses.json"))
    reports = {}
    for round_number in range(1,6):
        name = f"round-{round_number:02d}"
        stem = f"rules_round_{round_number:02d}"
        rule_data = WORK / f"{name}.rules.json"
        write(rule_data, snapshot)
        (WORK/f"{stem}.py").write_text(
            "from pathlib import Path\nfrom phone_workflow.rules import from_snapshot\n\n"
            "def factory():\n"
            f"    return from_snapshot(Path(__file__).with_name('{rule_data.name}'))\n")
        print(f"{name} launching with {snapshot['parameters']}", flush=True)
        subprocess.run([sys.executable, "-u", "-m", "phone_workflow.batch", "--round",
                        str(round_number), "--critic", f"phone_workflow.{stem}:factory"], check=True)
        output = WORK / name
        pure = read(output / "pure.summary.json")
        rules = read(output / "rules.summary.json")
        snapshot, report = document(output, pure, rules, snapshot)
        write(output / "next_rules.json", snapshot)
        reports[name] = report
        write(WORK / "progress.json", reports)
        print(f"{name} reviewed {report}", flush=True)
    write(WORK/"complete.json", {"status":"completed", "rounds": reports})


if __name__ == "__main__":
    main()
