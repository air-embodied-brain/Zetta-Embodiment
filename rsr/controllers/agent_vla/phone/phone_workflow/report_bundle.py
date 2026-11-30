"""Publish stage-aligned tables and stable-ID hypothesis/rule snapshots."""
import json
import time
from pathlib import Path

import numpy as np

from phone_workflow.batch import WORK, INSPECTION, read
from phone_workflow.evidence import trace, measure
from phone_workflow.review import format_table


def mm(vector):
    return "(" + ", ".join(f"{v*1000:.1f}" for v in vector) + ") mm"


def detailed_table(directory, results, rules):
    headers = ["Layout"]
    for title in ("Contact", "Release"):
        headers.append(f"{title} pre-stage")
        if rules:
            headers += [f"{title} check and intervention", f"{title} state at handback"]
        headers += [f"{title} interaction", f"{title} result"]
    headers.append("Final outcome")
    output = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for layout, r in results.items():
        if "contact_pre_step" not in r:
            output.append("| " + " | ".join([layout]+["Unobserved."]*(len(headers)-2)+["Setup failure."])+" |")
            continue
        rows = {m["step"]: m for row in trace(directory/layout) if (m := measure(row))}
        cells = [layout]
        for role in ("contact", "release"):
            pre = r[f"{role}_pre_step"]
            onset = r["contact_onset_step" if role=="contact" else "release_step"]
            pos = lambda m: m["hand_local"] if role=="contact" else m["bottom"]
            label = "jaw midpoint in the phone frame" if role=="contact" else "lower phone edge in the charger frame"
            cells.append("Stage not reached." if pre is None else
                         f"At obs-{pre} ({rows[pre]['time']:.2f} s, frame {pre}), the {label} was {mm(pos(rows[pre]))}.")
            if rules:
                a = [a for a in r["adjustments"] if a["stage"] == role]
                cells.append(" ".join(f"At obs-{x['before_obs']}, a pose adjustment returned {x['status']}." for x in a)
                             or "No adjustment requested.")
                cells.append(" ".join(f"At obs-{x['after_obs']}, the {label} was {mm(pos(rows[x['after_obs']]))}."
                                      for x in a if x["after_obs"] in rows)
                             or ("VLA continued unchanged." if not a else "No handback measurement."))
            if onset is None:
                cells.append("No qualifying interaction onset was observed.")
            else:
                m = rows[onset]
                act = "began closing on the approach" if role=="contact" else "began opening"
                cells.append(f"VLA {act} at obs-{onset} ({m['time']:.2f} s, frame {onset}) with the {label} at {mm(pos(m))}.")
            if role=="contact":
                cells.append(f"The phone lifted through {r['max_lift_mm']:.1f} mm."
                             if r["contact"]=="lifted" else f"No sustained lift occurred; max rise was {r['max_lift_mm']:.1f} mm.")
            else:
                end = r["final_lower_edge_in_charger_mm"]
                cells.append(f"The phone was {r['release']}; its final lower edge was {tuple(end)} mm in the charger frame.")
        cells.append(r["outcome"].capitalize() + ".")
        output.append("| " + " | ".join(cells) + " |")
    return "\n".join(output)+"\n"


def knowledge(snapshot, directory, implementation):
    directory.mkdir(parents=True, exist_ok=True)
    params = snapshot["parameters"]
    hyps, rules = [], []
    for i, (name, singular) in enumerate(snapshot["hypotheses"].items(),1):
        stage = singular["stage"]
        role = stage.lower()
        key = f"H{i:02d}"
        hyps.append(dict(id=key, stage=stage, failure_stage="Release",
                         risk=singular["statement"], evidence=singular["evidence"],
                         latest_review=singular.get("latest_review")))
        if not params[f"{role}_enabled"]:
            continue
        threshold = (f"Absolute phone-long-axis offset over {params['contact_limit_m']*1000:.0f} mm."
                     if role=="contact" else
                     f"Lower edge beyond charger Y {tuple(v*1000 for v in params['release_y_m'])} mm or more than "
                     f"{params['release_x_m']*1000:.0f} mm from phone-pad X center.")
        rules.append(dict(id=f"R{i:02d}", stage=stage, hypotheses=[key], intervention_type="adjustment",
                          check_timing=singular["check_timing"], risk_criterion=threshold,
                          action=singular["adjustment"], handback="Fresh VLA inference from the final committed pose after bound arx.move_eef completes.",
                          implementation=implementation))
    # JSON is a YAML 1.2 subset. Save in that subset to preserve exact values without an encoder dependency.
    for name, values in (("hypotheses",hyps),("rules",rules)):
        (directory/(name+".yaml")).write_text(json.dumps({name:values},indent=2)+"\n")


def publish():
    while True:
        inspect = WORK/"inspection.summary.json"
        first = WORK/"round-01.rules.json"
        target = WORK/"inspection.stage-table.md"
        if not target.exists() and inspect.is_file() and first.is_file():
            target.write_text("# ChargePhone inspection stage table\n\n"+detailed_table(INSPECTION,read(inspect),False))
            knowledge(read(first), WORK/"knowledge/inspection", "rules_round_01.py")
        for i in range(1,6):
            d = WORK/f"round-{i:02d}"
            receipt = d/"next_rules.json"
            target = d/"stage-tables.md"
            if receipt.is_file() and not target.exists():
                texts = ["# ChargePhone round stage tables", ""]
                for arm in ("pure", "rules"):
                    texts.append("## " + ("Pure VLA" if arm=="pure" else "Intervention + VLA") + "\n")
                    texts.append(detailed_table(d/arm,read(d/f"{arm}.summary.json"),arm=="rules"))
                target.write_text("\n".join(texts))
                knowledge(read(receipt), WORK/f"knowledge/after-round-{i:02d}",
                          f"rules_round_{i+1:02d}.py" if i<5 else "rules.py with round-05/next_rules.json")
        if (WORK/"complete.json").is_file() and (WORK/"round-05/stage-tables.md").is_file():
            return
        time.sleep(15)


if __name__ == "__main__":
    publish()
