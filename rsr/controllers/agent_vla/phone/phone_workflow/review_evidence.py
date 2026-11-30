"""Extract observations for a human or agent review of one completed round."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from phone_workflow.batch import WORK, read
from phone_workflow.evidence import trace, measure
from phone_workflow.report_bundle import detailed_table


def mm(v):
    return "(" + ", ".join(f"{x * 1000:.0f}" for x in v) + ")"


def evidence(d, arm):
    stages = read(d / f"{arm}.summary.json")
    runs = d / arm
    print(arm, Counter(row["outcome"] for row in stages.values()))
    for key, result in stages.items():
        r = list(map(measure, trace(runs / key)))
        if len(r) < 2 or "contact_pre_step" not in result:
            print(key, "unscored")
            continue
        at = {m["step"]: m for m in r}
        close = result["contact_onset_step"]
        open_ = result["release_step"]
        lift = result["lift_step"]
        last = r[-1]
        close_state = at[close] if close is not None else at[result["contact_pre_step"]]
        contact_rows = [m for m in r if close is not None and close <= m["step"] <= close + 18]
        longest_slip = None
        if lift is not None:
            held_interval = [m for m in r if lift <= m["step"] <= (open_ if open_ is not None else last["step"])]
            longest_slip = max((np.linalg.norm(m["hand_local"] - at[lift]["hand_local"]) for m in held_interval), default=0)
        print(f"{key} {result['outcome']}, close {close} at {mm(close_state['hand_local'])}, "
              f"contact {Counter(tuple(m['contacts']) for m in contact_rows)}, "
              f"lift {lift}/{result['max_lift_mm']:.0f} mm, "
              f"open {open_}, lower edge "
              f"{result['release_pre_lower_edge_in_charger_mm']}→{result['final_lower_edge_in_charger_mm']}, "
              f"tilt at opening {np.degrees(np.arccos(at[open_]['axis_z'])):.0f}°"
              if open_ is not None else
              f"{key} {result['outcome']}, close {close} at {mm(close_state['hand_local'])}, "
              f"contact {Counter(tuple(m['contacts']) for m in contact_rows)}, "
              f"lift {lift}/{result['max_lift_mm']:.0f} mm, no opening, "
              f"end lower edge {result['final_lower_edge_in_charger_mm']}")
        if longest_slip is not None:
            print(f"    Relative hand–phone change after lift {longest_slip*1000:.0f} mm (includes separation if released).")
        for a in result["adjustments"]:
            if a["stage"] == "contact":
                feature = f"{a['before_phone_frame_mm']}→{a['after_phone_frame_mm']} mm"
                stage_obs = close
            else:
                feature = f"{a['before_bottom_charger_mm']}→{a['after_bottom_charger_mm']} mm"
                stage_obs = open_
                before, after = at[a["before_obs"]], at[a["after_obs"]]
                tilt_before = np.degrees(np.arccos(before["axis_z"]))
                tilt_after = np.degrees(np.arccos(after["axis_z"]))
                feature += f"; tilt {tilt_before:.0f}→{tilt_after:.0f}°"
            delta = stage_obs - a["after_obs"] if stage_obs is not None else None
            print(f"    {a['stage']} {a['status']}/{a['completion']} obs-{a['before_obs']}→{a['after_obs']}, "
                  f"feature {feature}, handback to onset {delta} steps")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("round_number", type=int, choices=range(1, 6))
    args = p.parse_args()
    d = WORK / f"round-{args.round_number:02d}"
    report = ["# ChargePhone reviewed stage tables", ""]
    for arm in ("pure", "rules"):
        evidence(d, arm)
        report += [("## Pure VLA" if arm == "pure" else "## Rule + VLA"), "",
                   detailed_table(d / arm, read(d / f"{arm}.summary.json"), arm == "rules")]
    path = d / "stage-tables.md"
    if not path.exists():
        path.write_text("\n".join(report))


if __name__ == "__main__":
    main()
