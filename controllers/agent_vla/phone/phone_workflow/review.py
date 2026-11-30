"""Write aligned per-stage tables and revise rule parameters after each cohort."""
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np


def format_table(entries, heading, rules=False):
    extra_h = " | Intervention and measured pre-stage change" if rules else ""
    extra_s = " | ---" if rules else ""
    lines = [f"## {heading}", "",
        f"| Layout | Contact pre-stage | Contact result | Release pre-stage | Release result | Final outcome{extra_h} |",
        f"| --- | --- | --- | --- | --- | ---{extra_s} |"]
    def point(value):
        return "(" + ", ".join(str(v) for v in value) + ") mm"
    for episode, r in entries.items():
        if "contact_pre_step" not in r:
            lines.append(f"| {episode} | Reset or execution setup failed. | Unscored. | Unobserved. | Unscored. | Setup failure.{' | Unobserved.' if rules else ''} |")
            continue
        check = r.get("contact_onset_step")
        c = (f"At obs-{r['contact_pre_step']}, the jaw midpoint was "
             f"{point(r['contact_pre_hand_in_phone_mm'])} in the phone frame"
             + (" at closest approach." if check is None else " before the close."))
        outcome = (f"The phone lifted {r['max_lift_mm']} mm and was carried."
                   if r["contact"] == "lifted" else
                   f"No sustained grasp lifted the phone; maximum rise was {r['max_lift_mm']} mm.")
        pre_release = ("Release was not reached." if r["release_pre_step"] is None else
            f"At obs-{r['release_pre_step']}, the phone bottom was {point(r['release_pre_lower_edge_in_charger_mm'])} "
            f"in the charger frame with tilt {np.degrees(np.arccos(r['release_pre_axis_z'])):.0f}° from vertical.")
        final = (f"The phone stayed seated at {point(r['final_lower_edge_in_charger_mm'])}."
                 if r["release"] == "retained on phone pad" else
                 f"The phone was not retained on the pad; the final lower edge was {point(r['final_lower_edge_in_charger_mm'])}.")
        operations = ""
        if rules:
            ms = []
            for a in r["adjustments"]:
                if a["stage"] == "release":
                    feature = (f"phone bottom in charger frame changed from "
                               f"{point(a['before_bottom_charger_mm'])} to {point(a['after_bottom_charger_mm'])}")
                else:
                    feature = (f"jaw midpoint in phone frame changed from "
                               f"{point(a['before_phone_frame_mm'])} to {point(a['after_phone_frame_mm'])}")
                ms.append(f"{a['stage']} {a['status']} obs-{a['before_obs']}→{a['after_obs']}; {feature}.")
            operations = " | " + (" ".join(ms) or "No adjustment requested.")
        lines.append(f"| {episode} | {c} | {outcome} | {pre_release} | {final} | {r['outcome'].capitalize()}.{operations} |")
    return "\n".join(lines) + "\n"


def review(pure, rules, snapshot):
    next_snapshot = deepcopy(snapshot)
    settings = next_snapshot["parameters"]
    counts = dict(pure=dict(Counter(r["outcome"] for r in pure.values())),
                  rules=dict(Counter(r["outcome"] for r in rules.values())))
    revisions = []
    for role, hypothesis_id in (("contact", "contact_end_load"), ("release", "release_edge_outside_tray")):
        metric = "before_phone_frame_mm" if role == "contact" else "before_bottom_charger_mm"
        after_metric = metric.replace("before_", "after_", 1)
        events = [a for r in rules.values() for a in r.get("adjustments", []) if a["stage"] == role]
        executed = [a for a in events if a["status"] == "completed" and a["completion"] == "plan_exhausted"]
        def error(p):
            if role == "contact":
                return abs(p[1])
            return float(np.linalg.norm(np.array(p[:2]) - [-38., -12.]))
        gains = [error(a[metric]) - error(a[after_metric]) for a in executed]
        progress = sum(delta >= 2 for delta in gains)
        target_results = [r for r in rules.values() if any(a in executed for a in r.get("adjustments", []))]
        outcome_count = sum(r["outcome"] == "success" for r in target_results)
        all_success = counts["rules"].get("success", 0)
        base_success = counts["pure"].get("success", 0)
        failures = [r for r in pure.values() if r["outcome"] == "failure"]
        if role == "contact":
            detectable = [r for r in failures if r["contact"] != "lifted"
                          and abs(r["contact_pre_hand_in_phone_mm"][1]) > settings["contact_limit_m"]*1000]
        else:
            detectable = [r for r in failures if (pre := r["release_pre_lower_edge_in_charger_mm"])
                          and (pre[1] < settings["release_y_m"][0]*1000 or pre[1] > settings["release_y_m"][1]*1000)]
        x = dict(stage=role, requests=len(events), completed=len(executed),
                 measured_toward_target=progress, triggered_successes=outcome_count,
                 pure_failures_with_out_of_band_stage_state=len(detectable),
                 median_error_reduction_mm=float(np.median(gains)) if gains else None)
        hypothesis = next_snapshot["hypotheses"][hypothesis_id]
        hypothesis["latest_review"] = x
        if len(executed) >= 3 and progress == 0 and all_success < base_success:
            settings[f"{role}_enabled"] = False
            x["change"] = "Removed the live rule after repeated completed motions failed to reduce the diagnosed feature and the rule cohort lost successes. Keep the physical mechanism unconfirmed."
        elif len(executed) >= 2 and progress >= 2 and all_success >= base_success:
            x["change"] = "Keep the rule. The measured pose shifted toward the target, and aggregate task success held or improved."
        elif not executed and detectable and settings[f"{role}_enabled"]:
            if role == "contact":
                old = settings["contact_limit_m"]
                settings["contact_limit_m"] = max(.016, old-.003)
                x["change"] = f"Widen risk coverage from {old*1000:.0f} to {settings['contact_limit_m']*1000:.0f} mm after missed approaches."
            else:
                old = settings["release_y_m"]
                settings["release_y_m"] = [min(-.018, old[0] + .003), max(.006, old[1] - .003)]
                x["change"] = "Widen release risk coverage toward the retained poses; observed failed release positions fell outside the preceding band without confirmed live correction."
        else:
            x["change"] = "Keep rule frozen for another cohort. Compare timing and pose changes again because this cohort has limited or mixed intervention evidence."
        revisions.append(x)
    return counts, revisions, next_snapshot


def document(directory, pure, rules, snapshot):
    counts, revisions, next_snapshot = review(pure, rules, snapshot)
    path = directory / "review.md"
    lines = ["# ChargePhone exploration review", "",
             f"Pure VLA outcomes {counts['pure']}. Rule + VLA outcomes {counts['rules']}.",
             "", "Pre-stage positions below are measured before the observed interaction. Frame zero is the settled reset.", "",
             format_table(pure, "Pure VLA"), format_table(rules, "Rule + VLA", True),
             "## Rule revisions", ""]
    for row in revisions:
        median = row['median_error_reduction_mm']
        change = f"Median feature error reduction was {median:.1f} mm." if median is not None else "No completed move could be measured."
        lines.append(f"- **{row['stage'].capitalize()}** had {row['requests']} risk requests and "
                     f"{row['completed']} completed adjustments. {change} {row['change']}")
    path.write_text("\n".join(lines) + "\n")
    return next_snapshot, dict(counts=counts, revisions=revisions)
