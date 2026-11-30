"""Read version-specific receipts into one review record without changing them."""
import json
from pathlib import Path


def rule_types(round_root):
    """Load the types from the rule YAML frozen for this round."""
    import yaml

    hashes = round_root / "frozen_inputs.sha256"
    if not hashes.is_file():
        return {}
    names = [line.split(maxsplit=1)[1].strip() for line in hashes.read_text().splitlines()]
    selected = [Path(name) for name in names if name.endswith("/rules.yaml")]
    if len(selected) != 1:
        raise ValueError(f"expected one frozen rules file, found {selected}")
    rows = yaml.safe_load(selected[0].read_text())["rules"]
    return {row["id"]: row["intervention_type"] for row in rows}


def read_receipts(rollout, types=None):
    multi = rollout / "v3_interventions.json"
    if multi.is_file():
        rows = []
        for item in json.loads(multi.read_text()):
            trigger = item["trigger"]
            end = item["directives"][-1]
            moves = item["stock_receipts"]
            last = moves[-1] if moves else {}
            completion = "plan_exhausted" if item["status"] == "handback" else item["status"]
            rule_id = trigger["rule_id"]
            rows.append({"observation_id": trigger["observation_id"], "motion": trigger.get("arguments"),
                         "rule_id": rule_id,
                         "executed_steps": sum(m.get("executed_steps", 0) for m in moves),
                         "correction": {"status": last.get("status", item["status"]),
                              "result": {"completion": completion, "last_committed_step": end["step_index"]}},
                         "intervention_type": (types or {}).get(rule_id, "intervention"),
                         "stock_motion_count": len(moves), "stock": moves})
        return rows
    single = rollout / "heartbeat_handoffs.json"
    if single.is_file():
        return json.loads(single.read_text())
    return []
