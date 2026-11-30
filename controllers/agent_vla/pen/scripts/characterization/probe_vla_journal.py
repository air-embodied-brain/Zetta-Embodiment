"""Inspect simulator journal signals by committed observation without changing a run."""
import argparse
import json
from pathlib import Path

from scripts.characterization.characterize_heartbeat import load_steps
from zetta.evolution.jsonio import atomic_write_json


def observation(row, intent, commit, evaluation):
    return {"step": row["step_index"], "id": row["observation_id"],
            "time_s": row["simulation_time_s"], "geometry": row["geometry"],
            "intent": intent, "commit": commit, "evaluation": evaluation}


def lookup(record, pointer):
    if not pointer.startswith("/"):
        raise ValueError("signal paths must be JSON pointers beginning with /")
    for token in pointer[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(record, dict) and token in record:
            record = record[token]
        elif isinstance(record, list) and token.isascii() and token.isdecimal() and int(token) < len(record):
            record = record[int(token)]
        else:
            return False, None
    return True, record


def signal_paths(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            escaped = key.replace("~", "~0").replace("/", "~1")
            yield from signal_paths(child, prefix + "/" + escaped)
    elif value is not None:
        # Report vectors once. Trace can also select a specific index.
        yield prefix, type(value).__name__


def inspect(journal, start=0, end=None, signals=()):
    coverage, samples = {}, []
    for raw in load_steps(journal):
        row = observation(*raw)
        if row["step"] < start or (end is not None and row["step"] > end):
            continue
        if not signals:
            for path, kind in signal_paths(row):
                types = coverage.setdefault(path, {})
                types[kind] = types.get(kind, 0) + 1
            samples.append(row["id"])
            continue
        found = {path: lookup(row, path) for path in signals}
        samples.append({"observation_id": row["id"], "step": row["step"], "time_s": row["time_s"],
                        "values": {path: value for path, (ok, value) in found.items() if ok},
                        "missing": [path for path, (ok, _) in found.items() if not ok]})
    if not samples:
        raise ValueError("no committed observations in the requested interval")
    output = {"journal": str(journal.resolve()), "observations": len(samples)}
    if signals:
        output["samples"] = samples
    else:
        output.update(first_observation=samples[0], last_observation=samples[-1], signals=coverage)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inventory", "trace"))
    parser.add_argument("journal", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--signal", action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.mode == "trace") != bool(args.signal):
        parser.error("trace requires at least one --signal; inventory lists available signals")
    if args.start < 0 or (args.end is not None and args.end < args.start):
        parser.error("expected 0 <= start <= end")
    output = inspect(args.journal, args.start, args.end, args.signal)
    if args.output:
        atomic_write_json(args.output, output)
    else:
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

