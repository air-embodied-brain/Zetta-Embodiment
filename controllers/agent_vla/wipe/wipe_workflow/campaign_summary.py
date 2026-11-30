"""Summarize completed matched cohorts and the two held-out deployment originals."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def outcome(phase):
    p = phase / "paired_metrics.json"
    return json.loads(p.read_text()) if p.is_file() else None


def summary_row(label, result):
    p, q = result["pure"], result["rule"]
    p_med, q_med = p["median_remaining"], q["median_remaining"]
    return (f"| {label} | {p['successes']}/{p['valid_score_count']} | "
            f"{q['successes']}/{q['valid_score_count']} | {p_med:.1%} | {q_med:.1%} | "
            f"{q.get('physically_executed', q['finished'])} |")


def main():
    result = ["# WipeWhiteboard v14 step 1,800 report",
              "",
              "The task succeeds with less than 10% of initial visible ink remaining.",
              "",
              "| Phase | Pure VLA passed | Rule + VLA passed | Pure median ink left | Rule median ink left | Physical interventions |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for round_number in range(1, 6):
        name = f"round-{round_number:02d}"
        phase = ROOT / name
        current = outcome(phase)
        if current is None:
            continue
        label = f"[Round {round_number}]({name}/review.md)" if (phase/"review.md").is_file() else f"Round {round_number}"
        result.append(summary_row(label, current))
    phase = ROOT / "deployment"
    current = outcome(phase)
    if current:
        result.append(summary_row("All eight originals", current))
        result += ["", "Held-out originals were excluded from initial fitting.", "",
                   "| Episode | Pure ink left | Rule ink left | Pure result | Rule result |",
                   "| --- | ---: | ---: | --- | --- |"]
        for row in current["cases"]:
            if row["layout"] not in {"wipe--episode060", "wipe--episode064"}:
                continue
            p, q = row["pure"], row["rule"]
            result.append(f"| {row['layout']} | {p['remaining']:.1%} | {q['remaining']:.1%} | "
                          f"{'pass' if p['success'] else 'fail'} | {'pass' if q['success'] else 'fail'} |")
    (ROOT/"campaign-summary.md").write_text("\n".join(result)+"\n")


if __name__ == "__main__":
    main()
