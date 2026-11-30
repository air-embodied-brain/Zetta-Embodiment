#!/usr/bin/env bash
set -euo pipefail
round=$1
snapshot=$2
launcher=runs/pi05_multitask_v14_replay7_step1800/run_parallel.py
if [[ "$round" == "deployment" ]]; then
  [[ -f "wipe_workflow/round-05/review.md" ]] || { echo 'Round 5 review missing' >&2; exit 2; }
  work=wipe_workflow/deployment
  mkdir "$work"
  cp runs/pi05_multitask_v14_replay7_step1800/scene_index.json "$work/layout_index.json"
else
  work=wipe_workflow/round-$round
  if [[ "$round" != "01" ]]; then
    prior=$(printf '%02d' "$((10#$round - 1))")
    [[ -f "wipe_workflow/round-$prior/review.md" ]] || { echo 'Prior round review missing' >&2; exit 2; }
  fi
fi
[[ -s "$snapshot/hypotheses.yaml" && -s "$snapshot/rules.yaml" && -s "$snapshot/critic.py" ]]
[[ -s "$work/layout_index.json" ]]
runtime=()
extra=()
if [[ -f "$snapshot/v3" ]]; then
  runtime=(--v3-runtime)
  extra=("$snapshot/v3" wipe_workflow/panel_clearance.py wipe_workflow/v3_rule.py
         wipe_workflow/ink_sweep.py wipe_workflow/stroke_sweep.py wipe_workflow/strip_route.py
         wipe_workflow/wipe_v3.py wipe_workflow/align_then_sweep.py wipe_workflow/adaptive_takeover.py
         robots/arx/wipe_contact_ink.py robots/arx/gateway/heartbeat_v3.py
         robots/arx/deployment/heartbeat_v3_workflow.py)
fi
(
  set -o noclobber
  sha256sum "$snapshot/hypotheses.yaml" "$snapshot/rules.yaml" "$snapshot/critic.py" wipe_workflow/adjustment.py wipe_workflow/pure.py "$work/layout_index.json" "${extra[@]}" > "$work/frozen_inputs.sha256"
)
rule="${snapshot//\//.}.critic:factory"
common=(--scene-index "$work/layout_index.json" --output-root "$work/results" --task wipe
        --gpus 0,2,4,5,6,7 --full-scene-budget "${runtime[@]}")
.pi05-venv/bin/python "$launcher" "${common[@]}" --tag pure --online-critic wipe_workflow.pure:factory
sha256sum --check --status "$work/frozen_inputs.sha256"
.pi05-venv/bin/python "$launcher" "${common[@]}" --tag rule --online-critic "$rule"
sha256sum --check --status "$work/frozen_inputs.sha256"
bash wipe_workflow/usd.sh -m wipe_workflow.evidence "$work/results/wipe/pure" "$work/evidence/pure"
bash wipe_workflow/usd.sh -m wipe_workflow.evidence "$work/results/wipe/rule" "$work/evidence/rule"
.pi05-venv/bin/python -m wipe_workflow.tables "$work/evidence/pure" "$work/results/wipe/pure" "$work/stages.pure.md"
.pi05-venv/bin/python -m wipe_workflow.tables "$work/evidence/rule" "$work/results/wipe/rule" "$work/stages.rule.md" --rule
.pi05-venv/bin/python -m wipe_workflow.paired_metrics "$work"
for arm in pure rule; do
  /home/user/miniconda3/envs/zetta-isaacsim/bin/python wipe_workflow/contact_sheet.py     "$work/evidence/$arm" "$work/results/wipe/$arm" "$work/evidence/$arm/sheets"
done
