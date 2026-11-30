# Completed PickEraser v3 five-round workflow

|Round|Pure VLA|Frozen motion rule|
|---|---|---|
|1|8/10|9/10|
|2|8/10|0/10|
|3|6/10|1/10|
|4|9/10|6/10|
|5|6/10|1/10|

All50 paired randomized layouts completed and reviewed. Baseline37/50 (74%); experimental motion rules17/50 (34%). These are different frozen versions on different cohorts, not a controlled comparison between versions. Latest v05 is1/10 versus6/10 baseline. No robust beneficial eligible adjustment was validated. R1 contains9 late motions and its sole rescued baseline failure received no motion; its apparent score advantage cannot establish adjustment benefit. Selected v06 explicitly continues VLA unchanged. Takeover ineligible: baseline stage failures13/50=26%. No validated rollback warning established.

Final authorized original-scene evaluation: 4/4 success, including heldout069 success. Native critic checks 659, motion requests0, executed adjustments0. This confirms selected no-motion performance on these four originals; it does not establish an improvement over pure VLA or generalization beyond this small cohort.

- pick--episode000: success, 124 committed physical steps, max lift53.69mm, onset obs-102; journal and synchronized videos at /opt/zetta-rsr/controllers/agent_vla/pick/runs/pi05_multitask_v14_replay7_step1800/rollouts/pick/final-selected-v06/pick--episode000.
- pick--episode003: success, 121 committed physical steps, max lift49.38mm, onset obs-78; journal and synchronized videos at /opt/zetta-rsr/controllers/agent_vla/pick/runs/pi05_multitask_v14_replay7_step1800/rollouts/pick/final-selected-v06/pick--episode003.
- pick--episode029: success, 125 committed physical steps, max lift45.80mm, onset obs-69; journal and synchronized videos at /opt/zetta-rsr/controllers/agent_vla/pick/runs/pi05_multitask_v14_replay7_step1800/rollouts/pick/final-selected-v06/pick--episode029.
- pick--episode069: success, 289 committed physical steps, max lift51.35mm, onset obs-65; journal and synchronized videos at /opt/zetta-rsr/controllers/agent_vla/pick/runs/pi05_multitask_v14_replay7_step1800/rollouts/pick/final-selected-v06/pick--episode069.

Original USD hashes unchanged, replay7 step1800 policy and seeds retained, physical budget360 with361 tool attempts. No assets/cameras/physics changes. Original successful rollouts, receipts, videos and journals retained; merged replay disabled. Round05 recovery2 replaced only unscored04/08 infrastructure attempts; interrupted duplicate recovery3 excluded. All final trials completed, with no infrastructure outcomes classified as task failures.

Evidence: study/round01..05/REVIEW.md, TABLES.md and analysis.json; knowledge/after-round-05/{hypotheses,rules}.yaml; study/selected/frozen/manifest.json; study/final/{manifest,analysis}.json and TABLES.md.
