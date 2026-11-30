# Round1 agent review

## Cohort and outcomes

Read the exact frozen hypotheses, rules and controller before this review. Both matched10-episode arms completed. Pure VLA produced5/10 retained case lifts and3/10 verified separated case placements on the stand. Rule+VLA produced5/10 lifts and0/10 placements. Agent review examined pre-Contact, closure, resulting hold, every reached pre-Release/opening window, handbacks and final outcomes in synchronized front/left-wrist/right-wrist and useful live external views for every pair. Pure03,08,09 are original successful episodes and remain intact. Native task progress remains unscored and is kept separate from case-specific geometry criteria.

The reset audit shows exactly0m difference in initial task-object positions for every pair. Scene inputs, source physics, calibrated cameras, task thresholds, policy/inference seeds and original step/tool/decision budgets are matched. Initial RGB is not bit-identical: mean absolute differences are about0.6–1.6/255 across views, consistent with renderer noise under identical calibration. RTC scheduling can also vary. Individual paired wins/losses are therefore mechanism evidence rather than deterministic causal estimates; the complete cohort distribution is reported.

## Failure-mode evidence

| Failure mode | Pure | Rule | Evidence and implication |
|---|---:|---:|---|
| No retained case lift |5/10|5/10|Repeated missed/edge grasps remain in01,02,04 and other failures; a fixed case-frame gripper center is not sufficient.|
| Final case placement missing |7/10|10/10|Some new holds are acquired in06/07, but original successes03/08/09 regress or become late; aggregate task robustness worsens.|
| Pre-Release controller loses case |Not applicable|2/2 physically tested R02 episodes|In07 and10, case height falls to the table during the first EEF correction; later EEF calls do not move the separated case.|
| Loaded phone disturbed during correction |Not applicable|1/2 physically tested R02 episodes|07 shows the phone being pushed down during R02. This is a controller regression, not target success.|
| Original tool budget ends before step budget |0|2 episodes|07/10 end at375/380 steps under the unchanged14-tool limit; repeated ineffective R02 motions consume the budget.|

## R01 verdicts

Timing: all10 rules pause with the jaw open in the declared window before Contact. The60–95mm height cue fires while VLA still has useful approach motion to perform. Corrections cost54–112 steps per episode, delaying grasp and leaving short scenes without a Release window. In09, the favorable handback is also partly undone before physical closure. Move the check to the first closing request while the measured jaw remains open, using current committed state only.

Criterion: coverage is deliberately broad,10/10 including favorable approaches. All10 intended targets are reached, yet5/10 Contact failures remain. This refutes sufficiency of the fixed case-frame point; it is not evidence that the actions were too small. Wrist orientation changes the finger aperture's relation to the case, so replace the feature with case position in the measured gripper frame and include the observed favorable range.06 shows an apparently favorable initial position can still fail; that residual mechanism remains explicit.

Action:25 stock move_eef calls meaningfully reduce the diagnosed residual to0–4.1mm and hand back fresh VLA. Their physical execution is verified, but there is no aggregate lift gain and no task gain. Revise the target geometry and timing rather than shrinking the action. Correct every out-of-band intrinsic component to the favorable median while preserving components already in range. Rearm on actual closure/reopening for later Contact attempts.

## R02 verdicts

Timing:3 episodes request this pre-Release correction;06 is rejected before motion because its original remaining budget cannot fit a stock plan, then resumes VLA.07/10 physically execute while the case is still held before opening.

Criterion: stand-relative case position alone ignores the carried grasp and nearby loaded phone. It treats the normal held descent as a translation problem and does not establish that the resulting robot/case geometry is safe for placement.

Action:8 stock moves physically execute across07/10, but neither correction aligns a held case through completion. Both lose the case on the first motion;07 also disturbs the phone. Continuing3 more moves after separation cannot affect the case. The full physical state contradicts the intended mechanism. Remove R02 and H02 from active snapshots. Keep an explicit no-motion Release observation check; do not deploy a replacement from this isolated mechanism without further evidence.

## Next snapshot and takeover decision

H01 is revised to intrinsic case/gripper position and linked R01 is revised in timing, criterion and adaptive action. H02/R02 are removed. The new snapshot uses a median and envelope from5 fresh favorable fitting episodes, with every supporting observation recorded in candidate_pose_evidence.json. Shadow replay proposes intervention in8/10 Round1 pure episodes, including later retries; it continues unchanged through favorable08/09. It detects the first risky approach in4/5 episodes with no baseline lift and flags03/05 as plausible additional risks.06's first approach is a documented miss of a position-only hypothesis. New action/frame calculations pass the stock schema and reduce the predicted intrinsic residual in all shadow positives; this is offline validation and is not counted as benefit.

Pure Contact failure is5/10, above30%, and the first adjustment version does not improve aggregate Contact outcomes. Takeover is eligible for further consideration, but the review has identified a material feature/timing error that should first be tested. Round2 will test that revised adjustment; a persistent capability failure after meaningful intrinsic corrections can justify a type change at its review. Rollback has no demonstrated warning/viable physical return that would improve these cases yet; do not invent a return from a final failed frame.

Full stage tables are stage_table_pure.md and stage_table_rule.md, with adjustment presence, measured handback, pre-stage manifests and outcomes. Original journals, receipts and all five frame-count-verified video streams are preserved. No merged replay is performed. Round2 layouts were generated independently from fitting inputs and validated on closed worker GPUs; no Round2 rules or rollouts were frozen before this review.
