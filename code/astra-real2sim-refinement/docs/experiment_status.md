# Experiment status

All experiments use the 21 selected development episodes and export episodes 0–9. Robot geometry, materials, dynamics and control follow the supplied robot contract. Rear tube diameters remain 13, 13, 16.2 and 15 mm.

| Version | Outcome |
|---|---|
| v00 | Initial policy benchmark: 17/100 successes. |
| v01 | Target friction 0.8 to 0.7 passed the full gate; recorded replay 14/21; historical policy 28/100 during GPU7 graphics errors; two current fixed-cohort repeats are 22/100. |
| v04–v09 | Appearance, coupled physical, tilt, heat-diffusion texture, target-contact/hollow and wall-atlas candidates did not produce another accepted scene. |
| v10 | Complete one-call API lifecycle, 21 episodes, ten loadable scene XMLs and paired videos; identical-scene integration rerun measured 22/100. |
| v11 | Qualified target reset XY shifts in episodes 6, 8 and 19, at most 2.83 mm; full gate passed, recorded replay 15/21. Policy test completed at 21/100. |
| v12 | Rear tube/rack friction and mass candidates rejected by full gate. |
| v13 | Same-project numerical continuation after an accepted artifact completed; candidate rejected, accepted scene preserved. |
| v14 | Target radius/contact search on v11 found no physically eligible improvement. |
| v15 | Shared lighting/surface-brightness fit passed the full21 gate; identical physics cache, replay15/21. Policy benchmark completed: 14/100; no policy improvement. |
| v16 | Native antialiasing changed from4 samples to0; full21 gate passed, identical physics/replay15/21. Policy completed: 17/100. |
| v17 | Shared observed wall/table RGB atlas at50% blend passed full21 gate; replay15/21. Policy completed: 24/100. |
| v18 | Approximate early-mask band fit did not pass exact rendering. Identified and corrected mesh-origin coupling in height parameters; old candidate rejected. |
| v19 | Corrected blue-band height 0.85, unchanged centre; full gate +0.0001010; blue IoU 0.2340 to 0.2379. Replay 15/21; policy deferred after user canceled automatic continuation. |
| v20 | Combined accepted world-plane background with native AA change; full gate +0.00003394, replay 15/21; policy deferred after user canceled automatic continuation. |
| v21 | Surface albedo fitting under whole-frame photometric loss rejected both sampled candidates. |
| v22 | Versioned foreground-balanced photometric loss; half-strength fitted albedo and blue-band height 0.85 passed full gates. Replay 15/21, PSNR 15.658, SSIM 0.6024; policy deferred after user canceled automatic continuation. |

The 28/100 and 22/100 results are both retained. They are repeated measurements of the same scene, not two refinement gains. Reset states agree; initial images differ slightly in two episodes, and closed-loop outcomes differ. Compiled models and full initial states match exactly; all eight success disagreements occur in episodes3/6, whose initial images differ slightly. The rendering variation has not been fully isolated. The 50% policy target is not yet achieved.

Sampling fits only screen candidates. Every accepted change is checked on all source frames, all 21 episodes and all three views. Sparse world label trajectories are not dense4D ground truth; no trainedGS background or complete officialHKTex implementation is claimed. SAM2.1 Large has not passed six-glass-tube mask QA.

Policy seeds, 32 chunks, controller, checkpoint configuration and success criteria follow the copied reference evaluator. Original files outside the project are read-only. Queued duplicate-scene evaluations recheck the cache after acquiring the benchmark lock and reuse only complete, unique episode/seed coverage under the same protocol.

The optional foreground-balanced objective in API 0.4.3 allocates half of the photometric term to the fixed real foreground masks, normalized separately for pink/green/blue/rack. Task/world/mask weights stay unchanged. Its objective hash/version differs; total losses must not be compared to the previous objective. Camera fitting diagnostics are read-only; no camera changes have been promoted.

Queue recovery: a missing script import root caused zero-rollout startup failures in queued versions; logs are retained, CLI bootstrap is fixed and the finite queue restarted. V13/V14 explicitly reuse verified V11 results. Model-cache compaction preserves all model bytes in models.tar.xz with original SHA256 verification; audits and scene XML/assets remain available.

On 2026-09-21 the user deleted the recurring continuation task and requested one fresh repeat of V01. The pending-version queue was stopped; the current V17 evaluation completed normally. No new refinement versions are scheduled automatically. The V01 repeat uses identical 100 episode/seed pairs and bypasses result reuse explicitly; final results are recorded separately.

Fresh V01 repeat v01_repeat_20260921_1423 completed on 2026-09-21: 22/100 (22%), 100 unique fresh episode/seed pairs, no result reuse. Outcomes match the previous V10 22/100 measurement in every trial; historical V01 remains 28/100. All ten compiled model hashes and 100 initial-state hashes match original V01. Initial-image hashes match V10 in all 100 trials and original V01 in 80; all eight outcome differences from original V01 occur in episodes 3/6. This is an observed association; rendering variability has not been causally isolated. Driver exited 0, model archives were verified, and the queue remains stopped. Detailed audit and per-episode comparison: runs/vla/v01_repeat_20260921_1423/repeat_comparison.json; human summary: the same directory/summary.md.

Detailed V01 audit (2026-09-21): no changes found in benchmark scene payloads, prepared models/resets/controllers, success criteria or pinned seeds. Both 22/100 runs have all 100 full action/state trajectories exactly equal. Original episodes 3/6 each produced ten distinct initial image sets despite one identical initial physical state; all other episodes and both current repeats have one image set per episode. GPU7 logged 508 Xid31 GRAPHICS MMU faults during those two historical episode batches. Four-GPU render probes match current inputs; 32 historical-image policy queries reproduce historical first chunks exactly; four current-solver replays reproduce recorded full state trajectories and final evaluator fields exactly. Treat 28/100 as a retained result with abnormal-renderer provenance, not a reproducible best. Exact driver fault mechanism remains unproven. See docs/evaluation_repeatability.md and reports/v01_sr_audit_20260921/. No official run, scene, checkpoint or scheduled task was changed by this audit.
