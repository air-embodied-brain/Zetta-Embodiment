# PickEraser R4 + v14 collection completed

150 valid trajectories: **79 successes and 71 physical failures** under the original Contact criterion (lift 30 mm for 0.15 s). One interrupted attempt was retained and retried with the identical accepted layout and seeds; it is excluded from those totals.

The active controller was `study.rules_v04:factory`, SHA256 `7d96f902df1e15168f4969d091e4c5f019aa5bc8cd6e98f6e87f9b0c40f2264a`. The checkpoint was v14 replay7 step1800, with state17/action16 and task anchors. The selected v06 no-motion controller was used only in short reset probes, never as the collection controller.

The 360-step physical budget, 361 tool attempts, original physics, cameras and materials were preserved. All new success and failure raw observations, journals, scores and five-video sets remain on 5090.

All 750 videos decoded at 20 fps with exactly physical_steps+1 frames. All 150 numeric journals, reset/seed receipts, backend identities and frozen helper/manifest checks passed. The owned policy pools exited; the eight unrelated idle models remained unchanged.

Sources 000/003/029 were used; held-out source069 was excluded. Master seed: 2026112305. See sampling_summary.json for actual ranges and distribution, final_audit.json for the full audit, and launch_command.json for the command/PID. The compact scene overrides preserve original stage metadata and robot/tray transforms without copying model or environment dependencies.
