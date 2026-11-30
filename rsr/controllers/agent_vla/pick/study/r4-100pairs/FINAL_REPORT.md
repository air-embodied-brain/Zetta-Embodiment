# Frozen R4 randomized collection completed

100 new physically validated randomized layouts, 100 pure-VLA and 100 exact frozen-R4 arms. All 100 matched initial geometries are identical, with matched policy/environment seeds, v14 replay7 step1800 checkpoint, normalization, physics, cameras, 360-step budget and 361 tool attempts. Sampling uses fitting000/003/029 only; heldout069 is excluded.

|Arm|Stage 1 / pickup|Final task|Valid completed|
|---|---|---|---|
|pure|71/100|71/100|100|
|rule|48/100|48/100|100|

PickEraser has only Contact, so stage 1 and final success coincide when the native lift criterion is met. No rule revision was made during this collection.

Paired outcomes: {"both_success": 38, "pure_only": 33, "both_fail": 19, "rule_only": 10}. Infrastructure attempts excluded from task rates: 3.

Verified 1000 video files (front, left, right, combined three-view, external), and 200 byte-verified lossless journal archives. Original observation PNGs, results and receipts remain at each recorded output path. Merged replay remains disabled. Native request and execution counts: {"rule_tool_requests": 595, "rule_physically_started_adjustments": 466, "rule_motion_steps": 12900, "rule_executed_status_completed": 466, "rule_rejected_before_motion": 129}.

Accepted ranges: {"world_x_m": [2.7253129482269287, 2.889444589614868], "world_y_m": [1.0232905149459839, 1.1201695203781128], "world_yaw_deg": [215.72871391041832, 219.95351665833]}. Seed2026112004; accepted manifest SHA256 f6aca705167b2c4c89b4032394cf6a9c99ca37c11298a766febedad542ea38ce. Exact R4 critic SHA256 7d96f902df1e15168f4969d091e4c5f019aa5bc8cd6e98f6e87f9b0c40f2264a.

Authoritative index: FINAL_RESULTS.json; verified summary: VERIFIED_SUMMARY.json; per-episode scores: EPISODE_SCORES.csv; matched pairs: pairs/; frozen controller/profile/helpers: frozen/; native startup proof: runtime_startup_qualification.json. Each episode score includes the full output path and SHA256 values for its videos and journal. To restore a new journal: python3 enter.py /usr/bin/python3 study/r4-100pairs/restore_journal.py EPISODE_PATH. Historical completed-study journals were archived byte-for-byte with their WAL/SHM and have restore_old_journal.py plus archived_old_completed_journals.json.

Inactive prepared scene inputs from the completed five-round study were archived byte-for-byte for storage, with unchanged trial locks and frozen snapshots. Index: inactive_prepared_scene_archives.json; restore: python3 enter.py /usr/bin/python3 study/r4-100pairs/restore_prepared_scene.py ORIGINAL_SCENE_USD_PATH. Current collection inputs and original fitting sources remain available.
