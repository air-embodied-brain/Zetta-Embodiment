# Authorized legacy recording cleanup

See FINAL_REPORT.json, actions.jsonl and exported-recording-actions.jsonl.
Code, memory, run results, logs, and end-scene snapshots were retained. Frame indexes describe original captures; RECORDING_RETENTION.json marks pruned recordings. First/last frames remain. Initial six runs also retain explicitly referenced frame paths.

H100 exports were verified against every FILE_MANIFEST hash before pruning matched H20 source-instance recordings; the receipt is h100_lerobot_cleanup_receipt.json. No H100 files were changed.

Deduplicated historical USD scene files share inodes. Copy to a new file before any future in-place edits. Each shared path and SHA-256 is in actions.jsonl.
