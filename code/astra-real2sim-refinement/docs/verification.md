# Delivery Verification

Verified on 2026-09-16 for version 0.2.0.

| Check | Result |
| --- | --- |
| Windows, Python 3.12.4, core and media suite | 58 passed |
| Linux, Python 3.12.11, core and media suite | 56 passed, 2 skipped |
| Offline five-task queue | Completed in order; second run skipped all accepted tasks |
| Wheel installed into a separate new environment | Installed package imported from site-packages; five-task init/doctor/run/resume passed |
| Packaged prompt and result schema | Present and readable from the installed wheel |
| Migration configuration dry run | Explicit source/output paths generated without invoking Blender |
| PlaceBeaker full rigid migration | Blender export/extraction, model assembly, 615-frame dynamics, rendering and verification passed |
| Source release guard | Indexed files checked for forbidden paths/types, oversized assets and credential patterns |

Linux skips were the Windows Job Object test and native Codex discovery when
the CLI was not on that test process's PATH. Fake-Codex subprocess contract
tests ran on both platforms. No real LLM request was sent during this delivery
verification. GitHub-hosted CI and Python 3.11 are configured but were not run
as GitHub Actions in this local handoff.

The migration smoke used Blender 4.3.2, MuJoCo 3.3.7 and an existing private
PlaceBeaker source scene in isolated output directories. It produced eight free
rigid props and eight motors, with all 615 frames finite and within force
limits. Reintegrating the first 12 frames matched recorded qpos exactly. Peak
episode contact penetration was approximately 1.043 mm, excluding initial
settling. Three standalone videos and the nine-view comparison passed the
full-video checks.

That smoke confirms the parameterized path works with the existing adapter
schema. It does not validate arbitrary new scenes or certify successful
completion of a reconstructed experiment. The private input scene, generated
videos and physics records are not included in the source package. The other
four rigid adapters were retained but were not rerun end-to-end for this
packaging change. Interactive GUI operation and macOS were not tested here.

The wheel/source distribution can be rebuilt with `python -m build`. The
reviewable source ZIP is produced with `python scripts/build_release.py` and
has an adjacent SHA256 checksum. No GitHub repository was created or published,
and no license was selected on the owner's behalf.
