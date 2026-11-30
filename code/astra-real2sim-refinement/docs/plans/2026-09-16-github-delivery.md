# GitHub Delivery Implementation Plan

**Goal:** Deliver an installable source repository with an offline example,
portable tool configuration, CI and documented limits, without private data.

**Architecture:** Keep the existing Python scheduler and its task contract.
Separate optional media and MuJoCo tools from the minimal CLI dependencies.
Retain task-specific physics adapters with explicit source paths and clearly
documented input requirements; do not present them as arbitrary blend converters.

**Tech Stack:** Python 3.11+, setuptools, pytest, Codex CLI, optional Blender,
MuJoCo 3.3.7, NumPy, SciPy, Trimesh, PyAV and FFmpeg.

1. Copy only package source, tests and public examples into a clean directory.
2. Preserve the default three-attempt budget across interruption and recovery;
   add regression coverage for interrupted and crashed final attempts.
3. Parameterize media/migration/physics paths and GPU selection; replace private
   remote bootstrapping with standard SSH installation instructions.
4. Add installation, configuration, input/output contract, architecture,
   migration, troubleshooting, contribution and third-party documentation.
   The owner requested no open-source license for this delivery.
5. Add packaging metadata, GitHub Actions and a tracked-file release script
   with checks for private configuration, artifacts and credential patterns.
6. Run the suite on Windows and Linux, build/install a wheel outside the source
   tree, run the offline queue twice and exercise media and migration tools.
7. Produce a source ZIP with SHA256 and a verification record. GitHub upload is
   a subsequent user action; this task prepares the repository locally.
