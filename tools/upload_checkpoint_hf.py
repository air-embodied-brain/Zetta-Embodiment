#!/usr/bin/env python3
"""Upload an OpenPI inference export. Dry-run by default; no trainer state required.
Install: python3 -m pip install -U huggingface_hub
Authenticate: hf auth login (write access required).
"""
import argparse
import io
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--repo-id", required=True, help="Hugging Face owner/model-name")
    parser.add_argument("--upload", action="store_true", help="Actually create repository and upload")
    parser.add_argument("--public", action="store_true", help="Create new repository as public (default private)")
    args = parser.parse_args()
    root = args.checkpoint.resolve()
    required = ["params/_METADATA", "params/manifest.ocdbt", "assets/lift/norm_stats.json",
                "MODEL_INFO.json", "policy_metadata.json", "task_inactive_arm_anchors.json"]
    for name in required:
        if not (root / name).is_file():
            parser.error("Missing inference asset: " + name)
    files = [p for folder in [root / "params", root / "assets"] for p in folder.rglob("*") if p.is_file()]
    files += [root / n for n in required[3:]]
    size = sum(p.stat().st_size for p in files)
    print(f"Checkpoint: {root}\nFiles: {len(files)}; size: {size / 2**30:.2f} GiB")
    print(f"Destination: https://huggingface.co/{args.repo_id}")
    print("New repository visibility: " + ("public" if args.public else "private"))
    if not args.upload:
        print("Dry run only. Add --upload to transfer. No checkpoint files are modified.")
        return
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=not args.public, exist_ok=True)
    # Existing repository visibility is preserved. Never delete existing remote files.
    api.upload_folder(repo_id=args.repo_id, repo_type="model", folder_path=str(root),
                      allow_patterns=["params/**", "assets/**", "MODEL_INFO.json",
                                      "policy_metadata.json", "task_inactive_arm_anchors.json"],
                      ignore_patterns=["**/.cache/**", "**/*.lock"],
                      commit_message="Upload v14 replay-finetuned step-1800 inference export")
    card = """---
language:
- en
pipeline_tag: robotics
tags:
- pi05
- openpi
- zetta-rsr
- arxiv:2611.41455
---
# Zetta-RSR Pi0.5 v14 replay finetune (step 1800)

The model was trained for **45,000 steps on 10 real-world indoor tasks**,
then finetuned for **1,800 steps on simulated replays**
(162 entries across seven tasks; all used for training).
The replay finetune initializes from the v14 step-45000 EMA export.
Tasks: PutPenInBox, PourWater, ChargePhone, ChargeEarphone, DumpTrash,
PickEraser, and WipeWhiteboard.

This is an OpenPI Orbax/OCDBT inference export, not a Transformers model.
Keep the complete params/ directory intact. No optimizer/trainer state is included.
Use assets/lift/norm_stats.json and task_inactive_arm_anchors.json at inference;
a compatible runtime must implement task_inactive_state_v1 preprocessing.
Interface: 17 state values, 16 physical action values, three cameras, 20 Hz,
action horizon 50, and trained RTC delays 0-10. Task prompts are in MODEL_INFO.json.
The prompt catalog also includes tasks inherited from the base model and does
not imply those tasks were included in this replay finetune.

Tokenizer and compatible OpenPI runtime must be supplied separately.
Check the upstream base model and tokenizer terms before reuse or redistribution;
no additional weight license is asserted here.

Paper: https://arxiv.org/abs/2611.41455
Project: https://air-embodied-brain.github.io/zetta-rsr/
Code: https://github.com/air-embodied-brain/Zetta-Embodiment/tree/feat/rsr
"""
    api.upload_file(repo_id=args.repo_id, repo_type="model", path_in_repo="README.md",
                    path_or_fileobj=io.BytesIO(card.encode()), commit_message="Add model usage notes")
    remote = set(api.list_repo_files(args.repo_id, repo_type="model"))
    missing = [p.relative_to(root).as_posix() for p in files if p.relative_to(root).as_posix() not in remote]
    if missing:
        raise RuntimeError("Remote checkpoint incomplete: " + str(missing))
    print("Verified all expected files are present on the Hub.")


if __name__ == "__main__":
    main()
