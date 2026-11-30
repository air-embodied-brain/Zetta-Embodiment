"""Bind an existing scene's Pi0.5 backend contract to a new LIFT checkpoint."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from robots.arx.gateway.policy import Pi05Contract, load_policy_contract
from robots.arx.pi05.checkpoint_identity import checkpoint_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original = load_policy_contract(args.scene / "pi05_backend.json")
    if not isinstance(original, Pi05Contract) or original.execution_config is None:
        parser.error("scene must have an existing calibrated Pi0.5 backend contract")
    profile = checkpoint_profile(args.checkpoint, args.tokenizer, asdict(original))
    profile.pop("profile_id")
    info = args.checkpoint / "MODEL_INFO.json"
    if info.is_file():
        tokenizer_hash = json.loads(info.read_text()).get("tokenizer_sha256")
        if tokenizer_hash and tokenizer_hash != profile["tokenizer_sha256"]:
            parser.error("tokenizer differs from the one recorded by the trainer")
    Pi05Contract(**profile)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(profile, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
