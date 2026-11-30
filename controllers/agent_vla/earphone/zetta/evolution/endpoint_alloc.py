"""Deterministic endpoint allocation for concurrent campaign workers."""
from pathlib import Path
from zetta.evolution.jsonio import canonical_sha256

def campaign_gateway_base(campaign_root: str | Path, configured: int = 5682) -> int:
    anchor = max(1024, int(configured))
    bucket = int(canonical_sha256(str(Path(campaign_root).resolve()))[:8], 16) % 200
    return anchor + bucket * 64
