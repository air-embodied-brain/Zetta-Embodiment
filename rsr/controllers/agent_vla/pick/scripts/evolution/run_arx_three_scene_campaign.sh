#!/usr/bin/env bash
set -euo pipefail

# Scenes resolved from arx_campaign_consequence_50 g0000 rollouts 001, 016, 024.
# Heldout continues to use the full ARX_SCENES_ROOT registry.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export ARX_TRAIN_SCENE_IDS="episode_000001,episode_000006,episode_000004"
export ARX_SEEDS_PER_SCENE="${ARX_SEEDS_PER_SCENE:-5}"
exec bash "$ROOT/scripts/evolution/run_arx_privileged_campaign.sh" "$@"
