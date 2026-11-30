#!/usr/bin/env bash
# Operator-invoked publishing entrypoint; only the feature branch is pushed.
set -euo pipefail
SITE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$SITE" rev-parse --show-toplevel)"
BRANCH="$(git -C "$ROOT" branch --show-current)"
if [[ "$BRANCH" != feat/rsr ]]; then
  echo 'Switch to feat/rsr before publishing the RSR website.' >&2
  exit 2
fi
if [[ -n "$(git -C "$ROOT" status --porcelain)" ]]; then
  echo 'Commit your changes before publishing.' >&2
  exit 2
fi
printf '%s\n' 'GitHub Pages must use Source: GitHub Actions in Zetta-Embodiment Settings / Pages.'
git -C "$ROOT" push origin feat/rsr
printf '%s\n' 'Check Actions / Deploy RSR website for the result.'
printf '%s\n' 'Expected site: https://air-embodied-brain.github.io/Zetta-Embodiment/'
