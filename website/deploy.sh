#!/usr/bin/env bash
# Explicit operator action: publish only this website to its separate Pages repository.
set -euo pipefail
SITE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REMOTE="https://github.com/air-embodied-brain/Zetta-RSR.git"
BRANCH=gh-pages
WORK="$(mktemp -d -t zetta-rsr-pages.XXXXXXXX)"
trap 'rm -rf -- "$WORK"' EXIT
export SITE WORK
# The temporary checkout is disposable; the feature branch and original Zetta site are untouched.
git init -q -b "$BRANCH" "$WORK"
git -C "$WORK" remote add origin "$REMOTE"
if git ls-remote --exit-code --heads "$REMOTE" "$BRANCH" >/dev/null; then
  git -C "$WORK" fetch -q --depth=1 origin "$BRANCH"
  git -C "$WORK" reset -q --hard FETCH_HEAD
else
  status=$?
  if [[ "$status" != 2 ]]; then exit "$status"; fi
fi
python3 - <<'PY'
from pathlib import Path
import os,shutil
site=Path(os.environ['SITE']).resolve();work=Path(os.environ['WORK']).resolve()
assert site!=work and work.name.startswith('zetta-rsr-pages.')
for p in work.iterdir():
    if p.name=='.git':continue
    if p.is_dir():shutil.rmtree(p)
    else:p.unlink()
for name in ['assets','.nojekyll','index.html','app.js','styles.css','room-viewer.js','project.json','asset-inventory.json','results-data.json']:
    p=site/name
    if p.is_dir():shutil.copytree(p,work/name)
    elif p.is_file():shutil.copy2(p,work/name)
PY
git -C "$WORK" config user.name "Zetta-RSR Contributors"
git -C "$WORK" config user.email "contributors@users.noreply.github.com"
git -C "$WORK" add .
if git -C "$WORK" diff --cached --quiet; then
  echo 'The deployed branch already matches this website.'
  exit 0
fi
git -C "$WORK" commit -q -m 'Update Zetta-RSR website'
git -C "$WORK" push origin "HEAD:refs/heads/$BRANCH"
printf '%s\n' 'Website branch updated. Pages source must be Zetta-RSR / gh-pages / (root).'
