#!/usr/bin/env bash
set -eu
isaac=/home/user/miniconda3/envs/zetta-isaacsim
shopt -s nullglob
extensions=("$isaac"/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-*)
test "${#extensions[@]}" -eq 1
export LD_LIBRARY_PATH="${extensions[0]}/bin:$isaac/lib"
export PYTHONPATH="$PWD:${extensions[0]}"
exec "$isaac/bin/python" "$@"
