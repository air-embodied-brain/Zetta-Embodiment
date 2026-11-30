# LIFT Pi0.5 Profile Inputs

This directory contains the explicit versioned inputs consumed by
`scripts/deployment/prepare_native_portable_scene.py`:

- `robot_profile.json` declares the archive calibration/URDF paths, LIFT joint
  conventions, fixed-lift rule, gripper travel, and repository alignment
  package identity.
- `model_profile.json` pins the Pi0.5 checkpoint contract and preprocessing
  identities used to generate `pi05_backend.json`.

The alignment package remains at the repository root for compatibility with
existing tools. Its exact path and SHA256 are declared in `robot_profile.json`;
the adapter verifies both. IsaacSim 5.1 and the Pi0.5 server/checkpoint are
runtime prerequisites, not scene-conversion inputs. Pass the Isaac Python with
`--isaac-python`; select the serving checkpoint independently when starting
`scripts/deployment/start_pi05_arx_server.sh`.

These profiles describe the current LIFT + Pi0.5 deployment only. They are
task-agnostic within that robot/model contract, not profiles for other robots,
models, or unsupported simulator capabilities.
