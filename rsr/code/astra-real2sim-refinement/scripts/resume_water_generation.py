"""Retry the original water run with the user's updated pose/fluid contract."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modeling_agent.config import load_config
from modeling_agent.executors import CodexExecutor
from modeling_agent.scheduler import Scheduler

INSTRUCTIONS = """
MANDATORY PRE-INITIALIZATION ROBOT CLEANUP (new user instruction):
Before any scene generation/rendering, remove camera-occluding head and wrist
camera housing VISUAL geometry from the producer robot URDF/meshes and native
USD/Blender outputs. Follow docs/lift-camera-occluder-preflight.md. Do not copy
the pen robot wholesale: NO taped extensions, pads, or added gripper geometry.
This is preprocessing, not one of the two scene modification attempts. Apply
to existing partial robot imports too, before continuing. Validate all three
camera previews immediately. Preserve links, joints, inertias and calibration.

UPDATED USER AUTHORIZATION overrides the earlier checkpoint and full-6D-only
initialization requirement. Continue the original episode001 pipeline now.
Accept the FIRST translation-valid observation per object even if valid=False
because rotation is unavailable. Cup frame0 and kettle frame107 are known
translation candidates. Inspect source predictions/base_poses; infer missing
orientation from RGB-D, support plane, asset axes and multiview evidence.
Record translation source timestamps, measured/inferred fields, uncertainty,
and inferred initial-state alignment if a later observation is used. Never
claim an inferred rotation is a measured FoundationPose rotation. Extend/reuse
the extractor as needed. Infer table plane and object dimensions from metric
geometry, not object-center z alone. Do not stop merely for missing rotations.

Read the UPDATED docs/pi05-portable-scene-contract-v1.md: optional
particle_fluids in isaacsim.json binds system_prim, particles_prim, reset_file.
Implement the simplest real PhysX particle fluid: fixed initial particles
inside a hollow kettle, gravity/container collision-driven transfer into cups.
No animated proxy, scripted stream, or prescribed particle trajectory.
Author settings in USD, package finite Nx3 positions/velocities in reset NPZ,
hash-list every dependency. Implement producer native reset and recreation,
validate repeated resets, GPU solver stepping, containment/transfer metrics,
and three-camera rendering after relocation. Use the available supported Isaac
installation/GPU; record runtime version and hardware. Include runnable local
fluid-aware reproduction/reset code in the ZIP. The external deployment adapter
is absent here: do not claim older adapters implement the extension. Explicitly
report genuine unsupported runtime failures; the old blanket fluid prohibition
is superseded by this extension. scripts/particle_fluid_contract.py checks the
payload but does not replace native solver validation.

Retain original scope: only cups, kettle, table, water and full-tree LIFT robot;
robot/lift_camera_baseline_v1.json and local_assets/lift/lift.urdf; measured
asynchronous replay; real Isaac renders; at most TWO post-init evidence-driven
modifications focused on materials/texture/lighting/physical behavior across
all retries, not two per scheduler attempt. Finish the editable scene, videos,
physics metrics and sealed portable_scene.zip. Record checks including
robot_replay, physics, particle_fluid, portable_bundle with honest pass/fail.
Proceed with implementation and generation, not just a blocker audit.
"""

class WaterExecutor(CodexExecutor):
    def command(self, ctx):
        return ['codex', '-a', 'never', 'exec', 'resume',
                '01a170b2-21b9-7073-923a-2d96f8ab7f40',
                '--dangerously-bypass-approvals-and-sandbox',
                '--skip-git-repo-check', '--json', '--model', 'gpt-6-astra',
                '-c', 'model_reasoning_effort="high"',
                '--output-schema', str(ctx.attempt_dir/'result-schema.json'),
                '--output-last-message', str(ctx.attempt_dir/'result.json'), '-']

    def execute(self, ctx, **kwargs):
        p = ctx.attempt_dir/'prompt.md'
        p.write_text(p.read_text()+'\n\n'+INSTRUCTIONS)
        return super().execute(ctx, **kwargs)

if __name__ == '__main__':
    config = load_config('configs/water.episode001.foundationpose.json')
    raise SystemExit(Scheduler(config, executor=WaterExecutor()).run(retry_failed=True))
