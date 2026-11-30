"""Resume the existing pen session through the original scheduler."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modeling_agent.config import load_config
from modeling_agent.executors import CodexExecutor
from modeling_agent.scheduler import Scheduler

INSTRUCTIONS = """
USER AUTHORIZED THREE ADDITIONAL MODIFICATIONS. This supersedes the earlier
two-modification cap. Continue the existing workspace and original pipeline;
do not restart reconstruction. Perform ALL THREE stages in this order:
1. Object meshes ONLY (including their collision geometry): reduce visual gaps
and incorrect behavior caused by mesh errors. Freeze object initial poses,
materials, lighting, cameras, robot replay and physics parameters.
2. Jointly modify task-object initial positions/rotations and meshes: remove
initial collisions (especially the reported 26.202 mm rack/table overlap) and
further reduce visual gaps. FoundationPose is now a prior, not an immutable
anchor. Preserve measured data and record deviations with evidence. Freeze
physics parameters, materials, lighting, calibration and robot replay.
3. Physics parameters ONLY: tune mass/inertia, friction, damping, restitution
and appropriate solver/contact settings to reproduce observed grasps and
insertions. Freeze stage-2 meshes/poses. Never prescribe object trajectories,
teleport during physics, or add artificial grasp constraints to force success.
For each stage save parameter/mesh diffs, real-versus-Isaac comparisons and
physics metrics in separate evidence directories, then record refinements.json.
Re-render the final sim videos using Isaac Sim, regenerate editable scenes and
the portable contract-v1 ZIP, hashes, and relocation validation. Report remaining
failures honestly. Execute these stages now; do not stop after an audit. These
are three model modifications within this resumed scheduler attempt, not three
automatic retries with another three modifications each. On scheduler retries,
continue unfinished stages only. Keep the cropped segment exclusively.
"""

class ResumeExecutor(CodexExecutor):
    def command(self, ctx):
        return ['codex', '-a', 'never', 'exec', 'resume',
                '01a16c61-7ce0-7db2-b5e9-4071a74ea84b',
                '--dangerously-bypass-approvals-and-sandbox',
                '--skip-git-repo-check', '--json', '--model', 'gpt-6-astra',
                '-c', 'model_reasoning_effort="high"',
                '--output-schema', str(ctx.attempt_dir/'result-schema.json'),
                '--output-last-message', str(ctx.attempt_dir/'result.json'), '-']

    def execute(self, ctx, **kwargs):
        p=ctx.attempt_dir/'prompt.md'
        p.write_text(p.read_text()+'\n\n'+INSTRUCTIONS)
        return super().execute(ctx, **kwargs)

if __name__ == '__main__':
    config=load_config('configs/pen.episode000.cropped.foundationpose.json')
    raise SystemExit(Scheduler(config, executor=ResumeExecutor()).run(retry_failed=True))
