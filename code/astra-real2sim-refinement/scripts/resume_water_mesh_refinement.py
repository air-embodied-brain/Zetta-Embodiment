"""Grant exactly one additional mesh/size refinement in the existing water trial."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modeling_agent.config import load_config
from modeling_agent.executors import CodexExecutor
from modeling_agent.scheduler import Scheduler
from modeling_agent.storage import Store

INSTRUCTIONS = """
NEW USER AUTHORIZATION supersedes the exhausted two-refinement budget: perform
exactly ONE additional modification attempt in this existing water trial.
Continue from the delivered scene and preserved evidence; do not restart
initialization or merely audit the old output. Focus on modifying object MESHES
and SIZES to improve both multiview visual alignment and physical behavior.
Use real RGB-D and measured FoundationPose translations to constrain dimensions.
Inspect real/sim paired views and contact failure evidence before editing.
Refine kettle body, hollow interior, rim/spout and grasp handle and cup geometry,
wall thickness, openings and collision meshes as supported by evidence. Correct
mesh scale, collision gaps, support/contact surfaces and gross silhouette errors.
Keep collision geometry consistent with visible geometry, preserve real hollow
containers and record before/after dimensions and rationale. Do not enlarge
objects implausibly to force contact. Scope excludes robot mesh/kinematic edits,
new gripper pads, artificial grasp constraints and scripted object/fluid motion.
Keep calibrated cameras, bilateral joint signs, replay samples, FoundationPose
anchors and material/lighting settings fixed. Keep physics coefficients fixed;
update mass/inertia only if mechanically necessary for changed geometry and
explicitly document it. Table dimensions may change only with source evidence.
This is one coherent additional geometry refinement, not an unlimited search.
Preserve the old bundle, parameters and metrics under a clearly named baseline
snapshot before replacing deliverables. Rerun actual Isaac Sim contact/particle
physics and synchronous three-camera rendering on the updated scene; compare
visual landmarks and physical grasp/retention/pour/support outcomes against the
baseline and real video. Rebuild editable scene, native scene, reset payloads,
cache, videos and portable_scene.zip under the existing contract; rerun bundle
hash/dependency/relocation/reset checks. Report honestly if behavior still fails.
Record total scene refinements as three (two previous plus this newly authorized
one). Earlier fresh-start instructions apply only to original initialization;
this instruction explicitly continues the existing scene. Implement now.
"""


class MeshExecutor(CodexExecutor):
    def command(self, ctx):
        return ['codex', '-a', 'never', 'exec', 'resume',
                '01a171c9-90b5-73e2-b735-05839aebdebc',
                '--dangerously-bypass-approvals-and-sandbox',
                '--skip-git-repo-check', '--json', '--model', 'gpt-6-astra',
                '-c', 'model_reasoning_effort="high"',
                '--output-schema', str(ctx.attempt_dir / 'result-schema.json'),
                '--output-last-message', str(ctx.attempt_dir / 'result.json'), '-']

    def execute(self, ctx, **kwargs):
        prompt = ctx.attempt_dir / 'prompt.md'
        prompt.write_text(prompt.read_text() + '\n\n' + INSTRUCTIONS)
        return super().execute(ctx, **kwargs)


class SingleRetryStore(Store):
    def initialize(self):
        # Validate the original immutable manifest before granting the retry.
        state = super().initialize()
        self.config.policy['max_attempts'] = 1
        return state


if __name__ == '__main__':
    config = load_config('configs/water.episode001.bilateral-signs.json')
    scheduler = Scheduler(config, executor=MeshExecutor())
    scheduler.store = SingleRetryStore(config)
    raise SystemExit(scheduler.run(retry_failed=True))
