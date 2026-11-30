#!/usr/bin/env python3
"""Native Isaac articulation smoke for a converted dual-arm bundle."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('bundle',type=Path);a=p.parse_args()
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True})
    try:
        import numpy as np
        from omni.usd import get_context
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils.types import ArticulationAction
        c=json.loads((a.bundle/'isaacsim.json').read_text())
        assert get_context().open_stage(str((a.bundle/c['stage']).resolve()))
        world=World(physics_dt=c['physics_dt'],rendering_dt=1/60)
        arm=world.scene.add(SingleArticulation(prim_path=c['articulation_prim'],name='dual_arm'))
        world.reset()
        assert arm.handles_initialized
        names=list(arm.dof_names)
        assert all(f'{side}_joint{i}' in names for side in ('left','right') for i in range(1,9)), names
        q=np.array([c['initial_joint_positions'][name] for name in names],dtype=np.float32)
        arm.set_joint_positions(q)
        arm.set_joint_velocities(np.zeros_like(q))
        target=q.copy()
        for side in ('left','right'): target[names.index(side+'_joint1')] += .01
        arm.apply_action(ArticulationAction(joint_positions=target))
        for _ in range(120): world.step(render=False)
        final=np.asarray(arm.get_joint_positions())
        assert np.isfinite(final).all()
        response={side:float(final[names.index(side+'_joint1')]-q[names.index(side+'_joint1')]) for side in ('left','right')}
        assert all(.002 < value < .03 for value in response.values()), response
        report=dict(status='passed',dof_names=names,motor_response_rad=response,
                    scope='Native PhysX dual-arm articulation smoke; no policy or task-success validation')
        (a.bundle/'dual_arm_isaac_smoke.json').write_text(json.dumps(report,indent=2)+'\n')
        (a.bundle/'dual_arm_isaac_smoke_error.txt').unlink(missing_ok=True)
        print(json.dumps(report),flush=True)
    except BaseException:
        import traceback
        (a.bundle/"dual_arm_isaac_smoke_error.txt").write_text(traceback.format_exc())
        raise
    finally: app.close()

if __name__=='__main__':main()
