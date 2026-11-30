"""Commission existing ARX tools on Isaac; no direct simulator action writes."""
import json
import os
import traceback
from pathlib import Path
from scripts.deployment.serve_arx_gateway import CoreFactory
from robots.arx.gateway.contracts import ToolRequest, RuntimeLimits
from robots.arx.trajectory_recorder import record_public_trajectory


def main():
    root = Path(__file__).resolve().parents[2]
    out = Path(os.environ.get('ARX_TRACE_OUTPUT', str(root / 'runs/arx_isaac_tool_sequence')))
    attempt = out / 'attempt'
    gateway = attempt / 'private/gateway'
    gateway.mkdir(parents=True, exist_ok=False)
    scene = root / 'runs/arx_pickup_test_tube_10_new/episode_000000'
    os.environ['ARX_SIM_BACKEND'] = 'isaacsim'
    core = None
    turns = []
    def call(stage, tool, arguments):
        snapshot = core.snapshot()
        request = ToolRequest(request_id=f'turn-{len(turns)}', decision_ref=f'decision-{len(turns)}',
            observation_id=snapshot['observation']['observation_id'], control_epoch=snapshot['control_epoch'],
            tool=tool, arguments=arguments, reason=stage)
        core.journal.register_decision(request, source='runner', evidence=snapshot)
        result = core.execute(request)
        turns.append(dict(stage=stage, request=request.model_dump(), result=result))
        (out/'turns.json').write_text(json.dumps(turns,indent=2))
        print(stage, result['status'], result['executed_steps'], result.get('result'), flush=True)
        if result['status'] != 'completed':
            raise RuntimeError(str(result))
        return result
    try:
        core = CoreFactory(scene=str(scene),mapping=str(scene/'mapping.json'),task=str(scene/'task.yaml'),
            contract=str(root/'robots/arx/manifests/task7_model_a.yaml'),output=str(gateway),seed=17,
            episode_id='isaac-tool-sequence',zeva_host='127.0.0.1',zeva_port=int(os.environ.get('ARX_TRACE_VLA_PORT', '5585')),
            limits=json.loads((root/'runs/arx_pure_vla_isaac_monitored2/runtime-limits.json').read_text()),
            calibration=str(root/'runs/arx_gateway_trace_episode000000_attempt1/robot_calibration.json'),
            privileged=True,inference_seed=17)(lambda:False,lambda phase:None)
        core.reset()
        call('vla_initial','arx.zeva',{'max_chunks':4})
        call('close_gripper','arx.set_gripper',{'opening':0.0,'max_steps':60})
        for stage,delta in [('down',[0.0,0.0,-0.01]),('left',[0.0,0.01,0.0])]:
            for i in range(5):
                call(f'{stage}_{i+1}_cm','arx.move_eef',{'delta_xyz_m':delta,'frame':'world','speed_m_s':0.03})
        call('open_gripper','arx.set_gripper',{'opening':1.0,'max_steps':60})
        for i in range(3):call(f'hold_second_{i+1}','arx.hold',{'steps':15})
        call('vla_final','arx.zeva',{'max_chunks':4})
        call('finish','arx.finish',{'reason':'Requested tool sequence complete'})
        (out/'result.json').write_text(json.dumps({'status':'completed','steps':core.step_index,'left':'world +Y','down':'world -Z'},indent=2))
    except BaseException:
        (out/'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        if core is not None:
            core.close()
            core.journal.close()
            record_public_trajectory(attempt,include_privileged_observations=True)
            core.backend.shutdown_runtime()

if __name__ == '__main__':main()
