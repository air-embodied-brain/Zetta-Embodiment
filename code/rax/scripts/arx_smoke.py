"""Deterministic ARX backend smoke run for the three packaged fixtures."""
import json
import os
import sys
from pathlib import Path

from services.arx.backend import ArxBackend


class Config:
    def __init__(self, episode, export_path):
        self.backend_options = {'episode': str(episode), 'export_path': str(export_path), 'headless': True}


def run(episode, export_path):
    if str(export_path.parent) not in sys.path:
        sys.path.insert(0, str(export_path.parent))
    backend = ArxBackend(Config(episode, export_path))
    from export.video import ThreeViewRecorder
    scene_name = episode.parent.name
    result_root = Path(os.environ.get('ARX_RESULT_DIR', '/opt/zetta-rsr/code/rax/artifacts/arx-m1'))
    result_root.mkdir(parents=True, exist_ok=True)
    recorder = None
    record = {'episode': str(episode), 'tools': [tool['name'] for tool in backend.tools()]}
    try:
        backend.start()
        record['status_before'] = backend.call('arx_status', {})[0]
        observation, images = backend.call('arx_observe', {})
        recorder = ThreeViewRecorder(result_root / f'{scene_name}.mp4')
        recorder.append(backend._session.observe())
        record['observe'] = {'value': observation, 'image_count': len(images)}
        record['move'] = backend._tools.move_eef([0.001, 0.0, 0.0], capture=recorder.append)
        record['gripper'] = backend.call('arx_gripper', {'opening': 0.5})[0]
        recorder.append(backend._session.observe())
        record['evaluate'] = backend.call('arx_evaluate', {})[0]
        record['status_after'] = backend.call('arx_status', {})[0]
        record['ok'] = True
    except Exception as exc:
        record['ok'] = False
        record['error'] = {'type': type(exc).__name__, 'message': str(exc)}
        raise
    finally:
        if recorder is not None:
            recorder.close()
            record['video'] = str(recorder.output)
        # Persist before Isaac's app shutdown: Kit may terminate the interpreter.
        output = Path(os.environ.get('ARX_SMOKE_RECORD', str(result_root / f'{scene_name}.json')))
        output.write_text(json.dumps(record, indent=2, default=str) + '\n')
        backend.close()
        record['closed'] = True
    return record


if __name__ == '__main__':
    root = Path(os.environ.get('ARX_TEST_RUNS', '/opt/zetta-rsr/code/Agentic-Embodied/runs'))
    export = Path(os.environ.get('ARX_EXPORT', '/opt/zetta-rsr/code/Agentic-Embodied/export'))
    name = os.environ.get('ARX_SCENE')
    if not name:
        raise SystemExit('set ARX_SCENE to one fixture name; run each scene in a fresh process')
    record = run(root / name / 'episode_000000', export)
    output = Path(os.environ.get('ARX_SMOKE_RECORD', str(Path(__file__).resolve().parents[1] / 'artifacts/arx-m1' / f'{name}.json')))
    output.write_text(json.dumps(record, indent=2, default=str) + '\n')
    print(output)
