"""Dashboard-owned ARX task instances using the existing host lifecycle."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from services.arx import host

TASKS = {name: Path(f'/opt/zetta-rsr/code/Agentic-Embodied/runs/pi05_aligned_{name}_room_test1/episode_000000') for name in ('pen', 'laptop', 'water')}


class Instances:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = self.directory / 'instances.lock'

    def _manifest(self, task):
        if task not in TASKS:
            raise ValueError('unknown task')
        return self.directory / (task + '.json')

    def status(self, task):
        path = self._manifest(task)
        if not path.exists():
            return {'status': 'not_started', 'alive': False}
        result = json.loads(path.read_text())
        if result.get('root'):
            try:
                info = host.state(result['root'])
                result.update({k: info.get(k) for k in ('status', 'alive', 'root', 'pid', 'instance_id', 'episode', 'error')})
            except (OSError, ValueError, KeyError):
                if result.get('status') != 'launching':
                    result.update(status='failed', alive=False)
        return result

    def start(self, task):
        path = self._manifest(task)
        with self.lock.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            previous = self.status(task)
            if previous.get('alive') or previous.get('status') == 'launching':
                return previous
            name = f'env-{task}-{uuid.uuid4().hex[:10]}'
            root = host.RUNTIME / name
            episode = TASKS[task]
            if task == 'pen':
                try:
                    current = json.loads((self.directory.parent / 'env-agent-state.json').read_text())['current']
                    if current['phase'] == 'task_instruction_published' and current['reset_verification']['matched']:
                        episode = Path(current['variant_path']).resolve(strict=True)
                        if not episode.is_relative_to((self.directory.parent / 'variants').resolve()):
                            raise ValueError('variant outside Env-agent directory')
                except (OSError, KeyError, TypeError):
                    pass
            value = {'task': task, 'root': str(root), 'episode': str(episode), 'status': 'launching', 'alive': False, 'requested_at': time.time()}
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(value))
            temporary.replace(path)
            command = [sys.executable, '-m', 'services.arx.env_instances', 'launch', '--task', task, '--directory', str(self.directory), '--name', name]
            with (self.directory / (name + '.log')).open('ab') as log:
                subprocess.Popen(command, cwd=host.PROJECT, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
            return value

    def stop(self, task):
        with self.lock.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = self.status(task)
            if current.get('alive'):
                return host.stop(current['root'])
            return current


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['launch'])
    parser.add_argument('--task', required=True, choices=TASKS)
    parser.add_argument('--directory', required=True)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    manager = Instances(args.directory)
    path = manager._manifest(args.task)
    try:
        episode = json.loads(path.read_text())['episode']
        command = [sys.executable, '-m', 'services.arx.host', 'start', '--name', args.name, '--episode', episode, '--host-python', sys.executable]
        environment = dict(os.environ)
        environment['RAX_SKILL_LIBRARY'] = str(Path(args.directory).resolve() / 'skill-library')
        environment.update(GIT_CONFIG_COUNT='1', GIT_CONFIG_KEY_0='safe.directory',
                           GIT_CONFIG_VALUE_0=str(host.RUNTIME / 'skill-library/arx/.git'))
        completed = subprocess.run(command, cwd=host.PROJECT, text=True, capture_output=True, env=environment)
        if completed.returncode:
            raise RuntimeError(completed.stderr[-3000:] or completed.stdout[-3000:])
        result = json.loads(completed.stdout.strip().splitlines()[-1])
        result['task'] = args.task
    except Exception as exc:
        result = {'task': args.task, 'root': str(host.RUNTIME / args.name), 'status': 'failed', 'alive': False, 'error': str(exc)}
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result))
    temporary.replace(path)


if __name__ == '__main__':
    main()
