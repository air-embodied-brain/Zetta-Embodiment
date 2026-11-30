"""Read-only loopback dashboard for an EnvSimulationRuntime state file."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
from pathlib import Path
import secrets
import urllib.parse
import numpy as np
import subprocess
import sys
import uuid
import shutil
import sqlite3
from services.arx.env_instances import Instances


STATIC = Path(__file__).with_name("static")
COOKIE = "env_agent_dashboard_token"
ASSETS = {"/": ("env_dashboard.html", "text/html; charset=utf-8"), "/env-dashboard.js": ("env_dashboard.js", "application/javascript; charset=utf-8")}


def project_candidates(state):
    current = state.get('current') or {}
    preview = current.get('scene_preview') or {}
    path = Path(preview.get('path', ''))
    try:
        geometry = json.loads(path.with_suffix('.geometry.json').read_text())['cameras'][preview['camera']]
        with np.load(path.parent / geometry['ray_file']) as data:
            rays = data[preview['camera']]
        inverse = np.linalg.inv(np.asarray(geometry['T_world_from_optical']))
        projected = []
        for target in current.get('candidate_group_targets', []):
            pen = target['scene_parameters']['pen']
            optical = inverse @ np.array([*pen['world_translation_m'], 1.0])
            if optical[2] <= 0:
                continue
            direction = optical[:2] / optical[2]
            distances = np.sum((rays[..., :2] - direction) ** 2, axis=2)
            y, x = np.unravel_index(np.argmin(distances), distances.shape)
            if distances[y, x] > 0.0001 or x in (0, rays.shape[1]-1) or y in (0, rays.shape[0]-1):
                continue
            projected.append({'slot': pen['placement_slot'], 'x': float(x / rays.shape[1]), 'y': float(y / rays.shape[0])})
        current['preview_projections'] = projected
    except (OSError, ValueError, KeyError, TypeError, np.linalg.LinAlgError):
        current['preview_projections'] = []
    return state


def summarize_task_pool(path, task):
    """Aggregate one task without exposing assignments or treating labels as proof."""
    path = Path(path)
    if not path.is_file():
        return {'available': False}
    result = {'available': True, 'groups': 0, 'candidate_count': 0, 'pending': 0,
              'leased': 0, 'completed': 0, 'reported_success': 0,
              'reported_failure': 0, 'other_outcomes': 0}
    try:
        with sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=2) as db:
            result['groups'] = db.execute('SELECT COUNT(DISTINCT group_id) FROM candidates WHERE task=?', (task,)).fetchone()[0]
            for status, count in db.execute('SELECT status, COUNT(*) FROM candidates WHERE task=? GROUP BY status', (task,)):
                result['candidate_count'] += count
                if status in ('pending', 'leased', 'completed'):
                    result[status] = count
            for (payload,) in db.execute('SELECT payload FROM outcomes WHERE task=?', (task,)):
                try:
                    value = json.loads(payload)
                    status = value.get('status') if value.get('source') == 'robo_agent' else None
                    key = {'success':'reported_success', 'failure':'reported_failure'}.get(status, 'other_outcomes')
                except (TypeError, ValueError, AttributeError):
                    key = 'other_outcomes'
                result[key] += 1
    except sqlite3.Error:
        return {'available': False}
    return result


class Handler(BaseHTTPRequestHandler):
    state_path: Path
    token: str

    def do_POST(self):
        if not self._authorized():
            self._send(HTTPStatus.UNAUTHORIZED, b'token required', 'text/plain'); return
        origin = self.headers.get('Origin', '')
        if origin and origin != 'http://' + self.headers.get('Host', ''):
            self._send(HTTPStatus.FORBIDDEN, b'origin denied', 'text/plain'); return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length < 1 or length > 1024:
                raise ValueError('invalid request length')
            data = json.loads(self.rfile.read(length))
            if self.path in ('/api/batch/start', '/api/batch/reset'):
                if shutil.disk_usage('/opt/zetta-rsr/code/rax').free < 10 * 1024**3:
                    raise ValueError('服务器 /data4 可用空间不足 10 GiB，无法安全创建或重置实例；请先清理或扩容')
                task = data.get('task')
                if task not in ('pen', 'laptop', 'water'):
                    raise ValueError('unknown task')
                base = (self.state_path.parent.parent / 'parallel-development').resolve()
                base.mkdir(parents=True, exist_ok=True)
                project = Path('/opt/zetta-rsr/code/rax-env-agent-dingxin')
                python = '/opt/external/miniconda3/envs/zetta-isaacsim/bin/python'
                if self.path.endswith('/start'):
                    count = data.get('count')
                    if type(count) is not int or not 1 <= count <= 8:
                        raise ValueError('instance count must be 1..8')
                    root = base / (task + '-' + uuid.uuid4().hex[:12])
                    args = ['create', '--root', str(root), '--task', task, '--count', str(count)]
                else:
                    batch = data.get('batch', '')
                    worker = data.get('worker', '')
                    if not isinstance(batch, str) or not batch.startswith(task + '-') or Path(batch).name != batch:
                        raise ValueError('invalid batch')
                    root = (base / batch).resolve(strict=True)
                    if not root.is_relative_to(base):
                        raise ValueError('invalid batch path')
                    state = json.loads((root / 'batch.json').read_text())
                    entry = next((row for row in state.get('instances', []) if row.get('worker') == worker), None)
                    if state.get('task') != task or entry is None:
                        raise ValueError('unknown worker')
                    if state.get('phase') not in ('ready_for_task', 'error'):
                        raise ValueError('批次仍在准备或重置，请等待完成')
                    if entry.get('status') != 'error':
                        if entry.get('status') != 'ready_for_task':
                            raise ValueError('实例仍在准备或重置，请等待完成')
                        from services.arx.host import state as host_state
                        try:
                            info = host_state(entry['host_root'])
                        except (OSError, KeyError, ValueError):
                            info = {}
                        if info.get('alive') and info.get('status') == 'ready':
                            raise ValueError('实例当前运行正常，无需 simulator reset')
                    args = ['reset', '--root', str(root), '--worker', worker]
                log = base / (root.name + '.launcher.log')
                with log.open('ab') as stream:
                    subprocess.Popen([python, '-m', 'services.env_agent.parallel_batch', *args], cwd=project, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream, start_new_session=True)
                self._send(HTTPStatus.ACCEPTED, json.dumps({'batch': root.name}).encode(), 'application/json')
                return
            manager = Instances(self.state_path.parent / 'instances')
            if self.path == '/api/instances/start' and shutil.disk_usage('/opt/zetta-rsr/code/rax').free < 10 * 1024**3:
                raise ValueError('服务器 /data4 可用空间不足 10 GiB，无法安全启动实例；请先清理或扩容')
            if self.path == '/api/instances/start':
                value = manager.start(data['task'])
            elif self.path == '/api/instances/stop':
                value = manager.stop(data['task'])
            else:
                self._send(HTTPStatus.NOT_FOUND, b'not found', 'text/plain'); return
            self._send(HTTPStatus.OK, json.dumps(value).encode(), 'application/json')
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            self._send(HTTPStatus.BAD_REQUEST, str(exc).encode(), 'text/plain')

    def log_message(self, format_string, *args):
        return

    def _authorized(self) -> bool:
        supplied = self.headers.get("X-Env-Agent-Token", "")
        if not supplied:
            try:
                cookie = SimpleCookie(self.headers.get("Cookie", "")).get(COOKIE)
                supplied = cookie.value if cookie else ""
            except Exception:
                supplied = ""
        return bool(supplied) and hmac.compare_digest(supplied, self.token)

    def _send(self, status: HTTPStatus, data: bytes, content_type: str, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; script-src 'self'; connect-src 'self'")
        for key, value in headers:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def _live_image(self) -> bytes | None:
        """Return the latest declared recording image, confined to ARX runtime."""
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            monitor = state.get("current", {}).get("live_monitor", {})
            root = Path(monitor["recording_root"]).resolve(strict=True)
            runtime_root = self.state_path.resolve().parents[2]
            if not root.is_relative_to(runtime_root):
                return None
            latest = json.loads((root / "latest.json").read_text(encoding="utf-8"))
            image = str(latest["images"][monitor.get("camera", "front_rgb")])
            if Path(image).name != "front_rgb.png":
                return None
            image_path = (root / image).resolve(strict=True)
            if not image_path.is_relative_to(root):
                return None
            return image_path.read_bytes()
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return None

    def _parallel_frame(self, task, batch_name, worker, sequence=None):
        # Resolve only an instance recorded in a task batch, never a supplied path.
        try:
            base = (self.state_path.parent.parent / 'parallel-development').resolve(strict=True)
            if not isinstance(batch_name, str) or not batch_name.startswith(task + '-') or Path(batch_name).name != batch_name:
                return None
            batch_root = (base / batch_name).resolve(strict=True)
            if not batch_root.is_relative_to(base):
                return None
            batch = json.loads((batch_root / 'batch.json').read_text())
            if batch.get('task') != task:
                return None
            entry = next(x for x in batch['instances'] if x['worker'] == worker)
            host = Path(entry['host_root']).resolve(strict=True)
            runtime = self.state_path.resolve().parents[2]
            if not host.is_relative_to(runtime) or not host.name.startswith('envb-'):
                return None
            frames = (host / 'agent-workspace/runtime/frames').resolve(strict=True)
            latest = json.loads((frames / 'latest.json').read_text())
            seq = latest['sequence'] if sequence is None else int(sequence)
            if seq < 0 or seq > 99999999:
                return None
            frame = (frames / f'{seq:08d}').resolve(strict=True)
            if not frame.is_relative_to(frames):
                return None
            return batch, entry, frames, frame, seq, latest
        except (OSError, ValueError, KeyError, TypeError, StopIteration, IndexError):
            return None

    def _parallel_projection(self, task, batch, entry):
        info = self._parallel_frame(task, batch['batch_id'], entry['worker'])
        if not info:
            return None
        try:
            _, _, frames, frame, seq, latest = info
            meta = json.loads((frame / 'metadata.json').read_text())
            geom = meta['metadata']['camera_geometry']['cameras']['front_rgb']
            rays_path = (frames / geom['ray_file']).resolve(strict=True)
            if not rays_path.is_relative_to(frames):
                return None
            with np.load(rays_path) as data:
                rays = data['front_rgb']
            inverse = np.linalg.inv(np.asarray(geom['T_world_from_optical']))
            points = []
            for candidate in batch.get('candidates', []):
                optical = inverse @ np.array([*candidate['expected_position_m'], 1.0])
                if optical[2] <= 0:
                    continue
                distances = np.sum((rays[..., :2] - optical[:2] / optical[2]) ** 2, axis=2)
                y, x = np.unravel_index(np.argmin(distances), distances.shape)
                if distances[y, x] > .0001 or x in (0, rays.shape[1]-1) or y in (0, rays.shape[0]-1):
                    continue
                points.append({'id': candidate['id'], 'x': float(x / rays.shape[1]), 'y': float(y / rays.shape[0])})
            return {'sequence': seq, 'captured_at': meta.get('wall_time', latest.get('wall_time')), 'points': points}
        except (OSError, ValueError, KeyError, TypeError, np.linalg.LinAlgError):
            return None

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        task = (query.get('task') or ['pen'])[0]
        if task not in ('pen', 'laptop', 'water'):
            self._send(HTTPStatus.BAD_REQUEST, b'invalid task', 'text/plain')
            return
        if path == '/api/batch/frame':
            if not self._authorized():
                self._send(HTTPStatus.UNAUTHORIZED, b'token required', 'text/plain'); return
            batch = (query.get('batch') or [''])[0]
            worker = (query.get('worker') or [''])[0]
            seq = (query.get('seq') or [''])[0]
            info = self._parallel_frame(task, batch, worker, seq)
            try:
                image = (info[3] / 'front_rgb.png').read_bytes() if info else None
            except OSError:
                image = None
            if image is None:
                self._send(HTTPStatus.NOT_FOUND, b'frame unavailable', 'text/plain'); return
            self._send(HTTPStatus.OK, image, 'image/png'); return
        if path == "/live/front_rgb.png":
            if not self._authorized():
                self._send(HTTPStatus.UNAUTHORIZED, b"Env-agent dashboard token required", "text/plain; charset=utf-8")
                return
            instance = Instances(self.state_path.parent / 'instances').status(task)
            image = None
            if instance.get('alive') and instance.get('root'):
                root = Path(instance['root']) / 'agent-workspace/runtime/frames'
                try:
                    latest = json.loads((root / 'latest.json').read_text())
                    frame = (root / latest['images']['front_rgb']).resolve(strict=True)
                    if frame.is_relative_to(root.resolve()) and frame.name == 'front_rgb.png':
                        image = frame.read_bytes()
                except (OSError, ValueError, KeyError):
                    pass
            if task == 'pen' and image is None:
                image = self._live_image()
            if image is None:
                self._send(HTTPStatus.SERVICE_UNAVAILABLE, b"live frame unavailable", "text/plain; charset=utf-8")
                return
            self._send(HTTPStatus.OK, image, "image/png")
            return
        if path == '/api/batches':
            if not self._authorized():
                self._send(HTTPStatus.UNAUTHORIZED, b'token required', 'text/plain'); return
            base = self.state_path.parent.parent / 'parallel-development'
            rows = []
            if base.is_dir():
                for state_path in sorted(base.glob(task + '-*/batch.json'), key=lambda p: p.stat().st_mtime, reverse=True):
                    try:
                        batch = json.loads(state_path.read_text())
                        for item in batch.get('instances', []):
                            item.pop('assignment', None)
                            item['frame'] = self._parallel_projection(task, batch, item) if item.get('host_root') else None
                            if item.get('status') == 'ready_for_task':
                                try:
                                    from services.arx.host import state as host_state
                                    info = host_state(item['host_root'])
                                    if not info.get('alive') or info.get('status') != 'ready':
                                        item.update(status='error', error='仿真实例已退出，必须重新 reset 和验收')
                                        batch['phase'] = 'error'
                                except (OSError, KeyError, ValueError):
                                    item.update(status='error', error='无法确认仿真实例状态')
                                    batch['phase'] = 'error'
                        rows.append(batch)
                    except (OSError, ValueError):
                        continue
            analysis = summarize_task_pool(base / 'shared-task-pool.sqlite', task)
            self._send(HTTPStatus.OK, json.dumps({'batches': rows[:10], 'analysis': analysis}).encode(), 'application/json')
            return
        if path.startswith("/preview/"):
            if not self._authorized():
                self._send(HTTPStatus.UNAUTHORIZED, b"Env-agent dashboard token required", "text/plain; charset=utf-8")
                return
            name = Path(path.removeprefix("/preview/")).name
            preview = (self.state_path.parent / "previews" / name if task == 'pen' else self.state_path.parent / 'task-previews' / task / name)
            if not name.endswith(".png") or not preview.is_file():
                self._send(HTTPStatus.NOT_FOUND, b"preview not found", "text/plain; charset=utf-8")
                return
            self._send(HTTPStatus.OK, preview.read_bytes(), "image/png")
            return
        if path in ASSETS:
            if path == "/":
                query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                supplied = (query.get("token") or [""])[0]
                if supplied and hmac.compare_digest(supplied, self.token):
                    self._send(HTTPStatus.SEE_OTHER, b"", "text/plain", [("Location", "/"), ("Set-Cookie", f"{COOKIE}={self.token}; HttpOnly; SameSite=Strict; Path=/")])
                    return
            if not self._authorized():
                self._send(HTTPStatus.UNAUTHORIZED, b"Env-agent dashboard token required", "text/plain; charset=utf-8")
                return
            name, content_type = ASSETS[path]
            self._send(HTTPStatus.OK, (STATIC / name).read_bytes(), content_type)
            return
        if path != "/api/state":
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain; charset=utf-8")
            return
        if not self._authorized():
            self._send(HTTPStatus.UNAUTHORIZED, b'{"error":"token required"}', "application/json")
            return
        try:
            if task != 'pen':
                preview = self.state_path.parent / 'task-previews' / task / 'initial.png'
                value = {'task': task, 'current': {'execution_status': 'not_connected', 'candidate_group_targets': [], 'scene_preview': {'camera': 'front_rgb', 'url': '/preview/initial.png?task=' + task} if preview.is_file() else None}, 'events': [], 'completed': []}
                value['instance'] = Instances(self.state_path.parent / 'instances').status(task)
                self._send(HTTPStatus.OK, json.dumps(value).encode(), 'application/json; charset=utf-8')
                return
            value = project_candidates(json.loads(self.state_path.read_text(encoding="utf-8")))
            value['instance'] = Instances(self.state_path.parent / 'instances').status(task)
            self._send(HTTPStatus.OK, json.dumps(value).encode(), "application/json; charset=utf-8")
        except (OSError, ValueError) as exc:
            self._send(HTTPStatus.SERVICE_UNAVAILABLE, json.dumps({"error": str(exc)}).encode(), "application/json; charset=utf-8")


def make_server(host: str, port: int, *, state_path: Path, token: str | None = None):
    handler = type("BoundEnvDashboard", (Handler,), {"state_path": Path(state_path), "token": token or secrets.token_urlsafe(24)})
    return ThreadingHTTPServer((host, port), handler), handler.token


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    args = parser.parse_args()
    server, token = make_server(args.host, args.port, state_path=args.state)
    print(f"Env-agent dashboard: http://{args.host}:{server.server_address[1]}/?token={token}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
