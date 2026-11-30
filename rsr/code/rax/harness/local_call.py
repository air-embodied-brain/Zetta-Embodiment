"""Inspect or call a local Robo Work session's MCP tools."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BRIDGE = ROOT / 'harness/codex_cli/mcp_bridge.py'
PROTOCOL_VERSION = '2025-06-18'


def request(socket_path, method, params, scope='agent', *, bridge=BRIDGE):
    path = Path(socket_path)
    if scope not in ('agent', 'assistance'):
        raise ValueError('Unsupported MCP scope')
    if scope == 'assistance':
        path = path.with_name('assistance.sock')
    process = subprocess.Popen([sys.executable, '-B', str(bridge), str(path)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, encoding='utf-8',
                               errors='replace')

    def receive():
        line = process.stdout.readline()
        if not line:
            process.wait(timeout=10)
            raise RuntimeError('Local MCP bridge closed: ' + process.stderr.read())
        return json.loads(line)

    try:
        process.stdin.write(json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize',
            'params': {'protocolVersion': PROTOCOL_VERSION, 'capabilities': {},
                       'clientInfo': {'name': 'local-robo-work-call', 'version': '1'}}}) + '\n')
        process.stdin.flush()
        initialized = receive()
        if 'error' in initialized:
            raise RuntimeError(json.dumps(initialized['error']))
        process.stdin.write(json.dumps({'jsonrpc': '2.0', 'id': 2, 'method': method,
                                        'params': params}) + '\n')
        process.stdin.flush()
        response = receive()
        if response.get('id') != 2:
            raise RuntimeError('Local MCP response identity mismatch')
        if 'error' in response:
            raise RuntimeError(json.dumps(response['error']))
        return response['result']
    finally:
        process.stdin.close()
        process.wait(timeout=10)


def save_images(result, destination):
    folder = Path(destination).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    count = 0
    for block in result.get('content', []):
        if block.get('type') != 'image':
            continue
        count += 1
        (folder / f'image-{count}.png').write_bytes(base64.b64decode(block['data'], validate=True))
    reply = dict(result, content=[b for b in result.get('content', []) if b.get('type') != 'image'])
    (folder / 'reply.json').write_text(json.dumps(reply, indent=2), encoding='utf-8')
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--scope', choices=('agent', 'assistance'), default='agent')
    parser.add_argument('--images', help='New directory under sessions/<session>/inspection')
    parser.add_argument('tool', help='Tool name, or "list"')
    parser.add_argument('arguments', nargs='?', default='{}')
    args = parser.parse_args(argv)
    from services.arx.work import inspect
    session = inspect(args.session)
    socket_path = Path(session['root']) / ('robot.sock' if args.scope == 'agent' else 'assistance.sock')
    if args.tool == 'list':
        result = request(socket_path, 'tools/list', {}, args.scope)
    else:
        result = request(socket_path, 'tools/call',
                         {'name': args.tool, 'arguments': json.loads(args.arguments)}, args.scope)
    if args.images:
        workspace = (ROOT / 'sessions' / args.session / 'inspection').resolve()
        destination = (workspace / args.images).resolve()
        if not destination.is_relative_to(workspace):
            raise ValueError('Inspection path escapes local session')
        print('Image blocks:', save_images(result, destination))
    print(json.dumps(result, ensure_ascii=True, indent=2))
    if result.get('isError'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
