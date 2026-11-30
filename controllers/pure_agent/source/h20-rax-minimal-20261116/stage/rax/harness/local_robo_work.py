"""Local Robo Work lifecycle entrypoint with optional explicit Codex launch."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STARTUP_WAIT = 300
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def dispatch(command, *, work=None, session_id=None, wait=0, service=None, poll=0.1):
    """Dispatch one local Robo Work request and optionally wait for host readiness."""
    if service is None:
        from services.arx import work as service
    if command in ('start-normal', 'start-reset', 'resume-normal', 'resume-reset', 'retry-normal', 'retry-reset'):
        if not isinstance(work, dict):
            raise ValueError('Request JSON is required')
        kind = command.rsplit('-', 1)[1]
        if work.get('kind') != kind:
            raise ValueError('Command/work kind mismatch')
        result = service.submit(work, resume=command.startswith('resume-'), retry=command.startswith('retry-'))
        if wait <= 0:
            return result
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            result = service.inspect(work['session_id'])
            host = result.get('host', {})
            if host.get('alive') and host.get('status') == 'ready':
                return result
            if result.get('status') == 'failed' or host.get('status') in ('failed', 'closed', 'exited'):
                raise RuntimeError(json.dumps(result))
            time.sleep(min(poll, max(0, deadline - time.monotonic())))
        raise TimeoutError('Startup is pending; use status/attach for this same session and request ID')
    if command in ('status', 'attach'):
        if not session_id:
            raise ValueError('Session ID required')
        return service.inspect(session_id)
    if command == 'finish':
        if not session_id:
            raise ValueError('Session ID required')
        return service.finish(session_id)
    raise ValueError('Unsupported local Robo Work command')


def handoff(session, *, codex='codex'):
    """Return local agent handoff data only after the owning host is ready."""
    host = session.get('host', {})
    if not host.get('alive') or host.get('status') != 'ready':
        raise RuntimeError('Session host is not ready; inspect status before agent dispatch')
    workspace = Path(session.get('workspace', Path(session['root']) / 'agent-workspace')).resolve()
    root = Path(session['root']).resolve()
    if not workspace.is_relative_to(root) or not workspace.is_dir():
        raise ValueError('Session workspace must exist under its owned runtime root')
    if not (workspace / 'AGENTS.md').is_file():
        raise ValueError('Session workspace is missing AGENTS.md')
    prompt = ('Read AGENTS.md and call arx_status. Follow AGENTS.md. Retry transient '
              'Gemini/provider errors with bounded backoff; do not retry validation, '
              'authorization, billing, or malformed-request errors.')
    return {'local_workspace': str(workspace), 'prompt': prompt,
            'codex_command': [codex, '--cd', str(workspace), 'exec', prompt],
            'model_launch_required': True}


def prepare_agent(session, *, codex=None, codex_home=None):
    """Prepare Codex to use the user's existing credentials and config."""
    from harness.codex_cli.launcher import codex_binary
    handoff_data = handoff(session, codex=codex or 'codex')
    root = Path(session['root']).resolve()
    home = Path(codex_home or (Path.home() / '.codex')).expanduser().resolve()
    for required in ('auth.json', 'config.toml'):
        if not (home / required).is_file():
            raise FileNotFoundError(f'Codex home is missing {required}: {home}')
    try:
        binary = codex_binary(codex)
    except RuntimeError as exc:
        raise RuntimeError('Codex CLI binary is required') from exc
    socket_path = str(root / 'robot.sock')
    bridge = Path(__file__).with_name('codex_cli') / 'mcp_bridge.py'
    overrides = [
        'approval_policy="on-request"',
        'sandbox_mode="workspace-write"',
        f'mcp_servers.robot.command={json.dumps(sys.executable)}',
        'mcp_servers.robot.args=' + json.dumps(['-I', str(bridge.resolve()), socket_path]),
    ]
    handoff_data.update(codex=binary, codex_home=str(home), socket=socket_path,
                        codex_config=str(home / 'config.toml'),
                        codex_auth=str(home / 'auth.json'))
    handoff_data['codex_command'][0] = binary
    handoff_data['codex_command'][-1:-1] = ['--approve-for-me'] + [
        arg for value in overrides for arg in ('--config', value)]
    return handoff_data


def launch_agent(prepared, *, runner=subprocess.run):
    """Run Codex in the session workspace using the configured user Codex home."""
    environment = dict(os.environ)
    environment.update(CODEX_HOME=prepared['codex_home'], RAX_MCP_SOCKET=prepared['socket'])
    return runner(prepared['codex_command'], cwd=prepared['local_workspace'],
                  env=environment, check=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('start-normal', 'resume-normal', 'start-reset',
                                             'resume-reset', 'retry-normal', 'retry-reset', 'status', 'attach', 'finish'))
    parser.add_argument('--request', type=Path)
    parser.add_argument('--session')
    parser.add_argument('--wait', type=int, default=DEFAULT_STARTUP_WAIT,
                        help=f'Maximum seconds to wait for Isaac Sim readiness (default: {DEFAULT_STARTUP_WAIT})')
    parser.add_argument('--codex', action='store_true', help='Print a Codex CLI handoff command')
    parser.add_argument('--launch-agent', action='store_true', help='Run Codex after host readiness')
    parser.add_argument('--codex-binary')
    parser.add_argument('--codex-home', type=Path,
                        help='Codex home containing auth.json and config.toml (default: ~/.codex)')
    args = parser.parse_args(argv)
    if args.launch_agent and args.wait <= 0:
        parser.error('--launch-agent requires a positive --wait readiness timeout')
    request = json.loads(args.request.read_text(encoding='utf-8-sig')) if args.request else None
    result = dispatch(args.command, work=request, session_id=args.session, wait=args.wait)
    if args.launch_agent:
        if args.command not in ('start-normal', 'start-reset', 'resume-normal', 'resume-reset', 'retry-normal', 'retry-reset'):
            raise ValueError('--launch-agent requires a start/resume command')
        prepared = prepare_agent(result, codex=args.codex_binary, codex_home=args.codex_home)
        raise SystemExit(launch_agent(prepared).returncode)
    if args.codex:
        if args.command in ('status', 'attach'):
            result['agent_handoff'] = prepare_agent(result, codex=args.codex_binary,
                                                    codex_home=args.codex_home)
        else:
            raise ValueError('--codex is only valid with status or attach')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
