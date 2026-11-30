"""Native Codex launcher sharing the Claude workspace and MCP frontend.

This first runtime slice deliberately keeps process ownership small: Codex owns only
the model process, while the controller/frontend remains the sole robot owner.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from harness.codex_cli.configuration import subagent_settings, write_config
from harness.claude_cli.launcher import socket_path, populate_workspace

HOME_NAME = 'codex-home'
WORKSPACE_NAME = 'agent-workspace'
BRIDGE = Path(__file__).with_name('mcp_bridge.py')


def codex_binary(path=None):
    value = path or shutil.which('codex')
    if not value or not Path(value).is_file():
        raise RuntimeError('Codex CLI binary is required')
    return str(Path(value).resolve())


def deploy(config, *, codex=None, provider_home=None):
    root = Path(config.root); root.mkdir(parents=True, exist_ok=True)
    workspace, home = root / WORKSPACE_NAME, root / HOME_NAME
    if workspace.exists() or home.exists():
        raise FileExistsError('Use a fresh session root')
    workspace.mkdir(); home.mkdir(mode=0o700)
    populate_workspace(config, workspace, gemini=False)
    socket = socket_path(root)
    bridge = str(BRIDGE)
    write_config(home / 'config.toml', {
        **subagent_settings(config.subagents),
        'approval_policy': 'never', 'sandbox_mode': 'workspace-write',
        'web_search': 'disabled',
        'mcp_servers': {'robot': {'command': sys.executable, 'args': ['-I', bridge, str(socket)]}},
    })
    (root / 'codex-session.json').write_text(json.dumps({'cli': 'codex', 'workspace': str(workspace),
                                                         'codex_home': str(home), 'socket': str(socket)}, indent=2) + '\n')
    return {'workspace': workspace, 'codex_home': home, 'codex': codex_binary(codex), 'socket': socket}


def command(config, deployed, prompt, *, resume=False):
    args = [deployed['codex'], '--cd', str(deployed['workspace']), 'exec']
    if resume: args += ['resume', '--last']
    args.append(prompt)
    return args


def launch(config, deployed, *, prompt, resume=False, capture=False):
    env = {'HOME': str(deployed['codex_home']), 'CODEX_HOME': str(deployed['codex_home']),
           'RAX_MCP_SOCKET': str(deployed['socket']), 'PYTHONPATH': str(deployed['workspace']),
           'PATH': os.pathsep.join([str(Path(deployed['codex']).parent), '/usr/bin', '/bin'])}
    streams = {'stdout': subprocess.PIPE, 'stderr': subprocess.PIPE, 'text': True} if capture else {}
    return subprocess.run(command(config, deployed, prompt, resume=resume), cwd=deployed['workspace'],
                          env=env, check=False, **streams)


def redeploy(config, codex=None):
    root = Path(config.root); session = json.loads((root / 'codex-session.json').read_text())
    deployed = {'workspace': root / WORKSPACE_NAME, 'codex_home': root / HOME_NAME,
                'socket': Path(session['socket']), 'codex': codex_binary(codex)}
    # Harness files are refreshed while TASK.md and agent-owned work remain untouched.
    return deployed
