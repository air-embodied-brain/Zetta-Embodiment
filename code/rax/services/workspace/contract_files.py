"""MCP_CONTRACT.json and MCP_SESSION.md: the session's tool list in the workspace."""
import json
from pathlib import Path


def describe(setup) -> str:
    if setup.robot == 'arx':
        geometry = ('RGB, measured state and capture-matched optical transforms are supplied. The persistent SSH host '
                    'provides arx_pixel_to_position, arx_frames and arx_recording; originals remain on H20.'
                    if setup.camera_geometry else 'Use RGB images only for perception; ignore depth summaries.')
    elif setup.camera_geometry:
        geometry = 'RGB images, depth and camera calibration are supplied.'
    else:
        geometry = 'Only RGB images and measured robot state are supplied.'
    if setup.robot == 'arx':
        geometry += ' Observations include robot_state: measured wrist/head/base poses and joint positions, with explicitly labeled fixed or measured lift displacement and unavailable fields.'
    listing = ('Tools: ' + ', '.join(f'`{name}`' for name in setup.tools)
               + '. The live tool schemas give arguments and limits. `status` reports the session budgets '
               'and the live robot; `request_operator` asks the human operator for help or a scene reset.')
    if setup.robot == 'arx':
        listing += ' ARX Context controllers use controller.sock: observation/state/motion/Gemini only, no evaluation or self-contact reports. Agents assisting code use assistance.sock without evaluation. Agent evaluation is for development or terminal assessment. Self-contact reports are agent-only; base movement is available to code as well. In continuous mode physics advances during idle/model calls while joint targets hold; arx_hold does not pause it. Scoring and self-contact do not end the episode.'
        if setup.zeva:
            listing += ' arx.zeva(max_chunks) obtains fresh policy observations and runs the configured external VLA action prefixes; max_chunks is 1..4. It is available through controller.sock.'
        listing += ' Routine full-scene reset in the managed local SSH path uses harness/next_trial.py; request_operator is not an automatic reset. Robot-only reset preserves task objects and counters.'
    environment = 'Isaac Sim simulation' if setup.robot == 'arx' else 'real hardware'
    return (f'# Session tools\n\nRobot: {setup.context()["robot"]["name"]} ({environment}). '
            f'Observation profile: {setup.observation_profile}.\n\n{geometry}\n\n{listing}\n')


def manifest(setup):
    value={'robot': setup.robot, 'observation_profile': setup.observation_profile,
            'subagents': setup.subagents, 'tools': list(setup.tools)}
    if setup.robot=='arx':
        from services.arx.access import CONTROLLER_TOOLS
        value['controller_tools']=[n for n in setup.tools if n in CONTROLLER_TOOLS]
        value['agent_only_tools']=[n for n in setup.tools if n not in CONTROLLER_TOOLS]
        value['simulation_modes']=['on_demand','continuous']
    return value


def write_contract(workspace, setup):
    workspace = Path(workspace)
    (workspace / 'MCP_CONTRACT.json').write_text(json.dumps(manifest(setup), indent=2) + '\n')
    (workspace / 'MCP_SESSION.md').write_text(describe(setup))
