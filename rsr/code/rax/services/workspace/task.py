"""Task documents from operator configuration and authoritative episode metadata.

The export package reads task.yaml as JSON; use the same format without importing
Isaac or interpreting episode content as a workspace template.
"""
import json
from pathlib import Path


def task_document(config):
    text = f'# Task: {config.task}\n\n'
    if config.robot != 'arx':
        return text + config.task_description.strip() + '\n'
    episode = Path(config.backend_options['episode']).resolve()
    task = json.loads((episode / 'task.yaml').read_text())
    instruction = task.get('instruction')
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('ARX task.yaml must contain a nonempty instruction')
    supplied = config.backend_options.get('task_file')
    if supplied:
        text = Path(supplied).read_text(encoding='utf-8') + '\n\n'
    else:
        text += '## Episode instruction (verbatim)\n\n' + instruction + '\n\n'
    if config.task_description.strip():
        text += '## Operator guidance\n\n' + config.task_description.strip() + '\n\n'
    metadata = {key: task[key] for key in ('name', 'starting_scenes', 'max_steps', 'success', 'failure')
                if key in task}
    text += ('## Episode criteria\n\nEpisode: `' + str(episode) + '`\n\n'
             'The following metadata is copied without changing thresholds or evaluator IDs.\n\n'
             '```json\n' + json.dumps(metadata, indent=2, ensure_ascii=False) + '\n```\n\n'
             'Read `arx_status` and fresh `arx_observe` images before acting. Check '
             '`arx_evaluate` before and after each run; preserve its raw output and '
             'visual evidence in `memory/RUNS.md`. Partial progress is not success. '
             'If the evaluator is `unscored`, explicitly report that evaluator-confirmed '
             'success is unavailable and assess the instruction using images.\n\n'
             '`request_operator` kind `reset` asks for host assistance; it does not '
             'reload the simulator. Wait for explicit reload confirmation and fresh '
             'observations before counting a new episode. Do not claim repeatability '
             'when no reload was available.\n')
    if task.get('success', {}).get('evaluator') == 'water_pour_progress_v1':
        text += ('\n## PourWater success evaluation\n\n'
                 'Use `arx_evaluate` as the success authority and record its `criteria`. '
                 'This evaluator accumulates three milestones across the episode: kettle lift, '
                 'the required fluid fraction inside the upright cup, and cup lift. '
                 'The exact thresholds are in the metadata above. `achieved` is sticky; '
                 '`current` describes the present state. Visual progress alone is not scored success. '
                 'Inspect images alongside the score and report spills or final-state limitations.\n')
    return text


def write_task(config, workspace):
    path = Path(workspace) / 'TASK.md'
    path.write_text(task_document(config))
    return path
