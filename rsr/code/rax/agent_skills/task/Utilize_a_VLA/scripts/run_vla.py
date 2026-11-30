"""Run only Zeva actions on the currently bound episode."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from api.runtime import Context


def run(ctx, calls, chunks, seconds):
    report = {'kind': 'pure_vla', 'calls': [], 'frames': [], 'stop_reason': 'call_budget'}
    began = time.monotonic()
    initial = ctx.value('arx_observe')
    report['frames'].append(initial['frame_id'])
    report['instance_id'] = initial['episode_instance_id']
    for _ in range(calls):
        if time.monotonic()-began >= seconds:
            report['stop_reason'] = 'time_budget'
            break
        try:
            value = ctx.value('arx.zeva', max_chunks=chunks)
            report['calls'].append(value)
            obs = ctx.value('arx_observe')
            if obs['episode_instance_id'] != report['instance_id']:
                raise RuntimeError('Simulator instance changed during characterization')
            report['frames'].append(obs['frame_id'])
            if value.get('status') == 'error':
                report['stop_reason'] = 'tool_error'
                break
        except (RuntimeError, ConnectionError) as error:
            report.update(stop_reason='tool_error', error=str(error))
            break
    report['elapsed_s'] = time.monotonic()-began
    report['executed_steps'] = sum(call.get('executed_steps', 0) for call in report['calls'])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calls', type=int, required=True)
    parser.add_argument('--chunks', type=int, required=True)
    parser.add_argument('--seconds', type=float, required=True)
    args = parser.parse_args()
    with Context() as ctx:
        report = run(ctx, args.calls, args.chunks, args.seconds)
        ctx.write_text('output/zeva-characterization.json', json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
