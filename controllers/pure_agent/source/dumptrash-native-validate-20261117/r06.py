"""Native three-paper controller with bounded transient perception recovery."""
import importlib.util
import json
from pathlib import Path

from api.runtime import Context

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('native_r04', ROOT / 'code/dumptrash_native_r04/controller.py')
r04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r04)
vlm = r04.r03.baseline.single.vlm
original_transient_provider_error = vlm._transient_provider_error


def transient_provider_error(error):
    if original_transient_provider_error(error):
        return True
    prefix = 'MCP tool failed: '
    message = str(error)
    if not message.startswith(prefix):
        return False
    try:
        failure = json.loads(message[len(prefix):]).get('error')
    except (ValueError, AttributeError):
        return False
    return isinstance(failure, dict) and (
        failure.get('operation'), failure.get('stage'), failure.get('type')
    ) == ('gemini_generate', 'provider_request', 'URLError')


if __name__ == '__main__':
    vlm._transient_provider_error = transient_provider_error
    with Context() as ctx:
        trial = r04.ReconciledTrial(ctx)
        try:
            trial.run_all()
        except (r04.Checkpoint, RuntimeError) as error:
            trial.record('needs_agent', reason=str(error))
        finally:
            trial.record('usage', **vlm.usage())
            ctx.write_text('output/native-controller-report.json', json.dumps(trial.report, indent=2))
