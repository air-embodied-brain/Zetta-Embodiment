from pathlib import Path
from phone_workflow.rules_v4 import from_snapshot

def factory():
    return from_snapshot(Path(__file__).with_name('round-04.rules.json'))
