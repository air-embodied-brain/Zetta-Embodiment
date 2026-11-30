from pathlib import Path
from phone_workflow.rules_v5 import from_snapshot

def factory():
    return from_snapshot(Path(__file__).with_name('round-05.rules.json'))
