from pathlib import Path
from phone_workflow.rules import from_snapshot

def factory():
    return from_snapshot(Path(__file__).with_name('round-01.rules.json'))
