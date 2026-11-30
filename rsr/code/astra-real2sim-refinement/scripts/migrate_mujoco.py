from pathlib import Path

from modeling_agent.migration import main

if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).resolve().parent))
