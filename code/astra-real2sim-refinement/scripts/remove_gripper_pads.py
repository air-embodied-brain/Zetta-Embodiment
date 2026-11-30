"""Remove the four added LIFT gripper finger pads from a copied USD scene."""
from pathlib import Path
import argparse

from isaacsim import SimulationApp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    args = parser.parse_args()
    app = SimulationApp({"headless": True})
    try:
        from pxr import Usd

        stage = Usd.Stage.Open(str(args.scene))
        targets = {
            "/World/Bodies/left_link7/left_link7_tape_pad",
            "/World/Bodies/left_link8/left_link8_tape_pad",
            "/World/Bodies/right_link17/right_link17_tape_pad",
            "/World/Bodies/right_link18/right_link18_tape_pad",
        }
        present = {str(prim.GetPath()) for prim in stage.Traverse() if str(prim.GetPath()) in targets}
        missing = targets - present
        if missing:
            raise RuntimeError(f"expected pad prims missing before edit: {sorted(missing)}")
        for path in sorted(targets):
            stage.RemovePrim(path)
        if any(str(prim.GetPath()) in targets for prim in stage.Traverse()):
            raise RuntimeError("pad prims remain after removal")
        if not stage.GetRootLayer().Save():
            raise RuntimeError("failed to save modified USD")
        print({"removed": sorted(present), "scene": str(args.scene)}, flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
