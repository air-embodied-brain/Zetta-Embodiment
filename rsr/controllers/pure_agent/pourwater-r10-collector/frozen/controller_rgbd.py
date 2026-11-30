"""Lowered PourWater sequence with measured rim, lip and support geometry."""
import argparse
import json

from api.runtime import Context
import controller_extra_depth as c
import cup_rgbd
from landmarks_rgbd import RGBDLandmarks


def pick_from_rim(ctx, meta, geometry):
    table = geometry["table"]
    meta, measured = cup_rgbd.locate(ctx, table)
    if measured["cup"][1] < .12:
        c.translate_base(ctx, meta, measured["cup"][1] - .18)
        meta, measured = cup_rgbd.locate(ctx, table)
    return c.pick_cup(ctx, meta, measured, already_localized=True)


def run(ctx, allow_gemini):
    c.HELD_SPOUT_PATCH_ROWS = (-7, -4, -2, 0, 2, 4, 7, 10)
    detector = RGBDLandmarks()
    original_point = c.vlm.point
    detector.install()
    if allow_gemini:
        def with_fallback(ctx, block, prompt, names, **kwargs):
            try:
                return detector.point(ctx, block, prompt, names, **kwargs)
            except ValueError as exc:
                c.log("rgbd_landmark_fallback", reason=str(exc), fields=list(names))
                return original_point(ctx, block, prompt, names, **kwargs)
        c.vlm.point = with_fallback
    original_check = c.vlm.check

    def verify_water(ctx, block, prompt, **kwargs):
        meta, _ = detector.latest
        observed = cup_rgbd.visible_water(ctx, meta, block)
        if observed["answer"] == "yes" or not allow_gemini:
            return observed
        return original_check(ctx, block, prompt, **kwargs)

    c.vlm.check = verify_water
    initial, _ = c.observe(ctx)
    c.translate_base(ctx, initial, .186, -.115)
    meta, geometry = c.localize(ctx)
    grasped, meta = c.grasp_kettle(ctx, meta, geometry)
    c.log("grasp_checkpoint", grasp=grasped["frame_id"], lift=meta["frame_id"],
          geometry={key: value.tolist() if hasattr(value, "tolist") else value
                    for key, value in geometry.items()})
    ctx.write_text("output/last-stage.json", json.dumps(
        {"step": "kettle_lifted", "grasp_frame": grasped["frame_id"], "frame": meta["frame_id"]}))
    meta, *params = c.pour(ctx, grasped, meta, geometry)
    ctx.write_text("output/last-stage.json", json.dumps(
        {"step": "pour_completed", "frame": meta["frame_id"]}))
    meta = c.return_kettle(ctx, meta, geometry, *params, start_angle=1.66)
    ctx.write_text("output/last-stage.json", json.dumps(
        {"step": "kettle_returned", "frame": meta["frame_id"]}))
    meta = pick_from_rim(ctx, meta, geometry)
    return c.verify_cup(ctx, geometry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-gemini", action="store_true")
    args = parser.parse_args()
    with Context() as ctx:
        try:
            report = run(ctx, args.allow_gemini)
        except (RuntimeError, ValueError) as exc:
            report = {"status": "needs_agent", "why": str(exc)}
        report["gemini"] = c.vlm.usage()
        ctx.write_text("output/controller-report.json", json.dumps(report, indent=2))
        c.log("report", **report)


