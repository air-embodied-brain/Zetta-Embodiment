"""Render authored initial USD poses without advancing physics."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'runs/pi05_fresh_test_20261023_real_initial_aligned'
OUT = ROOT/'runs/pi05_initial_arm_yaw_comparison'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'renderer': 'RaytracedLighting', 'active_gpu': 2, 'multi_gpu': False})
    try:
        import numpy as np
        import omni.usd
        import omni.timeline
        import omni.replicator.core as rep
        from PIL import Image, ImageDraw
        from pxr import UsdGeom
        backup = Path(json.loads((RUN/'initial_arm_yaw_correction.json').read_text())['backup'])
        report = {}
        for label, run in [('before', backup), ('after', RUN)]:
            cfg = json.loads((run/'episode_000000/isaacsim.json').read_text())
            omni.usd.get_context().open_stage(str(run/'episode_000000/scene.usd'))
            omni.timeline.get_timeline_interface().stop()
            for _ in range(10):
                app.update()
            stage = omni.usd.get_context().get_stage()
            cache = UsdGeom.XformCache()
            annotators = []
            for name in ('left_rgb', 'right_rgb'):
                path = cfg['camera_prims'][name]
                camera = stage.GetPrimAtPath(path)
                matrix = cache.GetLocalToWorldTransform(camera)
                product = rep.create.render_product(path, (640, 480))
                ann = rep.AnnotatorRegistry.get_annotator('rgb')
                ann.attach([product])
                annotators.append((name, ann, product, matrix))
            for _ in range(8):
                rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=True)
            for name, ann, product, matrix in annotators:
                rgb = np.asarray(ann.get_data())[:, :, :3].astype(np.uint8)
                assert rgb.shape == (480, 640, 3) and rgb.std() > 1
                Image.fromarray(rgb).save(OUT/f'{label}_{name}.png')
                assert np.allclose(np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(cfg['camera_prims'][name]))), np.asarray(matrix), atol=1e-8)
                report[f'{label}_{name}'] = dict(std=float(rgb.std()), camera_world_matrix=[list(row) for row in matrix])
                ann.detach()
                # Render products are cleared when opening the next stage.
        grid = Image.new('RGB', (1280, 1020), 'white')
        draw = ImageDraw.Draw(grid)
        for row, name in enumerate(('left_rgb', 'right_rgb')):
            for col, label in enumerate(('before', 'after')):
                y = row*510
                draw.text((col*640+10, y+8), f'{name} — {label} compensation', fill='black')
                grid.paste(Image.open(OUT/f'{label}_{name}.png'), (col*640, y+30))
        grid.save(OUT/'comparison.png')
        (OUT/'render_report.json').write_text(json.dumps(dict(physics_advanced=False, resolution=[640,480], views=report), indent=2)+'\n')
        print(str(OUT/'comparison.png'), flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        import sys
        sys.stderr.flush()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    main()
