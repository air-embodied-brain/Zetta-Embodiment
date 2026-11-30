import bpy, json, sys
from pathlib import Path
out=Path(sys.argv[sys.argv.index('--')+1])
s=bpy.context.scene
data={'fps':s.render.fps,'frame_start':s.frame_start,'frame_end':s.frame_end,'cameras':{}}
for name in ['reference_camera','geometry_interior','geometry_cutaway','walkthrough_camera']:
    ob=bpy.data.objects[name]; c=ob.data
    entry={'lens':c.lens,'sensor_width':c.sensor_width,'sensor_height':c.sensor_height,'frames':{}}
    for f in range(s.frame_start,s.frame_end+1):
        s.frame_set(f)
        # Blender camera local axes are +X right, +Y up, -Z forward.
        # USD cameras use the same local axes, so preserve camera-to-world directly.
        entry['frames'][str(f)]={'matrix':[list(row) for row in ob.matrix_world], 'lens':c.lens}
    data['cameras'][name]=entry
out.write_text(json.dumps(data))
