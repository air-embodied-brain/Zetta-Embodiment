"""Persistent room lighting policy: half the original imported light intensity."""
LIGHT_INTENSITY_SCALE = 0.5

def apply_room_lighting(stage):
    changes = []
    for prim in stage.Traverse():
        attr = prim.GetAttribute('inputs:intensity')
        if not attr or attr.Get() is None:
            continue
        original = prim.GetCustomDataByKey('roomOriginalLightIntensity')
        if original is None:
            original = float(attr.Get())
            prim.SetCustomDataByKey('roomOriginalLightIntensity', original)
        attr.Set(original * LIGHT_INTENSITY_SCALE)
        changes.append(str(prim.GetPath()))
    return changes

if __name__ == '__main__':
    import sys
    from pxr import Usd
    for filename in sys.argv[1:]:
        stage = Usd.Stage.Open(filename)
        changes = apply_room_lighting(stage)
        stage.GetRootLayer().Save()
        print(filename, len(changes), 'lights at 50% original intensity')
