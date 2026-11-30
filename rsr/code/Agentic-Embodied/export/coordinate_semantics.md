# Robot-attached manipulation frame

Use `ManipulationTools.from_session(session)` and `frame="base"` (the default).
This is a right-handed **forward / left / up** frame attached to the robot
base. Left and right mean the robot's own left and right while facing forward,
independent of camera view, head direction, and arm configuration.

## Translation

| Axis | Positive | Negative |
| --- | --- | --- |
| X | Forward, toward the workspace in front of the robot | Backward |
| Y | Robot's left | Robot's right |
| Z | Up | Down |

Translations are in metres: `(0.10, 0, 0.10)` moves 10 cm forward and 10 cm up.
For an upright robot, +Z is also scene-up. If the base tilts, this frame tilts
with it.

## Rotation

Rotations follow the right-hand rule about the same base-attached axes.

| Axis | Positive rotation | Negative rotation |
| --- | --- | --- |
| X (roll) | A left-pointing vector turns upward; an upward vector turns right | A left-pointing vector turns downward; an upward vector turns left |
| Y (pitch) | A forward-pointing vector turns downward; an upward vector turns forward | A forward-pointing vector turns upward; an upward vector turns backward |
| Z (yaw) | A forward-pointing vector turns left | A forward-pointing vector turns right |

These descriptions specify the direction for a vector initially pointing as
stated. An arbitrarily oriented gripper may look different from a camera.
Point your right thumb along the positive axis: your curled fingers show
positive rotation. Looking from the positive axis end toward the origin,
positive rotation is counterclockwise.

`delta_rotvec_rad` is an axis-angle vector in radians, not sequential Euler
angles. For a single axis, use its signed angle in that component:

```python
import math

tools.move_eef(
    (0.10, 0.0, 0.10),          # forward 10 cm, up 10 cm
    (-math.pi / 4, 0.0, 0.0),  # negative roll, 45 degrees about base X
    frame="base",
    speed_m_s=0.03,
    close_gripper=True,
)
```

Translation and rotation occur together. Rotation changes EEF orientation
about its TCP; the base supplies axis directions, not the pivot point.
Base orientation is measured at the start of each call; those axes remain
fixed during that call. Concurrent mobile-base motion is not continuously
tracked.

## Relationship to native and scene coordinates

The episode's `lift_calibration.json` states that native LIFT `base_link`
has +Z up and faces **−X**. The user-facing base frame therefore uses:

| User-facing base axis | Native LIFT axis |
| --- | --- |
| +X forward | −X |
| +Y left | −Y |
| +Z up | +Z |

The origin is the native base origin, with axes rotated 180° about native Z.
This preserves a right-handed frame. The interface reads the actual PhysX
base orientation and transforms both translation and rotation vectors into
scene-world coordinates before invoking the existing planner.

`frame="world"` remains available for fixed scene axes. The earlier laptop
videos explicitly used that frame; their world-X motion does not become
base-X motion retroactively. `frame="tool"` uses the EEF's initial axes.
Neither camera-left nor scene-world +X defines robot-forward.
