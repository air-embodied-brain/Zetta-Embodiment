# Defaults for future real-to-sim replays

Use these defaults for new physical replay scenes and replay variants.

- Use the stock gripper fingers. Do not add grasp pads or pad colliders.
- During a recorded close or closed phase, command the calibrated native fully closed target. Keep the measured finger gap as source telemetry. Determine phase boundaries from explicit dispatch events when available. Preserve open and release timing and keep each joint's native sign and limits. Apply the rule to whichever gripper has a recorded close.
- Retune object placements against the three recorded views and replay evidence after applying these defaults. Record the grip-phase evidence and fully closed target in the run provenance.

The charging task also uses the lift offset reduced by 1 cm. Store changes in new scene/replay outputs so existing validated assets and datasets remain available.
