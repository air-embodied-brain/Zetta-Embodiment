---
name: object-localization
description: Align the ARX right hand with visible targets using RGB evidence only.
---

# ARX RGB-only localization

Use `arx_observe` and map image blocks to sorted `rgb_cameras`: `front_rgb`,
`left_rgb`, `right_rgb`. Ignore depth summaries in this profile. Read
[robot-interface](../robot-interface/SKILL.md) for frames and motion arguments.

You cannot back-project pixels or claim calibrated triangulation with this
interface. Use short relative motions and compare fresh views for visual alignment.
Reobserve after contact; record uncertainty and image evidence. Use `arx_evaluate`
to inspect configured criteria and report an unscored task as unscored.
