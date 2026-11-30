# PourWater stage graph

`kettle_contact` → `pour_interaction` → `kettle_release` → `cup_contact`.

| Node | Onset | Outcome and state carried forward |
| --- | --- | --- |
| Contact, kettle | Right gripper closes to establish intended handle contact. | Kettle lifted at least 0.05 m. Gripper-to-kettle transform and orientation persist into the pour and can determine the spout trajectory. |
| Interaction, pour | Held kettle starts to discharge water in the pour attempt. The preceding transport and tilt prepare the interaction. | The capture predicate requires at least 40% of initial fluid in the upright cup and cumulative spill strictly below 5%. Fluid distribution and kettle pose persist into Release. |
| Release, kettle | Right gripper starts disengaging after lowering the kettle toward support. | Kettle stays supported after disengagement. Its settled pose and clearance may affect the left arm's approach. |
| Contact, cup | Left gripper closes to establish intended cup contact. | Cup lifted at least 0.05 m. Check capture and cumulative spill independently at the final task result. |

Approach and transport belong to the edges. Verify intended contact, release, and any repeated attempts against synchronized RGB and committed geometry. The release-to-cup clearance dependency is a hypothesis.
