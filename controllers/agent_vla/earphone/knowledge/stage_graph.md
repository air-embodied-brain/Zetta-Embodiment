# ChargeEarphone stage graph

Contact C1: the right gripper establishes a retained grasp of the designated earphone case and lifts it from the table.

C1 -> Release R1 carries the case-to-gripper transform through transport; transport is preparation for R1, not a separate intervention stage. A weak grasp may cause R1 to be unreached.

Release R1: the right gripper disengages from the case to leave the case resting on the wireless charging stand. Outcome evidence includes case retention after separation and stability of the phone already loaded on the stand.

No Interaction node is performed: the held case is transported to its destination and released rather than used to change another object's state.

Native task.yaml uses evaluator unscored. Native journal progress is reported independently. The supplied chargeearphone_score.py produces geometry candidates using designated earphone, wireless_charger and docked_phone bindings; all thresholds are preserved. Decisive candidates require visual review.

Held-out originals: episode177 and episode199 are inspected for outcome reporting but excluded from rule fitting and randomized reset sampling.
