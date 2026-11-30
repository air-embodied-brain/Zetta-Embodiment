# PickUpPen stage graph

~~~mermaid
flowchart LR
    Contact["Contact · Grasp and lift the pen"] -->|Held pen pose relative to gripper| Release["Release · Place the pen in the tall cup"]
~~~

- **Contact.** Grasp the pen and lift it 5 cm.
- **Release.** Open the gripper to leave the pen in the tall cup. Verify retention for one second.

Transport is preparation for Release. Track grasp slip and pose drift during transport as evidence for the Contact → Release dependency.
