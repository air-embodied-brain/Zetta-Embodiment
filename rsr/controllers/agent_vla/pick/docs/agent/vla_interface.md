Agent for VLA Interface

VLA is in charge of three roles:
- contact: start (and keep) contact with A
- Interact: keep contact with A, use A to interact with B
- Release: contact with A-> release A, place to B

They are all contact-rich, complex tasks. The movements between these tasks can be done with simple movement tools and code.

But VLA does not guarantee to do them well. The success rate depends a lot on the entry state to each stage.

So, you are an agent that controls the interface to help VLA get a comfortable entry state.

You need to do four things:

entry - Before VLA's role, you should stage the robot to a safe entry state to let VLA do its work.
exit - when VLA has done its role, you should take over to stage to the safe entry state for the next VLA role.
critic - critic are simple rules that indicate VLA failures. Whn critic fires, VLA must stop immediately to avoid further risk. 
recovery - recovery returns the world state to a safe state that can be restaged. It does not need to progress the task itself.

Normally, the process should success with only entry and exit. critic and recovery are last guardrails.

To utilize the interface well, you need to first learn the task and VLA behavior boundaries. Then, you should use your learning to steer the interface and make sure the VLA works nicely.

Learning and Deployment process

1. Inspection
In this stage, you get to learn the task and VLA behavior.
- Run 10~20 rollouts on example simulated scenes
- Divide the task into stages, each stage contain one role that VLA should perform.
- Run rollouts with pure VLA on initial rollouts
- Analyze the rollouts to see whether each stage succeed. You can define rules and check all simulation info, and doublecheck with visual analysis.
- A stage's quality can affect future stages. Especially, a risky contact can cause interact and release to fail. For each failure, analyze if it is due to the current error or a risky former stage.
- Find stages where the VLA does well, both successful and safe for future. From these stages, find:
    - For contact: ideal pregrasp gripper-to-A (local frame) pose candidates (Refer to scripts/characterization/README.md)
    - For interaction: ideal A-to-B (local frame) pose pre-interact
    - For release: ideal A-to-B (loacl frame) pose pre-release

**For Pose**: some objects have symmetry in certain dimension. For these objects, rotation along that dimension should be always considered as 0. For example, pen's roll should always be set to 0, for both its pose and its local frame.

Inspection output: stage graph (stages+which stage can affect which) and candidate pre-stage poses

2. Explore
Test ideal configs on randomized states:
randomize task-relevant object position and orientations. Usually only x, y and rotation around z can be randomized. Randomization range should be based on the initial rollouts distribution, do not move too far from the initial configs.
If there are irrelevant objects, place them so that they won't collide other objects initially. Also check that no relevant objects initially collide.
Create around 5~10 times the initial rollout number of randomizations.
For each randomized initial scene, randomly select an ideal candidate for each stage
Run the rollout with staging - VLA entry - VLA exit - next staging.
Stage each entry to a random selected candidate pose, then enter VLA. Exit should be determined by rules written by real-world obtainable info, like robot states and contact information.
Note: you only write rules for the rollout. You do not involve in the rollout itself.
Rollouts should run in parallel.

If the whole episode succeed, record for each stage:
- For contact: A-to-base pose, gripper-to-A pose, success
- For interact and release: B-to-base pose, B-to-A pose, A-to-gripper pose, success
and store the whole episode as new data.
If one stage fail:
check whether the stage can be affected by former stages. If so, you need to involve to determine which stage contribute to the failure.
Then: For stages before the initial failure, record success and store data. For the failed stage, record failure, for stages after the initial failure, record nothing.
These failures should also contribute to critic-recovery learning (TODO)

Explore output: Successful Rollout data, and outcome record for each candidate in every stage

3. Deployment
For each stage, measure current object poses. Choose candidate pose according to the scoring system in docs/integration/score.md (Extend this for interact & release) and stage to the candidate pose with the tools. Enter VLA, exit according to the rule you write, and then move on to the next stage.
Add critic & Recovery (TODO)


vla interface version 2

VLA is in charge of three roles:
- contact: start (and keep) contact with A
- Interact: keep contact with A, use A to interact with B
- Release: contact with A-> release A, place to B

But, A pure-VLA episodes requires VLA to do staging (long movement before entering pre-stage position), and this may cause drift so that the VLA is in a poor pre-stage position, causing it to fail contact-rich action. 
Agent's role is to correct this drift and secure a good pre-stage position for VLA.
Agent need to:
1. learn what is a good interaction pose and good pre-stage state for VLA
2. write a critic to determine, when VLA enters pre-staging, whether it is in a good pre-stage state
3. Use a correction large enough to meaningfully improve the pre-stage state. Learn the target and magnitude from the rollouts. Prefer catching a borderline risk and moving toward a favorable state over leaving a recurring risk unaddressed.

Definition of interaction pose and pre-stage pose:
**interaction pose** is when the contact rich behavior starts:
e.g. gripper grasp/establish contact with A
A start interacting with B
gripper release A

**Pre-stage pose** is when the VLA is about to enter contact-rich behavior.
At this moment, the agent can change the pre-stage state while VLA is paused and leave the upcoming interaction to VLA.
(Agent needs to learn this)

Learning and Deplyment stages:
1. Inspection
Learn good interaction pose and pre-stage poses for the VLA, and main failure modes (unwanted interaction and pre-stage poses)
Write rules to detect pose quality and correct pose
2. Exploration
Instead of running 50 episodes together, devide it into rounds, each with around 10 runs
VLA deals with most motion, the rule only involve when entering pre-stage. The rule adjusts the position so that VLA is back to a better pre-stage. Then control is given back to VLA. For each stage, a check and adjust is needed.

After each round, Agent can inspect the adjustments, and VLA behavior afterwards, to learn to improve the extent of the adjustment and the timing for involvement (pre-stage moment definition).
Success, risk and failure are defined like before. Successful trials should be replayed in a way that the adjustment is **merged into the staging process of the current stage uniformly**: Add small deviation to the whole staging, so that the final pre-stage is the same as adjusted, but the full staging is smooth. Use something smooth at the beginning and the end like a cos function for merging.
3. Deployment
Finally, verify the rules on the original 10 episodes.

vla interface version 3

VLA is in charge of three roles:
- contact: start (and keep) contact with A
- Interact: keep contact with A, use A to interact with B
- Release: contact with A-> release A, place to B

These are all contact-rich actions. The VLA also need to move the gripper in open air between contact-rich actions.

But, A pure-VLA may do poorly in some cases:
- for some initial configs, VLA open-air movement may arrive at a bad gripper/object pose before the contact-rich action.
- VLA might make small, transient mistakes at contact-rich actions, causing the physics to be unstable or state unable to continue, resulting in unrecoverable error.
- vla may be inherently bad at doing some contact-rich actions.

So Agent's role include: 
- Adjust: if error is mainly contributed from bad pre-stage pose, make adjustments to give VLA a good pre-stage pose
- Rollback: detect risks before the physics unstability or unable-to-continue pose ruin the world, and rollback to a safe state for VLA to retry
- Takeover: if vla is inherently bad at some stage, or the stage cannot be retried, takeover it by writing a code controller.

Each intervention style follows a detect-intervene paradigm. "detect" writes a rule to interrupt VLA execution, and "intervene" writes a rule to modify the world with tools.
1. detect a bad pre-stage pose, stop vla, use tools to adjust the pose, and hand back to VLA.
2. detect a risky stage outcome, use tools to revert back to a safe position, and hand back to VLA.
3. detect entering a uncapable stage, use tools to write a close-loop controller to directly complete the stage, and hand back to VLA.  

Learning and Deployment stages:
1. Inspection
learn main failure modes for the VLA. Find:
- whether some pre-stage pose is closely connected to an error mode
- whether some state after a certain stage show clear physical unstability or difficulty to continue.
do not directly propose takeover at inspection stage.
Write hypothesis:
"VLA might arrive at ... pose before ..., causing ..., resulting in ..."
"VLA might cause ... after ..., resulting in ..."
For each hypothesis, write an intervention rule.

2. Exploration
Run 5 rounds of randomized 10-scene trial
In each round, deploy the current rules, find new evidence, and revise rules and hypotheses. Check if failure modes are correctly captured by the detection, whether the intervention improves the result, and whether the hypotheses need to be revised.
If an intervention does not help:
- first check if the intervention works as intended, and whether the rules itself can be improved
- Then check whether there are further failure modes, or whether the hypotheses needs revising
- if it works as intended, but result still does not improve, consider changing intervention type, or adding / removing intervention.
Use takeover when (and only when) VLA shows consistent, general failure in a stage (>30% overall), and adjustment or rollback does not help consistently.

3. Deployment
Finally, verify the rules on the original 10 episodes.

vla interface version 4
Based on RAX. Add a tool: arx.zeva
arx.zeva is a VLA trained on the task. It can perform contact-rich parts of the task more agile, but perhaps not robustly.
You can choose to use it in the controller, and define when to enter and exit.
First run the pure VLA rollouts on the scenes. Summarize where the VLA does well, where it may fail and what it cannot do.
Then blend the VLA into your controller in a helpful way. You can decide and modify whether, when and how to use the VLA by yourself.
