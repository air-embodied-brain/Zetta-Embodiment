# Controller inputs, agent assistance and simulation time

## Inputs and evaluation

Use the supplied Context, which connects to controller.sock on ARX. Allowed inputs
are current RGB-D, frame-bound depth localization, calibrated camera geometry,
robot proprioception, action execution feedback and declared task requirements.
Gemini may interpret these observations. Hidden simulator object poses, water
particle fractions, contact/evaluator reports and success flags are not controller
inputs. Do not bypass the endpoint using SSH, files, imports, a helper or agent.

The exploration agent may read evaluation for code development and terminal trial
assessment. During execution assistance it must instead use assistance.sock
(local `python -B harness/call.py --scope assistance ...`) and observation evidence;
it must not turn evaluator feedback into corrective actions, supplied thresholds,
resume decisions or oracle inputs. End an assisted attempt before using evaluation
for development of its next revision. Record that distinction in RUNS.

Controller completion is an observation-supported claim. The agent separately
records the external score after the attempt. No evaluator-based stop, successful
motion rejection or simulator termination should be used as a completion signal.
Self-collision reports are agent-only warnings, never code inputs. They do not end
an episode. Neither endpoint grants a guarantee of a collision-free trajectory.

## Simulation mode

Read arx_status.simulation_mode. on_demand advances physics through motion calls.
continuous also advances physics while idle, during Gemini calls and agent reasoning,
holding the last commanded robot joint targets. It does not freeze held objects,
liquid or other scene dynamics. arx_hold acknowledges the target; it does not pause
physics. Runtime can be slower than real time; use simulation timestamps, not assumed
wall-clock equivalence. Motion is serialized; provider I/O never owns the simulator.

An image may become stale during inference or a checkpoint. Compare fresh measured
state and reacquire changed geometry before acting; do not hold a pouring tilt or
unstable grasp on the assumption that thinking pauses the scene. Select a checked
holding configuration when needed. Retain frame IDs/timestamps in decisions and
never combine geometry from different times without a justified tracking model.

## Reduce Gemini calls after stable success

First establish repeated, observation-only success in the tested conditions. Then
measure calls/time by stage and reduce them incrementally: batch related questions,
reuse semantic identity with explicit validity checks, track features/geometric
state between frames, and call Gemini on uncertainty or a detected scene change.
Do not remove decisive contact/release/result checks; replace repeated semantic
calls with validated measurements where possible. Test each reduction on fresh
trials and declared layout variations; compare failures, false passes and agent
interventions as well as call count. Keep the last reliable version and restore it
if regression appears. Zero model calls is an optimization target, not a success
criterion or an excuse for blind motions.
