"""Read-only, causal pre-stage window detector shared by offline and future runtime."""
from dataclasses import dataclass
from math import hypot

from scripts.characterization.heartbeat_records import HeartbeatSpec, Role, Sample


@dataclass(frozen=True)
class Eligibility:
    state: str
    reason: str
    start_step: int | None = None


class WindowDetector:
    def __init__(self, spec: HeartbeatSpec, role: Role):
        self.spec, self.role = spec, role
        self.rule = getattr(spec, role)
        self.previous = None
        self.start = None
        self.count = 0

    def _inactive(self, state, reason):
        self.start = None
        self.count = 0
        return Eligibility(state, reason)

    def update(self, current: Sample) -> Eligibility:
        previous = self.previous
        if previous and (current.step <= previous.step or current.time_s <= previous.time_s
                         or current.observation_id == previous.observation_id):
            raise ValueError("duplicate or out-of-order heartbeat")
        self.previous = current
        if not previous or (current.step != previous.step + 1
                            or current.time_s - previous.time_s > self.spec.max_sample_gap_s):
            return self._inactive("unknown", "insufficient_recent_history")
        if (current.finger_contacts is None or current.jaw_measured is None
                or current.jaw_requested is None or previous.jaw_requested is None):
            return self._inactive("unknown", "missing_gripper_signal")
        jaw_delta = current.jaw_requested - previous.jaw_requested
        task = self.spec.task
        if self.role == "contact":
            if any(current.finger_contacts) or current.jaw_measured > task.open_gripper_max:
                return self._inactive("outside", "contact_or_closed_jaw")
            if (jaw_delta > self.rule.max_jaw_change_per_step
                    or current.jaw_requested > task.open_gripper_max):
                return self._inactive("outside", "closure_command")
            distance, earlier = current.contact_distance_m, previous.contact_distance_m
        else:
            if not all(current.finger_contacts) or current.jaw_measured < task.closed_gripper_min:
                return self._inactive("outside", "grasp_not_held")
            if (jaw_delta < -self.rule.max_jaw_change_per_step
                    or current.jaw_requested < task.closed_gripper_min):
                return self._inactive("outside", "opening_command")
            tip = current.release_tip_cup_m
            before = previous.release_tip_cup_m
            if tip is None or before is None:
                return self._inactive("unknown", "missing_cup_pose")
            if not task.pre_release_min_height_m <= tip[2] <= task.pre_release_max_height_m:
                return self._inactive("outside", "outside_rim_height_band")
            distance, earlier = hypot(*tip), hypot(*before)
        if distance is None or earlier is None:
            return self._inactive("unknown", "missing_approach_pose")
        speed = (earlier - distance) / (current.time_s - previous.time_s)
        if distance > self.rule.max_distance_m:
            return self._inactive("outside", "outside_approach_range")
        if not self.rule.min_approach_speed_m_s <= speed <= self.rule.max_approach_speed_m_s:
            return self._inactive("outside", "outside_approach_speed_band")
        if self.start is None:
            self.start = current.step
        self.count += 1
        if self.count < self.rule.debounce_steps:
            return Eligibility("pending", "debouncing")
        # Evidence eligibility is distinct from motion clearance certification.
        return Eligibility("eligible", "approach_window", self.start)

