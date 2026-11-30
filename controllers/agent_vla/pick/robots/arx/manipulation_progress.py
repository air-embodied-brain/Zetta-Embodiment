"""Task scoring bindings for the native Isaac manipulation scenes."""

from dataclasses import dataclass

import numpy as np

from robots.arx.evaluators import Evaluation


CHARGE = "charging_progress_v1"
TRASH = "dump_trash_progress_v1"
PICK = "pick_eraser_progress_v1"
WIPE = "wipe_ink_progress_v1"
EVALUATORS = frozenset((CHARGE, TRASH, PICK, WIPE))


@dataclass(frozen=True, slots=True)
class ManipulationEvaluation(Evaluation):
    criteria: dict


def success_spec(group, scene):
    """Bind score settings to the task objects declared by a prepared scene."""
    roles = scene.get("task_object_prims", {})
    lift = {"lift_height_m": 0.03, "lift_dwell_s": 0.15}
    if group in ("phone", "earphone"):
        target = "phone" if group == "phone" else "earphone"
        pad = "phone_pad_contact" if group == "phone" else "earbud_pad_contact"
        rack = roles["wireless_charger"]
        parameters = {**lift, "object_ids": [target], "destination_id": "wireless_charger",
                      "support_prims": [f"{rack}/{s}" for s in (pad, "inset_tray_contact", "base_contact")],
                      "rest_dwell_s": 0.5}
        return {"evaluator": CHARGE, "parameters": parameters}
    if group == "trash":
        papers = sorted(key for key, path in roles.items()
                        if key.startswith("paper_") and path in scene["object_prims"])
        if not papers:
            raise ValueError("DumpTrash scene has no initial paper rolls to score")
        return {"evaluator": TRASH, "parameters": {**lift, "object_ids": papers,
                "destination_id": "floor_bin", "rest_dwell_s": 0.5}}
    if group == "pick":
        return {"evaluator": PICK, "parameters": {**lift, "object_ids": ["eraser"]}}
    if group == "wipe":
        if not scene.get("wipe_contact_ink"):
            raise ValueError("WipeWhiteboard scene has no live contact ink")
        return {"evaluator": WIPE, "parameters": {"max_ink_remaining_fraction": 0.10}}
    return None


class ManipulationProgress:
    """Latch a sustained lift and measure whether the object is still at its destination."""

    def __init__(self, evaluator, parameters):
        self.evaluator = evaluator
        self.params = parameters
        self.ids = tuple(parameters.get("object_ids", ()))
        self.reset({})

    def reset(self, bottom_heights):
        self.initial_bottom = dict(bottom_heights)
        self.lifted = set()
        self.max_lift = dict.fromkeys(self.initial_bottom, 0.0)
        self.lift_since = {}
        self.rest_since = {}

    @staticmethod
    def _dwell(timers, key, candidate, time_s, duration):
        if not candidate:
            timers.pop(key, None)
            return False
        return time_s - timers.setdefault(key, time_s) + 1e-9 >= duration

    def evaluate(self, samples, time_s, finger_contacts, *, update=True):
        marks = {}
        completed = 0
        total = len(self.ids) * (1 if self.evaluator == PICK else 2)
        for key in self.ids:
            height, bottom, resting = samples[key]
            lift = bottom - self.initial_bottom[key]
            if update:
                self.max_lift[key] = max(self.max_lift[key], lift)
                if self._dwell(self.lift_since, key, lift >= self.params["lift_height_m"],
                               time_s, self.params["lift_dwell_s"]):
                    self.lifted.add(key)
            lifted = key in self.lifted
            completed += int(lifted)
            mark = {"lifted": lifted, "lift_m": lift, "max_lift_m": self.max_lift[key], "height_m": height}
            if self.evaluator != PICK:
                candidate = lifted and resting
                dwell = self.params["rest_dwell_s"]
                if update:
                    retained = self._dwell(self.rest_since, key, candidate, time_s, dwell)
                else:
                    retained = (candidate and key in self.rest_since and
                                time_s - self.rest_since[key] + 1e-9 >= dwell)
                completed += int(retained)
                mark["in_bin" if self.evaluator == TRASH else "resting_on_rack"] = retained
            marks[key] = mark
        success = completed == total
        target = marks[self.ids[0]]
        return ManipulationEvaluation(success, False, "success" if success else None, completed / total,
                                      0, target["height_m"], target["lift_m"], finger_contacts,
                                      {"objects": marks, "completed_stages": completed, "total_stages": total})

    def evaluate_ink(self, remaining):
        success = remaining < self.params["max_ink_remaining_fraction"]
        return ManipulationEvaluation(success, False, "success" if success else None, 1 - remaining,
                                      0, 0.0, 0.0, (False, False),
                                      {"ink_remaining_fraction": remaining, "ink_below_threshold": success})


def inside_paper_bin(vertices, radius, height):
    """Match the tapered interior of the authored DumpTrash bin."""
    z = vertices[:, 2]
    inner_radius = radius * (0.80 + 0.153 * np.clip((z - .014) / (height - .018), 0.0, 1.0))
    return bool(z.min() >= .008 and z.max() < height - .002
                and np.all(np.linalg.norm(vertices[:, :2], axis=1) <= inner_radius + .003))
