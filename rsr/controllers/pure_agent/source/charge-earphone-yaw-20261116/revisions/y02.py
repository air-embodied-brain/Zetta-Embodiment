"""Observation-only controller for the ChargeEarphone batch layouts."""
import argparse
import base64
from io import BytesIO
import json
import math
import time

import cv2
import numpy as np
from PIL import Image

from api.runtime import Context


PICK_WRIST = np.array([0.39435672, 0.67354326, 0.50866722, -0.36342799])
CARRY_WRIST = np.array([0.32346272, 0.69789712, 0.61527633, -0.17247179])
UPRIGHT_WRIST = np.array([-0.05413380, 0.74295496, 0.66581725, 0.04212904])


class Checkpoint(Exception):
    pass


def quaternion_product(q, r):
    w, v = q[0], q[1:]
    s, u = r[0], r[1:]
    return np.r_[w * s - v @ u, w * u + s * v + np.cross(v, u)]


def rotation_delta(current, target):
    relative = quaternion_product(target, current * [1, -1, -1, -1])
    if relative[0] < 0:
        relative = -relative
    length = np.linalg.norm(relative[1:])
    return relative[1:] * (2 * math.atan2(length, relative[0]) / max(length, 1e-12))


class Episode:
    def __init__(self, ctx, review_all=False):
        self.ctx = ctx
        self.review_all = review_all
        self.frames = []
        self.gemini_calls = 0
        self.step = "observe"
        self.empty_rack_rgb = None
        self.shelf_pixel = None
        self.clear_shelf_frame = None
        self.front_pick = False

    def observe(self):
        result = self.ctx.call("arx_observe")
        self.state = json.loads(next(x["text"] for x in result["content"] if x["type"] == "text"))
        self.images = dict(zip(self.state["rgb_cameras"], self.ctx.images(result)))
        self.frames.append(self.state["frame_id"])
        self.pose = self.state["robot_state"]["eef"]["right"]["pose_world"]
        self.wrist = np.array(self.pose["position_m"])
        self.q = np.array(self.pose["quaternion_wxyz"])

    def query(self, camera, prompt):
        self.gemini_calls += 1
        result = self.ctx.value("gemini_generate", messages=[{"role": "user", "content": [
            {"type": "text", "text": prompt}, self.images[camera],
        ]}], max_tokens=4096, reasoning={"effort": "minimal"})
        if result["finish_reason"] != "stop":
            raise Checkpoint("Gemini response did not finish")
        response = result["message"]["content"]
        if not isinstance(response, str):
            raise Checkpoint("Gemini did not return a text answer")
        return response.strip()

    def rgb(self, camera):
        return np.asarray(Image.open(BytesIO(base64.b64decode(self.images[camera]["data"]))).convert("RGB"), dtype=int)

    def depth(self, camera, pixels, frame_id=None):
        result = self.ctx.value("arx_pixel_to_position", frame_id=frame_id or self.frames[-1], camera=camera,
                                pixels=[list(map(int, pixel)) for pixel in pixels], radius=1, output_frame="world")
        points = [item["position_m"] for item in result["points"]
                  if item["valid"] and item["depth_spread_m"] < 0.013]
        if not points:
            raise Checkpoint(f"No consistent calibrated depth for {camera}, pixels {pixels}")
        return np.array(points)

    def case(self, camera="right_rgb"):
        image = self.rgb(camera)
        r, g, b = np.moveaxis(image, -1, 0)
        mask = (g - r > 9) & (b - r > 8) & (g < 118) & (r < 77) & (abs(g - b) < 26)
        if camera == "right_rgb":
            mask[:100, :] = False
        else:
            px, py = self.shelf_pixel
            mask[:max(0, py - 32), :] = False
            mask[min(mask.shape[0], py + 5):, :] = False
            mask[:, :max(0, px - 32)] = False
            mask[:, min(mask.shape[1], px + 32):] = False
        y, x = np.nonzero(mask)
        if len(x) < 75:
            raise Checkpoint(f"Teal case mask too sparse in {camera}: {len(x)} pixels")
        center = np.array([np.median(x), np.median(y)], dtype=int)
        distances = (x - center[0]) ** 2 + (y - center[1]) ** 2
        indices = np.argsort(distances)[[0, 5, 15, 25, 35]]
        position = np.median(self.depth(camera, np.c_[x[indices], y[indices]]), axis=0)
        print("case", camera, self.frames[-1], center.tolist(), len(x), position.tolist(), flush=True)
        return position

    def move(self, delta, target=None, speed=0.055, translation_tolerance=0.032):
        delta = np.asarray(delta, dtype=float)
        rotation = rotation_delta(self.q, target) if target is not None else np.zeros(3)
        if np.linalg.norm(delta) > 0.23 or np.linalg.norm(rotation) > 1.22:
            raise Checkpoint(f"Motion outside tested limits: {delta.tolist()}, {rotation.tolist()}")
        old = self.wrist.copy()
        result = self.ctx.value("arx_move_eef", arm="right", frame="world",
                                delta_xyz_m=delta.tolist(), delta_rotvec_rad=rotation.tolist(),
                                speed_m_s=speed, based_on_frame_id=self.frames[-1])
        print(self.step, "move", result.get("provenance"), flush=True)
        self.observe()
        error = np.linalg.norm(self.wrist - old - delta)
        if error > translation_tolerance:
            raise Checkpoint(f"Measured wrist translation differs by {error:.3f} m")

    def gripper(self, opening):
        result = self.ctx.value("arx_gripper", arm="right", opening=opening, based_on_frame_id=self.frames[-1])
        print(self.step, "gripper", result.get("provenance"), flush=True)
        self.observe()
        return self.state["robot_state"]["grippers"]["right"]["joint_separation_m"]

    def review(self, prompt):
        if self.review_all:
            raise Checkpoint(prompt)

    def locate_front_case(self):
        image = self.rgb("front_rgb")
        red, green, blue = np.moveaxis(image, -1, 0)
        mask = ((green - red > 9) & (blue - red > 8) & (green < 118)
                & (red < 77) & (np.abs(green - blue) < 26))
        mask[:100] = False
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        candidates = [i for i in range(1, count) if 100 <= stats[i, 4] <= 2100
                      and 12 <= stats[i, 2] <= 55 and 11 <= stats[i, 3] <= 47]
        if len(candidates) != 1:
            raise Checkpoint(f"Expected one teal tabletop component in front view, got {len(candidates)}")
        y, x = np.nonzero(labels == candidates[0])
        center = np.array([np.median(x), np.median(y)], dtype=int)
        distances = (x - center[0]) ** 2 + (y - center[1]) ** 2
        indices = np.argsort(distances)[[0, 5, 15, 25, 35]]
        points = self.depth("front_rgb", np.c_[x[indices], y[indices]])
        position = np.median(points, axis=0)
        if len(points) < 3 or np.ptp(points[:, 2]) > 0.009 or not 0.824 < position[2] < 0.847:
            raise Checkpoint("Front-view teal component has no consistent tabletop case surface")
        print("front-view case", self.frames[-1], center.tolist(), position.tolist(), flush=True)
        return position

    def pickup(self):
        self.step = "locate_target"
        self.observe()
        answer = self.query("right_rgb", "Is there a single teal/dark turquoise earphone charging case on the desk in the lower half, in front of the open jaws? Answer only YES, NO or UNSURE.")
        if answer.upper().rstrip(".") == "YES":
            self.observe()
            case = self.case()
        else:
            answer = self.query("front_rgb", "Is there exactly one compact teal earphone case resting on the beige desk, separate from the upright phone and charger rack? Answer only YES, NO or UNSURE.")
            if answer.upper().rstrip(".") != "YES":
                raise Checkpoint(f"Target identity uncertain in front view: {answer}")
            self.observe()
            case = self.locate_front_case()
            self.front_pick = True
        self.clear_shelf_frame = self.frames[-1]
        self.review("Review teal case identity and depth before approach.")
        self.step = "high_pitch"
        wrist_target = case + [-0.024, -0.067, 0.184]
        if np.linalg.norm(wrist_target - self.wrist) > 0.23:
            safe_approach = wrist_target - self.wrist
            self.move([safe_approach[0] * 0.5, safe_approach[1] * 0.5, max(safe_approach[2], 0.0)],
                      target=PICK_WRIST)
        if self.front_pick and wrist_target[0] - self.wrist[0] < -0.085:
            # Move forward before crossing farther left, keeping the wrist away from the head.
            self.move([0, wrist_target[1] - self.wrist[1], 0], target=PICK_WRIST, speed=0.043)
        self.move(wrist_target - self.wrist, target=PICK_WRIST)
        self.step = "advance_above_case"
        self.move(case + [-0.023, -0.049, 0.184] - self.wrist, speed=0.043)
        self.step = "straddle"
        self.move(case + [-0.023, -0.049, 0.127] - self.wrist, speed=0.045)
        case = self.case()
        for attempt in range(2):
            tips = self.depth("right_rgb", [[94, 148], [262, 155]])
            if len(tips) != 2 or not 0.06 < np.linalg.norm(tips[1] - tips[0]) < 0.105:
                raise Checkpoint("Could not localize both open jaw tips consistently")
            grasp_center = np.mean(tips, axis=0)
            error = case - grasp_center
            if np.linalg.norm(error[:2]) <= 0.024 and 0.0 < error[2] < 0.022:
                break
            if (attempt or not self.front_pick or np.linalg.norm(error[:2]) > 0.040
                    or not -0.019 < error[2] < 0.026):
                raise Checkpoint(f"Jaw tips do not straddle case at contact height: case={case}, jaws={grasp_center}")
            delta = np.clip(error - [0, 0, 0.009], [-0.018, -0.024, -0.023], [0.018, 0.024, 0.015])
            self.move(delta, target=PICK_WRIST, speed=0.025)
            case = self.case()
        self.review("Review measured jaw-to-case alignment before closing.")
        self.step = "close_and_lift"
        separation = self.gripper(0)
        if not 0.050 < separation < 0.075:
            raise Checkpoint(f"Unexpected measured grasp separation {separation:.4f} m")
        self.move([0, 0, 0.07])
        held = self.case()
        if held[2] - case[2] < 0.045:
            raise Checkpoint("Case did not follow lift by at least 45 mm")
        self.review("Review depth-confirmed pickup before carrying.")

    def held_face(self):
        red, green, blue = np.moveaxis(self.rgb("right_rgb"), -1, 0)
        mask = ((green - red > 10) & (blue - red > 8) & (red < 49)
                & (green < 86) & (np.abs(green - blue) < 24))
        mask[:90] = False
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        candidates = [i for i in range(1, count) if 46 < stats[i, 2] < 145
                      and 45 < stats[i, 3] < 147 and stats[i, 4] > 2000]
        if len(candidates) != 1:
            raise Checkpoint(f"Cannot isolate a held case face: {len(candidates)} components")
        index = candidates[0]
        x, y = centers[index].astype(int)
        pixels = [[x + dx, y + dy] for dx in (-18, 0, 18) for dy in (-18, 0, 18)
                  if labels[y + dy, x + dx] == index]
        points = self.depth("right_rgb", pixels)
        center = points.mean(axis=0)
        _, scales, axes = np.linalg.svd(points - center, full_matrices=False)
        if len(points) < 6 or scales[1] < 0.012 or scales[2] > 0.0028:
            raise Checkpoint("Depth samples do not define one case face")
        normal = axes[-1]
        if normal[1] > 0:
            normal = -normal
        print("held face", self.frames[-1], center.tolist(), normal.tolist(), flush=True)
        return center, normal

    def straighten_held_case(self, target):
        self.step = "straighten_held_case"
        center, normal = self.held_face()
        lateral = target[0] - center[0]
        if lateral > 0.014:
            self.move([min(lateral - 0.005, 0.018), 0.0, -0.004], speed=0.016)
            center, normal = self.held_face()
        if normal[2] > 0.36:
            axis = np.cross([0., 0., 1.], normal)
            axis /= np.linalg.norm(axis)
            angle = min(math.asin(normal[2]) - 0.235, 0.24)
            adjustment = np.r_[math.cos(angle / 2), axis * math.sin(angle / 2)]
            offset = center - self.wrist
            rotated = (offset * math.cos(angle) + np.cross(axis, offset) * math.sin(angle)
                       + axis * np.dot(axis, offset) * (1 - math.cos(angle)))
            self.move(offset - rotated, target=quaternion_product(adjustment, self.q), speed=0.02)
            center, normal = self.held_face()
        if (normal[2] > 0.43 or np.linalg.norm((center - target)[:2]) > 0.035 or
                not 0.013 < center[2] - target[2] < 0.064):
            raise Checkpoint("Measured held face is not ready for a supported release")

    def rack_front_normal(self, pixels, frame_id):
        points = self.depth("front_rgb", pixels, frame_id=frame_id)
        if len(points) < 6:
            raise Checkpoint("Too few calibrated tray backrest points for heading")
        _, scales, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
        if scales[1] < 0.013 or scales[2] > 0.003:
            raise Checkpoint("The grey tray backrest did not fit one stable plane")
        normal = axes[-1]
        if normal[1] > 0:
            normal = -normal
        if normal[1] > -0.65 or abs(normal[2]) > 0.55:
            raise Checkpoint("Tray backrest normal is outside the observed geometry")
        return normal

    @staticmethod
    def rotate_vector(q, vector):
        return quaternion_product(quaternion_product(q, np.r_[0., vector]),
                                  q * [1, -1, -1, -1])[1:]

    def approach_with_heading(self, target, rack_normal):
        self.step = "set_down"
        nominal = target + [0.001, -0.132, 0.024]
        center, face = self.held_face()
        relative = quaternion_product(UPRIGHT_WRIST, self.q * [1, -1, -1, -1])
        predicted = self.rotate_vector(relative, face)
        if predicted[1] > 0:
            predicted = -predicted
        error = math.atan2(rack_normal[0]*predicted[1] - rack_normal[1]*predicted[0],
                           rack_normal[0]*predicted[0] + rack_normal[1]*predicted[1])
        print("predicted approach yaw deg", math.degrees(error), flush=True)
        if abs(error) <= math.radians(17):
            self.move(nominal - self.wrist, target=UPRIGHT_WRIST)
            return
        angle = np.clip(-error, -0.45, 0.45)
        adjustment = np.array([math.cos(angle/2), 0., 0., math.sin(angle/2)])
        offset = self.rotate_vector(relative, center - self.wrist)
        plan = nominal + offset - self.rotate_vector(adjustment, offset)
        attitude = quaternion_product(adjustment, UPRIGHT_WRIST)
        # Establish heading well above the lip, before lowering the case.
        approach = plan + [0., -0.018, 0.048]
        self.move(approach - self.wrist, target=attitude, speed=0.035)
        self.move(plan - self.wrist, speed=0.025)

    def correct_heading(self, target, rack_normal):
        self.step = "correct_tray_heading"
        center, normal = self.held_face()
        def heading(face):
            cross = rack_normal[0] * face[1] - rack_normal[1] * face[0]
            dot = rack_normal[0] * face[0] + rack_normal[1] * face[1]
            return math.atan2(cross, dot)

        error = heading(normal)
        print("held yaw error deg", math.degrees(error), "rack normal", rack_normal.tolist(), flush=True)
        if abs(error) <= math.radians(24):
            return
        if abs(error) > math.radians(40):
            raise Checkpoint("Held yaw is outside the bounded correction range")
        # Clear the front lip and backrest before rotating about the visible face.
        clearance = np.array([0., -0.025, 0.027])
        placement = center.copy()
        self.move(clearance, speed=0.03)
        center, normal = self.held_face()
        for _ in range(3):
            error = heading(normal)
            if abs(error) <= math.radians(6):
                break
            angle = np.clip(-error, -0.24, 0.24)
            adjustment = np.array([math.cos(angle/2), 0., 0., math.sin(angle/2)])
            offset = center - self.wrist
            cosine, sine = math.cos(angle), math.sin(angle)
            rotated = np.array([cosine*offset[0] - sine*offset[1],
                                sine*offset[0] + cosine*offset[1], offset[2]])
            self.move(offset - rotated, target=quaternion_product(adjustment, self.q), speed=0.025)
            center, normal = self.held_face()
        if abs(heading(normal)) > math.radians(11):
            raise Checkpoint("Measured case heading did not converge above the tray")
        # Restore the visible face position in two segments, rechecking the approach.
        delta = placement - center
        self.move([delta[0], delta[1], 0.], speed=0.025)
        center, normal = self.held_face()
        delta = placement - center
        if np.linalg.norm(delta[:2]) > 0.012 or not -0.045 < delta[2] < 0.002:
            raise Checkpoint("Case did not reach the safe reseating approach")
        self.move([delta[0], delta[1], delta[2]], speed=0.018)
        center, normal = self.held_face()
        print("reseated yaw error deg", math.degrees(heading(normal)), flush=True)
        if (abs(heading(normal)) > math.radians(17) or center[2] - target[2] < 0.014
                or np.linalg.norm((center-target)[:2]) > 0.034):
            raise Checkpoint("Tray re-entry changed the case heading or support alignment")

    def place(self, resume_alignment=False, shelf_frame=None):
        self.step = "locate_shelf"
        shelf_frame = shelf_frame or self.clear_shelf_frame
        if shelf_frame is not None:
            if shelf_frame.split(":")[0] != self.frames[-1].split(":")[0]:
                raise Checkpoint("Saved shelf frame belongs to a different episode")
            archive = self.ctx.call("arx_recording", frame_id=shelf_frame, cameras=["front_rgb"])
            self.images["front_rgb"] = self.ctx.images(archive)[0]
        self.empty_rack_rgb = self.rgb("front_rgb")
        r, g, b = np.moveaxis(self.empty_rack_rgb, -1, 0)
        fabric = (g - r > 11) & (b - r > 12) & (g < 120) & (r > 48)
        fabric[:25, :] = False
        fabric[91:, :] = False
        count, labels, stats, _ = cv2.connectedComponentsWithStats(fabric.astype(np.uint8), 8)
        candidates = [i for i in range(1, count) if 15 <= stats[i, 2] <= 45
                      and 15 <= stats[i, 3] <= 44 and stats[i, 4] >= 200]
        if len(candidates) != 1:
            raise Checkpoint(f"Expected one grey fabric component, got {len(candidates)}")
        y, x = np.nonzero(labels == candidates[0])
        px = int(np.median(x))
        fabric_y = int(np.median(y))
        pad_component = labels == candidates[0]
        pad_pixels = [[px + dx, fabric_y + dy] for dx in (-9, 0, 9) for dy in (-6, 0, 6)
                      if pad_component[fabric_y + dy, px + dx]]
        rack_normal = self.rack_front_normal(pad_pixels, shelf_frame)
        py = int(np.percentile(y, 95)) + 29
        self.shelf_pixel = (px, py)
        print("rack fabric and shelf", px, py, len(x), flush=True)
        target = np.median(self.depth("front_rgb", [[px, py], [px - 2, py], [px + 2, py]], frame_id=shelf_frame), axis=0)
        lip_resampled = target[2] < 0.826
        if lip_resampled:
            # A lower housing pixel can look like the lip at a shallow camera angle.
            points = self.depth("front_rgb", [[px, py - 4], [px - 2, py - 4], [px + 2, py - 4]],
                                frame_id=shelf_frame)
            lip = np.median(points, axis=0)
            if len(points) < 2 or not (0.826 <= lip[2] <= 0.838 and
                                       np.linalg.norm((lip - target)[:2]) < 0.013):
                raise Checkpoint(f"Tray lip depth could not be verified above the lower housing: {lip}")
            target = lip
            self.shelf_pixel = (px, py - 4)
        if not 0.817 < target[2] < 0.841:
            raise Checkpoint(f"Shelf height inconsistent with expected visible tray: {target}")
        if not resume_alignment:
            self.step = "carry_and_rotate"
            # Start transit above the table and split long lateral transfers.
            lateral = np.clip((target[0] - self.wrist[0]) * 0.44, -0.10, 0.045)
            self.move([lateral, 0.022, -0.025], target=CARRY_WRIST)
            lateral = np.clip((target[0] - self.wrist[0]) * 0.38, -0.075, 0.04)
            self.move([lateral, 0.03, -0.026],
                      target=np.array([0.03460136, 0.72872768, 0.67744034, -0.09398565]))
            self.approach_with_heading(target, rack_normal)
        self.step = "align_above_tray"
        case = self.case()
        offset = case - target
        if 0.053 <= offset[2] < 0.086 and np.linalg.norm(offset[:2]) < 0.032:
            correction = np.array([0.10, -0.23, 0.0])
            half_angle = np.linalg.norm(correction) / 2
            adjustment = np.r_[math.cos(half_angle), correction * math.sin(half_angle) / (2 * half_angle)]
            self.move([np.clip(-offset[0], -0.012, 0.012), -0.010, 0.035 - offset[2]],
                      target=quaternion_product(adjustment, self.q), speed=0.030)
            case = self.case()
        offset = case - target
        if 0.051 < offset[2] < 0.073 and np.linalg.norm(offset[:2]) < 0.031:
            self.move([np.clip(-offset[0], -0.008, 0.008), -0.008, 0.031 - offset[2]], speed=0.025)
            case = self.case()
        if not 0.014 < case[2] - target[2] < 0.053 or np.linalg.norm((case - target)[:2]) > 0.032:
            raise Checkpoint(f"Held case and tray are not aligned: case={case}, tray={target}")
        if self.front_pick and case[1] - target[1] < -0.011:
            self.step = "seat_behind_lip"
            depth_adjustment = np.clip(target[1] - case[1] - 0.004, 0.0, 0.022)
            self.move([0, depth_adjustment, -0.004], speed=0.018)
            case = self.case()
            if not (-0.013 < case[1] - target[1] < 0.022 and
                    0.012 < case[2] - target[2] < 0.053):
                raise Checkpoint("Case position could not be verified behind the tray lip")
        # Seat farther into the tray while the case is still held. Recheck observed
        # case alignment between increments before setting the final support height.
        self.step = "seat_at_lip_height"
        for _ in range(2):
            case = self.case()
            if not (0.013 < case[2] - target[2] < 0.054 and
                    np.linalg.norm((case - target)[:2]) < 0.032):
                raise Checkpoint("Case depth did not confirm tray seating")
            advance = np.clip(0.010 - (case[1] - target[1]), 0.0, 0.010)
            lower = np.clip(0.031 - (case[2] - target[2]), -0.007, 0.0)
            if advance < 0.002 and abs(lower) < 0.002:
                break
            self.move([0, advance, lower], speed=0.016)
        self.straighten_held_case(target)
        self.correct_heading(target, rack_normal)
        self.review("Review measured upright case position before release.")
        self.step = "release_and_withdraw"
        self.gripper(1)
        before_withdrawal = self.wrist.copy()
        self.move([0.018, -0.091, 0.022], translation_tolerance=0.060)
        if before_withdrawal[1] - self.wrist[1] < 0.065:
            raise Checkpoint("Gripper did not withdraw by the expected distance")
        separation = self.state["robot_state"]["grippers"]["right"]["joint_separation_m"]
        first = self.case("front_rgb")
        first_time = self.state["simulation_time_s"]
        answer = self.query("front_rgb", "The grey fabric panel is behind a silver tray on the right of the upright phone. Is a teal case visibly resting on that lower silver tray with the robot gripper clear of it? Answer only YES, NO or UNSURE.")
        self.observe()
        for _ in range(24):
            if self.state["simulation_time_s"] - first_time >= 1.0:
                break
            time.sleep(0.8)
            self.observe()
        else:
            raise Checkpoint("Could not observe one second of continuing simulation")
        second = self.case("front_rgb")
        if (answer.upper().rstrip(".") != "YES" or separation < 0.082
                or np.linalg.norm(first - second) > 0.008
                or np.linalg.norm((second - target)[:2]) > 0.041):
            raise Checkpoint("Post-release observations did not jointly establish stable placement and separation.")


def main(ctx, review_all=False, pickup_only=False, resume_place=False, resume_alignment=False, shelf_frame=None):
    episode = Episode(ctx, review_all)
    try:
        if resume_place or resume_alignment:
            episode.observe()
            held = episode.case()
            jaw = episode.state["robot_state"]["grippers"]["right"]["joint_separation_m"]
            if not 0.043 < jaw < 0.075 or held[2] < 0.88:
                raise Checkpoint("Cannot confirm elevated case in the jaws for placement resume")
        else:
            episode.pickup()
        if not pickup_only:
            episode.place(resume_alignment=resume_alignment, shelf_frame=shelf_frame)
        result = {"status": "pickup_verified" if pickup_only else "completion_claim"}
    except Checkpoint as exc:
        result = {"status": "needs_agent", "why": str(exc), "resume_step": episode.step}
    except (ConnectionError, RuntimeError) as exc:
        result = {"status": "blocked", "why": str(exc), "resume_step": episode.step}
    result.update(frames=episode.frames, gemini_calls=episode.gemini_calls)
    ctx.write_text("output/charge-earphone-controller-" + result.get("resume_step", episode.step) + ".json", json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-all", action="store_true")
    parser.add_argument("--pickup-only", action="store_true")
    parser.add_argument("--resume-place", action="store_true")
    parser.add_argument("--resume-alignment", action="store_true")
    parser.add_argument("--shelf-frame")
    args = parser.parse_args()
    with Context() as ctx:
        main(ctx, review_all=args.review_all, pickup_only=args.pickup_only, resume_place=args.resume_place, resume_alignment=args.resume_alignment, shelf_frame=args.shelf_frame)
