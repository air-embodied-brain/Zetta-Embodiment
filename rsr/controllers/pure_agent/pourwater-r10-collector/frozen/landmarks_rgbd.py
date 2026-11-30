"""Observation-only landmark proposals for the lowered PourWater camera views."""
import cv2
import numpy as np

import controller_extra_depth as c
from cup_rgbd import decode, rim_pixels


def lid_component(block):
    hsv = cv2.cvtColor(decode(block), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (24, 36, 70), (40, 145, 244))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) < 2:
        raise ValueError("green kettle lid was not visible")
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[index, cv2.CC_STAT_AREA] < 110:
        raise ValueError("green kettle lid was too small for measurement")
    return tuple(map(int, stats[index, :4])), labels == index


def upright_lip(block):
    (x, y, _, height), _ = lid_component(block)
    return [max(0, x - 5), y + round(.35 * height)]


def tilted_lip(block):
    (x, _, _, _), mask = lid_component(block)
    rows, columns = np.where(mask)
    edge = rows[columns <= x + 5]
    return [x + 2, int(np.max(edge)) + 5]


class RGBDLandmarks:
    def __init__(self):
        self.observe = c.observe
        self.latest = None
        self.seated_spout = None

    def tracked_observe(self, ctx):
        self.latest = self.observe(ctx)
        return self.latest

    def wrist_handle(self, ctx, block):
        meta, _ = self.latest
        (x, y, width, height), _ = lid_component(block)
        # The translucent outer D-bar lies beyond the right edge of the green lid.
        left = x + width + 2
        right = min(316, x + width + max(65, int(.9 * width)))
        top = y + int(.45 * height)
        bottom = min(233, y + int(1.20 * height))
        if self.seated_spout is None or right <= left:
            raise ValueError("wrist handle search has no spout reference or image support")
        rows = []
        for v in range(top, bottom + 1, 3):
            pixels = [[u, v] for u in range(left, right + 1, 2)]
            for start in range(0, len(pixels), 32):
                chunk = pixels[start:start + 32]
                rows.extend(zip(chunk, c.depth(ctx, meta, "right_rgb", chunk)))
        candidates = []
        spout = self.seated_spout
        for pixel, measurement in rows:
            if not measurement["valid"]:
                continue
            p = c.point(measurement)
            if (.795 < p[2] < .858 and .145 < np.linalg.norm(p-spout) < .230
                    and p[1] < spout[1] - .135 and abs(p[0]-spout[0]) < .085):
                candidates.append((pixel, p))
        if len(candidates) < 5:
            raise ValueError("wrist handle search found insufficient calibrated depth")
        pixels = np.array([p for p, _ in candidates])
        positions = np.array([p for _, p in candidates])
        outer = positions[:, 1] <= np.quantile(positions[:, 1], .26) + .004
        near_outer = pixels[outer]
        center = [np.median(near_outer[:, 0]), np.quantile(near_outer[:, 1], .28)]
        idx = np.argmin(np.linalg.norm(near_outer - center, axis=1))
        return near_outer[idx].tolist()

    def point(self, ctx, block, prompt, names, **kwargs):
        meta, _ = self.latest
        if names.keys() == c.FEATURES.keys():
            (x, y, width, height), _ = lid_component(block)
            spout = upright_lip(block)
            self.seated_spout = c.point(c.depth(ctx, meta, c.FRONT, [spout])[0])
            # The normal controller switches to the wrist camera at the image edge.
            px = {"handle": [min(319, x + width + 8), y + height],
                  "spout": spout, **rim_pixels(block)}
        elif set(names) == {"handle"}:
            px = {"handle": self.wrist_handle(ctx, block)}
        elif set(names) == {"spout"}:
            px = {"spout": upright_lip(block)}
        elif set(names) == {"lip"}:
            px = {"lip": tilted_lip(block)}
        else:
            raise ValueError("unrecognized PourWater landmark stage")
        return {"ok": True, "px": px, "source": "local RGB-D geometry"}

    def install(self):
        c.observe = self.tracked_observe
        c.vlm.point = self.point



