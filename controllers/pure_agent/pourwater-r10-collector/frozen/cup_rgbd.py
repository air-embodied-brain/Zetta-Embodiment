"""Fit the visible red cup rim using calibrated RGB-D samples."""
import base64
import cv2
import numpy as np

import controller_extra_depth as c


def decode(block):
    return cv2.imdecode(np.frombuffer(base64.b64decode(block["data"]), dtype=np.uint8),
                        cv2.IMREAD_COLOR)


def rim_pixels(block):
    hsv = cv2.cvtColor(decode(block), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 67, 42), (20, 255, 242))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = [index for index in range(1, count)
                  if 18 < stats[index, cv2.CC_STAT_WIDTH] < 74
                  and 24 < stats[index, cv2.CC_STAT_HEIGHT] < 100
                  and stats[index, cv2.CC_STAT_LEFT] > 2
                  and stats[index, cv2.CC_STAT_TOP] < mask.shape[0] - 55
                  and stats[index, cv2.CC_STAT_AREA] > 180]
    if not candidates:
        raise ValueError("upright red cup silhouette was not found")
    index = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    x, y, width, height, _ = stats[index]
    x, y, width, height = map(int, (x, y, width, height))
    center = int(x + width / 2)
    band = labels[y:y + int(height * .39)] == index
    yy, xx = np.nonzero(band)
    l = int(np.min(xx))
    r = int(np.max(xx))
    points = {"cup_left": [l, y + int(np.median(yy[xx == l]))],
              "cup_right": [r, y + int(np.median(yy[xx == r]))],
              "cup_back": [center, y + 1],
              "cup_front": [center, y + max(3, round(width * .49))]}
    return points


def locate_once(ctx, table):
    meta, images = c.observe(ctx)
    landmarks = rim_pixels(images[c.FRONT])
    named = list(landmarks.values())
    pixels = [tuple(np.add(pixel, offset)) for pixel in named
              for offset in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (0, 2), (0, -2), (0, -3))]
    rows = c.depth(ctx, meta, c.FRONT, pixels)
    rim = np.array([c.point(row) for row in rows if row["valid"]
                    and table + .093 < c.point(row)[2] < table + .122])
    if len(rim) < 9:
        raise ValueError(f"red rim at {meta['frame_id']} had {len(rim)} samples near {landmarks}")
    xy = rim[:, :2]
    xy_origin = xy.mean(axis=0)
    relative = xy - xy_origin
    params, *_ = np.linalg.lstsq(np.c_[2 * relative, np.ones(len(relative))],
                                 (relative ** 2).sum(axis=1), rcond=None)
    radius = float(np.sqrt(params[2] + np.dot(params[:2], params[:2])))
    center = np.r_[params[:2] + xy_origin, np.median(rim[:, 2])]
    if not .027 < radius < .046:
        raise ValueError(f"red rim radius out of range: {radius:.3f}")
    fresh, _ = c.observe(ctx)
    current = c.depth(ctx, fresh, c.FRONT, named)
    prior = c.depth(ctx, meta, c.FRONT, named)
    if max(np.linalg.norm(c.point(a) - c.point(b)) for a, b in zip(current, prior)) > .009:
        raise ValueError("red cup moved while measuring its rim")
    c.log("rgbd_red_rim", frame=fresh["frame_id"], pixels=landmarks,
          center=center.tolist(), radius=radius, samples=len(rim))
    return fresh, {"cup": center, "radius": radius, "table": table}



def locate(ctx, table):
    for attempt in range(3):
        try:
            return locate_once(ctx, table)
        except ValueError as exc:
            if attempt == 2:
                raise
            c.log("rgbd_red_rim_retry", attempt=attempt + 1, reason=str(exc))




def visible_water(ctx, meta, block):
    """Check for a turquoise pool inside the held red cup."""
    hsv = cv2.cvtColor(decode(block), cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 62, 38), (20, 255, 248))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(red)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if count > 1 else 0
    if largest == 0 or stats[largest, cv2.CC_STAT_AREA] < 3200:
        return {"answer": "unsure", "reason": "left wrist has no clear view into the red cup"}
    outlines, _ = cv2.findContours(np.uint8(labels == largest), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(outlines, key=cv2.contourArea))
    interior = np.zeros(red.shape, np.uint8)
    cv2.drawContours(interior, [hull], -1, 255, cv2.FILLED)
    interior = cv2.erode(interior, np.ones((9, 9), np.uint8))
    blue = cv2.inRange(hsv, (84, 105, 22), (116, 255, 255))
    rows, columns = np.nonzero(cv2.bitwise_and(blue, interior))
    if len(rows) < 70:
        return {"answer": "unsure", "reason": "no distinct turquoise surface inside the cup"}
    indices = np.linspace(0, len(rows) - 1, min(28, len(rows)), dtype=int)
    measurements = c.depth(ctx, meta, "left_rgb", zip(columns[indices], rows[indices]))
    tip = c.fingertip(meta, "left")
    nearby = [c.point(row) for row in measurements
              if row["valid"] and np.linalg.norm(c.point(row) - tip) < .13]
    return {"answer": "yes" if len(nearby) >= 9 else "unsure",
            "source": "calibrated wrist RGB-D",
            "turquoise_pixels": int(len(rows)),
            "depth_samples_near_cup": len(nearby)}
