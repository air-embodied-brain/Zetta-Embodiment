"""Demonstration-guided PourWater controller using the ARX controller endpoint."""
import argparse
import base64
import importlib.util
import json
import math

import cv2
import numpy as np

from api.runtime import Context

spec = importlib.util.spec_from_file_location("vlm", ".agents/skills/gemini/scripts/vlm.py")
vlm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vlm)
FINGERTIP_OFFSET = np.array([.154, -.012, -.006])
POUR_AIM_OFFSET = np.array([-.022, -.024, 0.])
HELD_SPOUT_PATCH_ROWS = (-3, -1, 0, 1, 3)
HORIZONTAL = np.array([0., 1., 0., 0.])
FEATURES = {
    "handle": "middle of the vertical tan outer bar of the kettle D-shaped handle on the right",
    "spout": "tip of the small metallic pouring spout protruding from the opposite left side of the kettle",
    "cup_left": "leftmost point on the rim of the red cup",
    "cup_right": "rightmost point on the rim of the red cup",
    "cup_back": "far edge of the rim of the red cup",
    "cup_front": "near edge of the rim of the red cup",
}
FRONT = "front_rgb"


def log(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


def observe(ctx):
    reply = ctx.call("arx_observe")
    meta = json.loads(next(b["text"] for b in reply["content"] if b["type"] == "text"))
    return meta, dict(zip(meta["rgb_cameras"], ctx.images(reply)))


def depth(ctx, meta, camera, pixels):
    return ctx.value("arx_pixel_to_position", frame_id=meta["frame_id"], camera=camera,
                     pixels=[list(map(int, point)) for point in pixels], radius=0)["points"]


def point(result):
    if not result["valid"] or not np.all(np.isfinite(result["position_m"])):
        raise ValueError("invalid depth sample")
    return np.array(result["position_m"])


def multiply(a, b):
    aw, bw = a[0], b[0]
    return np.r_[aw * bw - np.dot(a[1:], b[1:]),
                 aw * b[1:] + bw * a[1:] + np.cross(a[1:], b[1:])]


def conjugate(q):
    return q * [1, -1, -1, -1]


def rotate(q, v):
    return multiply(multiply(q, np.r_[0., v]), conjugate(q))[1:]


def axis_rotation(axis, angle):
    return np.r_[math.cos(angle / 2), np.asarray(axis) * math.sin(angle / 2)]


def rotation_delta(current, target):
    delta = multiply(target, conjugate(current))
    if delta[0] < 0:
        delta = -delta
    angle = 2 * math.atan2(np.linalg.norm(delta[1:]), delta[0])
    return delta[1:] * (angle / max(np.linalg.norm(delta[1:]), 1e-12))


def pose(meta, arm):
    wrist = meta["robot_state"]["eef"][arm]["pose_base"]
    return np.array(wrist["position_m"]), np.array(wrist["quaternion_wxyz"])


def fingertip(meta, arm):
    wrist, orientation = pose(meta, arm)
    return wrist + rotate(orientation, FINGERTIP_OFFSET)


def align_wrist(ctx, meta, arm, orientation):
    for _ in range(5):
        _, current = pose(meta, arm)
        correction = rotation_delta(current, orientation)
        angle = np.linalg.norm(correction)
        if angle <= .08:
            return meta
        command = correction * min(1, .38 / angle)
        ctx.value("arx_move_eef", arm=arm, frame="base", speed_m_s=.1,
                  delta_xyz_m=[0, 0, 0], delta_rotvec_rad=command.tolist())
        meta, _ = observe(ctx)
        wrist, current = pose(meta, arm)
        log("wrist_alignment", frame=meta["frame_id"], wrist=wrist.tolist(),
            residual=np.linalg.norm(rotation_delta(current, orientation)))
    raise ValueError(f"{arm} separate wrist alignment did not converge at {meta['frame_id']}")


def move(ctx, meta, arm, target, orientation=None, tolerance=.014, angle_tolerance=.19, speed=.08):
    _, initial = pose(meta, arm)
    if orientation is None:
        orientation = initial
    for attempt in range(7):
        wrist, current = pose(meta, arm)
        tip = fingertip(meta, arm)
        goal_wrist = target - rotate(orientation, FINGERTIP_OFFSET)
        shift = goal_wrist - wrist
        turn = rotation_delta(current, orientation)
        distance, angle = np.linalg.norm(target - tip), np.linalg.norm(turn)
        if distance < tolerance and angle < angle_tolerance:
            return meta
        if distance > .22:
            raise ValueError(f"{arm} waypoint exceeds measured correction range at {meta['frame_id']}")
        shift *= min(1, .055 / max(np.linalg.norm(shift), 1e-10))
        turn *= min(1, .32 / max(angle, 1e-10))
        reply = ctx.value("arx_move_eef", arm=arm, frame="base", speed_m_s=speed,
                          based_on_frame_id=meta["frame_id"],
                          delta_xyz_m=shift.tolist(), delta_rotvec_rad=turn.tolist())
        meta, _ = observe(ctx)
        wrist, current = pose(meta, arm)
        log("move", arm=arm, target=target.tolist(), wrist=wrist.tolist(),
            fingertip=fingertip(meta, arm).tolist(), angle_error=np.linalg.norm(rotation_delta(current, orientation)),
            position_error=np.linalg.norm(target-fingertip(meta, arm)),
            frame=meta["frame_id"], action=reply.get("provenance"))
        if fingertip(meta, arm)[2] < .748:
            raise ValueError(f"{arm} clearance floor at {meta['frame_id']}")
    _, measured_orientation = pose(meta, arm)
    if (np.linalg.norm(target-fingertip(meta,arm)) < tolerance
            and np.linalg.norm(rotation_delta(measured_orientation,orientation)) < angle_tolerance):
        return meta
    raise ValueError(f"{arm} closed-loop waypoint did not converge at {meta['frame_id']}")


def gripper(ctx, arm, opening):
    reply = ctx.value("arx_gripper", arm=arm, opening=opening)
    meta, _ = observe(ctx)
    gap = meta["robot_state"]["grippers"][arm]["joint_separation_m"]
    log("gripper", arm=arm, opening=opening, separation=gap,
        frame=meta["frame_id"], action=reply.get("provenance"))
    return meta, gap


def localize(ctx):
    meta, images = observe(ctx)
    result = vlm.point(ctx, images[FRONT],
                       "Locate visible landmarks on the green-lidded kettle and red cup. Ignore blue cup. Give points on actual visible surfaces.",
                       FEATURES, max_tokens=1800)
    log("landmarks", frame=meta["frame_id"], estimate=result)
    if not result["ok"]:
        raise ValueError("Gemini landmarks unavailable")
    pixels = [result["px"][key] for key in FEATURES]
    rim_pixels = pixels[2:]
    cup_u, cup_v = np.mean(rim_pixels, axis=0)
    probe = pixels[:2] + [tuple(np.add(p, offset)) for p in rim_pixels
                         for offset in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]]
    probe += [(round(cup_u) + 28, round(cup_v) + 39)]
    samples = depth(ctx, meta, FRONT, probe)
    handle, spout = [point(sample) for sample in samples[:2]]
    table = point(samples[-1])[2]
    candidates = np.array([point(sample) for sample in samples[2:-1] if sample["valid"]])
    plausible = candidates[(candidates[:, 2] > table + .085) & (candidates[:, 2] < table + .13)]
    if len(plausible) < 8 or not .70 < table < .80:
        raise ValueError("cup rim and support depth are inconsistent")
    xy = plausible[:, :2]
    offset = xy.mean(axis=0)
    relative = xy - offset
    params, *_ = np.linalg.lstsq(np.c_[2 * relative, np.ones(len(relative))],
                                 (relative**2).sum(axis=1), rcond=None)
    center = np.r_[params[:2] + offset, np.median(plausible[:, 2])]
    radius = np.sqrt(params[2] + np.dot(params[:2], params[:2]))
    wrist_needed = pixels[0][0] >= 310 or handle[2] < table + .060
    if not .027 < radius < .048 or (not wrist_needed and not .14 < np.linalg.norm(spout - handle) < .23):
        raise ValueError("landmarks do not fit the observed kettle and cup dimensions")
    fresh, fresh_images = observe(ctx)
    current = depth(ctx, fresh, FRONT, [pixels[0], pixels[1], probe[-1]])
    if max(np.linalg.norm(point(a) - point(b)) for a, b in zip(current, [samples[0], samples[1], samples[-1]])) > .009:
        raise ValueError("scene changed while localizing")
    if wrist_needed:
        estimate = vlm.point(ctx, fresh_images["right_rgb"],
            "The kettle handle is a translucent D-shaped loop. Point at the center of the upper half of its exposed outer vertical bar, on plastic and clear of the jaw tips. Do not choose the inner hole, lid, or background.",
            {"handle": "plastic surface on the outer vertical bar, below the upper curve"}, max_tokens=1250)
        log("wrist_handle_landmark", frame=fresh["frame_id"], estimate=estimate)
        if not estimate["ok"]:
            raise ValueError("front-edge handle needs a usable wrist view")
        u, v = estimate["px"]["handle"]
        patch = [[u+dx,v+dy] for dy in (-4,-2,0,2,4) for dx in (-3,0,3)
                 if 0<=u+dx<320 and 0<=v+dy<240]
        samples = depth(ctx,fresh,"right_rgb",patch)
        filtered = [(px,point(row)) for px,row in zip(patch,samples) if row["valid"]]
        filtered = [(px,x) for px,x in filtered if table+.065 < x[2] < table+.113
                    and .135 < np.linalg.norm(x-spout) < .235 and x[1] < spout[1]-.12]
        if len(filtered)<4:
            raise ValueError("wrist handle depth is insufficient")
        handle = np.median([x for _,x in filtered],axis=0)
        newer, newer_images = observe(ctx)
        verify = [point(row) for row in depth(ctx,newer,"right_rgb",[px for px,_ in filtered])]
        if np.linalg.norm(np.median(verify,axis=0)-handle)>.009:
            raise ValueError("wrist handle changed during measurement")
        fresh, fresh_images = newer, newer_images
        log("wrist_handle_depth",frame=fresh["frame_id"],handle=handle.tolist())
    lid = locate_lid(ctx, fresh, fresh_images[FRONT])
    values = {"handle": handle, "spout": spout, "cup": center, "radius": radius, "table": table, "lid": lid}
    log("geometry", frame=fresh["frame_id"], values={k: np.asarray(v).tolist() for k, v in values.items()})
    return fresh, values


def grasp_kettle(ctx, meta, geometry):
    handle = geometry["handle"]
    target = handle + [.015, -.002, 0]
    target[2] = geometry["lid"][2] - .038
    existing_gap = meta["robot_state"]["grippers"]["right"]["joint_separation_m"]
    if not .032 < existing_gap < .041:
        meta, _ = gripper(ctx, "right", .40)
    grasp_orientation = multiply(axis_rotation([0, 1, 0], .43), HORIZONTAL)
    meta = align_wrist(ctx, meta, "right", grasp_orientation)
    high = np.array([target[0] - .067, target[1], max(target[2] + .070, fingertip(meta, "right")[2])])
    current = fingertip(meta, "right")
    if np.linalg.norm(high - current) > .185:
        meta = move(ctx, meta, "right", (high + current) / 2, grasp_orientation)
    meta = move(ctx, meta, "right", high, grasp_orientation)
    meta = move(ctx, meta, "right", target + [-.067, 0, 0], grasp_orientation)
    meta = move(ctx, meta, "right", target, grasp_orientation, tolerance=.009)
    meta, gap = gripper(ctx, "right", 0)
    if not .007 < gap < .026:
        raise ValueError(f"kettle grasp gap {gap:.3f} m at {meta['frame_id']}")
    start_tip = fingertip(meta, "right")
    shallow = move(ctx, meta, "right", start_tip + [0, 0, .035])
    shallow, measured_lid = verify_lid(ctx, geometry["lid"], geometry["lid"] + [0, 0, .035],
                                       "initial kettle grip retention", .058)
    current_gap = shallow["robot_state"]["grippers"]["right"]["joint_separation_m"]
    if current_gap < .006 or measured_lid[2] < geometry["lid"][2] + .016:
        if current_gap >= .006 and measured_lid[2] >= geometry['lid'][2]:
            lowered = move(ctx, shallow, 'right', start_tip)
            lowered, _ = verify_lid(ctx, geometry['lid'], geometry['lid'], 'weak-grasp set-down', .040)
            opened, _ = gripper(ctx, 'right', .40)
            move(ctx, opened, 'right', fingertip(opened, 'right') + [-.055, 0, 0])
        raise ValueError(f"kettle did not move enough with the gripper on initial lift at {shallow['frame_id']}")
    lift = move(ctx, shallow, "right", start_tip + [0, 0, .10])
    return meta, lift


def locate_lid(ctx, meta, block):
    raw = np.frombuffer(base64.b64decode(block["data"]), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (24, 36, 70), (40, 145, 244))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    candidates = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > 90]
    if not candidates:
        raise ValueError(f"kettle lid occluded at {meta['frame_id']}")
    label = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    v, u = np.where(labels == label)
    indices = np.linspace(0, len(u) - 1, min(24, len(u)), dtype=int)
    samples = depth(ctx, meta, FRONT, zip(u[indices], v[indices]))
    valid = np.array([point(sample) for sample in samples if sample["valid"]])
    if len(valid) < 10:
        raise ValueError("insufficient depth on kettle lid")
    return np.median(valid, axis=0)


def verify_lid(ctx, baseline, expected, stage, tolerance=.040):
    meta, images = observe(ctx)
    seen = locate_lid(ctx, meta, images[FRONT])
    error = np.linalg.norm(seen - expected)
    log("lid_check", stage=stage, frame=meta["frame_id"], lid=seen.tolist(),
        error=error, height_change=float(seen[2] - baseline[2]))
    if error > tolerance:
        raise ValueError(f"{stage}: lid disagrees with expected position at {meta['frame_id']}")
    return meta, seen


def translate_base(ctx, meta, delta_y, delta_x=0):
    initial = meta["robot_state"]["base"]["pose_world"]
    reply = ctx.value("arx_move_base", delta_xy_m=[float(delta_x), float(delta_y)], frame="base", speed_m_s=.07)
    after, _ = observe(ctx)
    final = after["robot_state"]["base"]["pose_world"]
    q = np.asarray(initial["quaternion_wxyz"])
    shift = rotate(conjugate(q), np.asarray(final["position_m"]) - initial["position_m"])
    log("base_shift", frame=after["frame_id"], measured=shift.tolist(), action=reply.get("provenance"))
    if np.linalg.norm(shift - [delta_x, delta_y, 0]) > .013:
        raise ValueError("base displacement did not match the measured clearance plan")
    return after, shift


def aim_spout(ctx, meta, upright, axis, offset, theta, desired):
    orientation = multiply(axis_rotation(axis, theta), upright)
    meta = move(ctx, meta, "right", desired - rotate(orientation, offset), orientation,
                tolerance=.010, angle_tolerance=.075)
    gap = meta["robot_state"]["grippers"]["right"]["joint_separation_m"]
    if gap < .0045:
        raise ValueError(f"kettle grip no longer retained during tilt at {meta['frame_id']}")
    log("pour_alignment", frame=meta["frame_id"], angle=theta, planned_lip=desired.tolist(), gap=gap)
    return meta


def refine_tilted_spout_once(ctx, meta, cup):
    meta, images = observe(ctx)
    estimate = vlm.point(ctx, images[FRONT],
        "Find the short metal outlet at the LOWEST left-facing end of the tilted green-lidded kettle, immediately above the red cup. Point to the actual solid pouring lip, not liquid, rim of the red cup, or the main kettle wall.",
        {"lip": "lowest tip of the kettle outlet directly over the red cup"}, max_tokens=1300)
    log("tilted_spout_landmark", frame=meta["frame_id"], estimate=estimate)
    if not estimate["ok"]:
        raise ValueError("tilted spout landmark unavailable")
    u, v = estimate["px"]["lip"]
    pixels = [[u + dx, v + dy] for dy in (-4, -2, 0, 2, 4) for dx in (-4, -2, 0, 2, 4)
              if 0 <= u + dx < 320 and 0 <= v + dy < 240]
    samples = depth(ctx, meta, FRONT, pixels)
    candidates = [(xy, point(row)) for xy, row in zip(pixels, samples) if row["valid"]]
    candidates = [(xy, p) for xy, p in candidates if .023 < p[2]-cup[2] < .075
                  and np.linalg.norm(p[:2] - cup[:2]) < .075]
    if len(candidates) < 4:
        raise ValueError("tilted spout depth neighborhood is insufficient")
    low = sorted(candidates, key=lambda pair: pair[1][2])[:4]
    lip = np.median([p for _, p in low], axis=0)
    if np.max([np.linalg.norm(p - lip) for _, p in low]) > .024:
        raise ValueError("tilted lip depth candidates disagree")
    recent, _ = observe(ctx)
    again = [point(row) for row in depth(ctx, recent, FRONT, [xy for xy, _ in low])]
    if np.linalg.norm(np.median(again, axis=0) - lip) > .011:
        raise ValueError("tilted spout moved during localization")
    _, orientation = pose(recent, "right")
    offset = rotate(conjugate(orientation), lip - fingertip(recent, "right"))
    if not .14 < np.linalg.norm(offset) < .24:
        raise ValueError("tilted outlet offset is inconsistent with the kettle")
    log("tilted_spout_depth", frame=recent["frame_id"], lip=lip.tolist(), offset=offset.tolist())
    return recent, offset


def refine_tilted_spout(ctx, meta, cup):
    for attempt in range(3):
        try:
            return refine_tilted_spout_once(ctx, meta, cup)
        except ValueError as exc:
            if attempt == 2:
                raise
            log("tilted_spout_recheck", attempt=attempt + 1, reason=str(exc))
            meta, _ = observe(ctx)
            settle_until = meta["simulation_time_s"] + .45
            for _ in range(20):
                if meta["robot_state"]["grippers"]["right"]["joint_separation_m"] < .0045:
                    raise ValueError("handle was lost during tilted lip settling")
                if meta["simulation_time_s"] >= settle_until:
                    break
                meta, _ = observe(ctx)


def stream_pixels(block):
    frame = cv2.imdecode(np.frombuffer(base64.b64decode(block["data"]),dtype=np.uint8),cv2.IMREAD_COLOR)
    hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv,(0,74,42),(19,255,232))
    count, _, stats, _ = cv2.connectedComponentsWithStats(red)
    candidates = [i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA] > 100
                  and 20 < stats[i,cv2.CC_STAT_WIDTH] < 70
                  and 27 < stats[i,cv2.CC_STAT_HEIGHT] < 78]
    if not candidates:
        return None
    x, y, width, height, _ = stats[max(candidates,key=lambda i:stats[i,cv2.CC_STAT_AREA])]
    strip = hsv[max(0,y-16):y+8, max(0,x-6):min(frame.shape[1],x+width+6)]
    return int(cv2.countNonZero(cv2.inRange(strip,(77,80,65),(109,255,255))))


def wait_for_flow(ctx, meta):
    start = meta["simulation_time_s"]
    last_seen = start
    observed = False
    last_log = -1
    for _ in range(260):
        meta, images = observe(ctx)
        now = meta["simulation_time_s"]
        gap = meta["robot_state"]["grippers"]["right"]["joint_separation_m"]
        if gap < .0045:
            raise ValueError(f"drain stopped on lost grip at {meta['frame_id']}")
        pixels = stream_pixels(images[FRONT])
        if pixels is not None and pixels >= 1:
            observed = True
            last_seen = now
        elapsed = now - start
        if int(elapsed) > last_log:
            last_log = int(elapsed)
            log("drain_observation", frame=meta["frame_id"], elapsed=elapsed, stream_pixels=pixels)
        if elapsed >= 12.0 or (observed and pixels is not None and elapsed >= 4.5 and now-last_seen >= 1.15):
            return meta
    return meta


def pour(ctx, grasped, meta, geometry):
    tip = fingertip(grasped, "right")
    _, q = pose(grasped, "right")
    spout_offset = rotate(conjugate(q), geometry["spout"] - tip)
    lid_offset = rotate(conjugate(q), geometry["lid"] - tip)
    cup = geometry["cup"]
    meta, lifted_lid = verify_lid(ctx, geometry["lid"],
                                geometry["lid"] + fingertip(meta, "right") - tip,
                                "grasped and lifted kettle", .060)
    if lifted_lid[2] - geometry["lid"][2] < .06:
        raise ValueError("kettle has not lifted with the gripper")
    meta, images = observe(ctx)
    estimate = vlm.point(ctx, images[FRONT],
        "The robot is holding a green-lidded kettle. Point to the metallic short pouring lip protruding from its LEFT side, opposite the grasped handle. Use the visible tip, not the lid.",
        {"spout": "actual visible farthest tip of the pouring lip"}, max_tokens=1300)
    log("held_spout_landmark", frame=meta["frame_id"], estimate=estimate)
    if not estimate["ok"]:
        raise ValueError("held kettle spout could not be identified")
    u, v = estimate["px"]["spout"]
    _, held_orientation = pose(meta, "right")
    held_tip = fingertip(meta, "right")
    patch = [[u + dx, v + dy] for dy in HELD_SPOUT_PATCH_ROWS for dx in (-2, 0, 2, 4)]
    samples = depth(ctx, meta, FRONT, patch)
    candidates = [(px, point(row)) for px, row in zip(patch, samples) if row["valid"]]
    candidates = [(px, p) for px, p in candidates
                  if .13 < np.linalg.norm(p - held_tip) < .23 and p[1] - held_tip[1] > .12
                  and p[2] > geometry["table"] + .12]
    if len(candidates) < 4:
        raise ValueError("held kettle spout depth inconsistent with lifted handle")
    pixel, sample = max(candidates, key=lambda pair: pair[1][1])
    spout_vector = sample - held_tip
    latest, _ = observe(ctx)
    sample_again = point(depth(ctx, latest, FRONT, [pixel])[0])
    if np.linalg.norm(sample_again - sample) > .012:
        raise ValueError("held kettle moved during spout localization")
    meta = latest
    q = held_orientation
    spout_offset = rotate(conjugate(q), spout_vector)
    log("held_spout_depth", frame=meta["frame_id"], spout=sample.tolist(), offset=spout_offset.tolist())
    shift = np.zeros(3)
    axis = np.cross([0, 0, 1], spout_vector)
    axis[2] = 0
    axis /= np.linalg.norm(axis)
    first_angle = .32
    first_q = multiply(axis_rotation(axis, first_angle), q)
    aim = cup + POUR_AIM_OFFSET
    overhead = aim + [0, 0, .09]
    start_target = overhead - rotate(first_q, spout_offset)
    meta = move(ctx, meta, "right", start_target, first_q)
    for theta in (.57, .79, 1.00, 1.18):
        margin = max(.018, .09 - (theta - first_angle) * .115)
        meta = aim_spout(ctx, meta, q, axis, spout_offset, theta, aim + [0, 0, margin])
    meta, spout_offset = refine_tilted_spout(ctx, meta, cup)
    ctx.write_text("output/last-stage.json", json.dumps({"step":"tilted_lip_measured","frame":meta["frame_id"]}))
    aim = cup + [-.020, -.019, .020]
    for theta in (1.28, 1.36, 1.43, 1.51, 1.59, 1.66):
        meta = aim_spout(ctx, meta, q, axis, spout_offset, theta, aim)
    ctx.write_text('output/last-stage.json', json.dumps({'step':'draining_over_cup','frame':meta['frame_id']}))
    meta = wait_for_flow(ctx, meta)
    return meta, tip, q, spout_offset, lid_offset, axis, shift


def return_kettle(ctx, meta, geometry, tip, upright, spout_offset, lid_offset, axis, shift, start_angle=1.6):
    cup = geometry["cup"] - shift
    for theta in (candidate for candidate in (1.34, 1.16, .85, .54, .25, 0) if candidate < start_angle):
        orientation = multiply(axis_rotation(axis, theta), upright)
        offset = rotate(orientation, spout_offset)
        margin = .030 if theta >= 1.16 else .024 if theta >= .85 else .055 if theta >= .5 else .075
        destination = cup + POUR_AIM_OFFSET + [0, 0, margin] - offset
        meta = move(ctx, meta, "right", destination, orientation, angle_tolerance=.08)
    if abs(shift[1]) > .09:
        meta, _ = translate_base(ctx, meta, -shift[1])
    meta = move(ctx, meta, "right", tip + [0, 0, .075], upright)
    meta = move(ctx, meta, "right", tip + [0, 0, .004], upright, tolerance=.009)
    baseline = geometry["lid"]
    for _ in range(3):
        meta, images = observe(ctx)
        lid = locate_lid(ctx, meta, images[FRONT])
        height_error = lid[2] - baseline[2]
        log("pre_release_support", frame=meta["frame_id"], lid=lid.tolist(), height_error=height_error)
        if np.linalg.norm(lid[:2] - baseline[:2]) > .070 or height_error < -.018:
            raise ValueError(f"kettle pose inconsistent with support at {meta['frame_id']}")
        if height_error <= .004:
            break
        down = float(np.clip(height_error + .003, .006, .013))
        ctx.value("arx_move_eef", arm="right", frame="base", speed_m_s=.025,
                  based_on_frame_id=meta["frame_id"], delta_xyz_m=[0,0,-down],
                  delta_rotvec_rad=[0,0,0])
    else:
        meta, images = observe(ctx)
        lid = locate_lid(ctx, meta, images[FRONT])
        if abs(lid[2] - baseline[2]) > .011:
            raise ValueError(f"unable to seat kettle at {meta['frame_id']}")
    meta, _ = gripper(ctx, "right", .14)
    meta, images = observe(ctx)
    lid = locate_lid(ctx, meta, images[FRONT])
    log("partial_release_support", frame=meta["frame_id"], lid=lid.tolist())
    if abs(lid[2] - baseline[2]) > .018 or np.linalg.norm(lid[:2] - baseline[:2]) > .070:
        raise ValueError(f"kettle moved off support during release at {meta['frame_id']}")
    meta, _ = gripper(ctx, "right", .55)
    meta = move(ctx, meta, "right", fingertip(meta, "right") + [-.09, 0, 0], upright)
    meta, returned_lid = verify_lid(ctx, geometry["lid"], geometry["lid"], "returned kettle", .055)
    if abs(returned_lid[2] - geometry["lid"][2]) > .018:
        raise ValueError(f"kettle is not at tabletop height at {meta['frame_id']}")
    return meta


def pick_cup(ctx, meta, geometry, already_localized=False):
    # Reacquire the cup after the pour and kettle return.
    if geometry["cup"][1] < .12:
        meta, shift = translate_base(ctx, meta, geometry["cup"][1] - .18)
        geometry = {**geometry, "cup": geometry["cup"] - shift}
    fresh, values = (meta, geometry) if already_localized else localize(ctx)
    cup = values["cup"]
    if np.linalg.norm(cup - geometry["cup"]) > .025:
        log("cup_shifted", frame=fresh["frame_id"], initial=geometry["cup"].tolist(), current=cup.tolist())
    target = cup + [0, 0, -.018]
    meta = fresh
    gap = meta["robot_state"]["grippers"]["left"]["joint_separation_m"]
    if gap < .080:
        meta, gap = gripper(ctx, "left", 1.0)
    if gap < .073:
        raise ValueError("left fingers did not open sufficiently for the cup")
    cup_orientation = multiply(axis_rotation([0, 1, 0], .38), HORIZONTAL)
    meta = align_wrist(ctx, meta, "left", cup_orientation)
    high = target + [-.06, 0, .085]
    current = fingertip(meta, "left")
    intermediate = (current + high) / 2
    intermediate[2] = max(current[2], high[2])
    meta = move(ctx, meta, "left", intermediate, cup_orientation)
    meta = move(ctx, meta, "left", high, cup_orientation)
    meta = move(ctx, meta, "left", target + [-.06, 0, 0], cup_orientation)
    meta = move(ctx, meta, "left", target, cup_orientation, tolerance=.010)
    meta, gap = gripper(ctx, "left", .0)
    if not .044 < gap < .079:
        raise ValueError(f"cup pinch unresolved: measured gap {gap:.3f} m at {meta['frame_id']}")
    return move(ctx, meta, "left", fingertip(meta, "left") + [0, 0, .105])


def verify_cup(ctx, geometry):
    meta, images = observe(ctx)
    gap = meta["robot_state"]["grippers"]["left"]["joint_separation_m"]
    if not .044 < gap < .079:
        raise ValueError("left finger separation no longer supports the cup grasp")
    measurements = {}
    for camera in ("left_rgb", FRONT):
        block = images[camera]
        image = cv2.imdecode(np.frombuffer(base64.b64decode(block["data"]), dtype=np.uint8), cv2.IMREAD_COLOR)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 74, 42), (19, 255, 232))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        candidates = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > 55]
        if not candidates:
            continue
        label = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        v, u = np.where(labels == label)
        indices = np.linspace(0, len(u) - 1, min(32, len(u)), dtype=int)
        samples = depth(ctx, meta, camera, zip(u[indices], v[indices]))
        surface = np.array([point(sample) for sample in samples if sample["valid"]])
        if len(surface) < 10:
            continue
        near = surface[np.linalg.norm(surface - fingertip(meta, "left"), axis=1) < .14]
        if len(near) >= 10:
            measurements[camera] = float(np.quantile(near[:, 2], .84))
    log("cup_depth_check", frame=meta["frame_id"], elevations=measurements, gap=gap)
    if not measurements or max(measurements.values()) < geometry["cup"][2] + .045:
        raise ValueError("frame-bound depth does not support a raised red cup")
    answer = vlm.check(ctx, images["left_rgb"],
                       "Can you clearly see turquoise water INSIDE the lifted red cup, such as a distinct surface or reflective meniscus? Ignore any water outside the cup on the table. Answer unsure if the liquid is not clearly visible.",
                       max_tokens=1000)
    log("cup_check", frame=meta["frame_id"], elevations=measurements, water=answer)
    return {"status": "observed_sequence_complete" if answer.get("answer") == "yes" else "needs_agent",
            "step": "visible_water_check", "frame": meta["frame_id"], "water": answer,
            "cup_surface_elevations": measurements}

def main(ctx, review_all=False, phase="all", fresh_stance=False):
    if fresh_stance:
        initial, _ = observe(ctx)
        translate_base(ctx, initial, .186, -.115)
    meta, geometry = localize(ctx)
    if review_all:
        return {"status": "needs_agent", "step": "grasp_kettle", "frame": meta["frame_id"]}
    grasped, meta = grasp_kettle(ctx, meta, geometry)
    log("grasp_checkpoint", grasp=grasped["frame_id"], lift=meta["frame_id"],
        geometry={k: np.asarray(v).tolist() for k, v in geometry.items()})
    ctx.write_text("output/last-stage.json", json.dumps({"step":"kettle_lifted","grasp_frame":grasped["frame_id"],"frame":meta["frame_id"]}))
    if phase == "grasp":
        return {"status": "needs_agent", "step": "verify_kettle_lift", "frame": meta["frame_id"]}
    meta, *params = pour(ctx, grasped, meta, geometry)
    ctx.write_text('output/last-stage.json', json.dumps({'step': 'pour_completed', 'frame': meta['frame_id']}))
    meta = return_kettle(ctx, meta, geometry, *params, start_angle=1.66)
    ctx.write_text('output/last-stage.json', json.dumps({'step': 'kettle_returned', 'frame': meta['frame_id']}))
    meta = pick_cup(ctx, meta, geometry)
    return verify_cup(ctx, geometry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-all", action="store_true")
    parser.add_argument("--phase", choices=["all", "grasp"], default="all")
    parser.add_argument("--fresh-stance", action="store_true")
    args = parser.parse_args()
    with Context() as ctx:
        try:
            report = main(ctx, args.review_all, args.phase, args.fresh_stance)
        except (ValueError, RuntimeError) as exc:
            report = {"status": "needs_agent", "why": str(exc)}
        report["gemini"] = vlm.usage()
        ctx.write_text("output/controller-report.json", json.dumps(report, indent=2))
        log("report", **report)



