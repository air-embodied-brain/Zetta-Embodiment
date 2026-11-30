"""Named Native joints and issued targets in the recorded ARX SDK convention.

This projection never controls a robot, runs IK, advances time or creates future
state labels. Actual measured flange poses and issued targets use the same SDK
reference; SDK-model FK is retained separately as a model-difference diagnostic.
The original measured state and each actual command layer remain authoritative.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets/arx_sdk"
PROFILE_SCHEMA = "chenfu.arx-sdk-alignment.profile.v1"
OUTPUT_SCHEMA = "chenfu.arx-sdk-alignment.v1"
URDF_SHA256 = "77a3cd0ae94e0920dcbd4475409b22c1786dd0e2fdabee5d9915a9ee90948df6"
STATE_ORDER = ([f"left_J{i}" for i in range(1, 7)] + ["left_gripper"]
               + [f"right_J{i}" for i in range(1, 7)] + ["right_gripper"]
               + ["head_yaw", "head_pitch", "height"])
ACTION_ORDER = ([f"{arm}_{name}" for arm in ("left", "right")
                 for name in ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")])


def _vector(value, count, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (count,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite {count}-vector")
    return result


def rotation(axis, angle):
    axis = _vector(axis, 3, "axis")
    norm = np.linalg.norm(axis)
    if norm == 0:
        raise ValueError("Rotation axis cannot be zero")
    x, y, z = axis / norm
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


def quaternion_wxyz(matrix):
    """Unit quaternion with a deterministic sign; q and -q name the same pose."""
    m = np.asarray(matrix, dtype=float)
    if (m.shape != (3, 3) or not np.isfinite(m).all()
            or not np.allclose(m.T @ m, np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(m), 1, atol=1e-8)):
        raise ValueError("Expected a proper rotation matrix")
    q = np.empty(4)
    trace = np.trace(m)
    if trace > 0:
        scale = math.sqrt(trace + 1) * 2
        q[:] = [scale / 4, (m[2, 1] - m[1, 2]) / scale,
                (m[0, 2] - m[2, 0]) / scale, (m[1, 0] - m[0, 1]) / scale]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        scale = math.sqrt(1 + m[i, i] - m[j, j] - m[k, k]) * 2
        q[0] = (m[k, j] - m[j, k]) / scale
        q[i + 1] = scale / 4
        q[j + 1] = (m[j, i] + m[i, j]) / scale
        q[k + 1] = (m[k, i] + m[i, k]) / scale
    q /= np.linalg.norm(q)
    return q if q[np.flatnonzero(np.abs(q) > 1e-15)[0]] >= 0 else -q


def pose_matrix(pose):
    p = _vector(pose, 7, "XYZ and wxyz pose")
    norm = np.linalg.norm(p[3:])
    if norm < 1e-12:
        raise ValueError("Pose quaternion must be nonzero")
    w, x, y, z = p[3:] / norm
    result = np.eye(4)
    result[:3, 3] = p[:3]
    result[:3, :3] = [[1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
                      [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
                      [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)]]
    return result


def matrix_pose(matrix):
    return np.r_[matrix[:3, 3], quaternion_wxyz(matrix[:3, :3])].tolist()


def _transform(value, name):
    result = np.asarray(value, dtype=float)
    if (result.shape != (4, 4) or not np.isfinite(result).all()
            or not np.allclose(result[3], [0, 0, 0, 1], atol=1e-10)):
        raise ValueError(f"{name} must be a finite homogeneous transform")
    quaternion_wxyz(result[:3, :3])
    return result


class SDKForwardKinematics:
    """Pure NumPy SDK URDF FK; source reference validated against112 pairs."""

    def __init__(self, urdf=ASSETS / "X5liteaa0.urdf", *, expected_sha256=URDF_SHA256):
        self.path = Path(urdf)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        if self.sha256 != expected_sha256:
            raise ValueError("SDK URDF bytes do not match the pinned geometry")
        root = ET.fromstring(self.path.read_bytes())
        self.joints = []
        parent = "base_link"
        for index in range(1, 7):
            element = root.find(f"joint[@name='joint{index}']")
            if (element is None or element.get("type") != "revolute"
                    or element.find("parent").get("link") != parent):
                raise ValueError("SDK URDF must contain the expected six-joint chain")
            origin = element.find("origin")
            xyz = _vector(np.fromstring(origin.get("xyz", "0 0 0"), sep=" "), 3, "origin xyz")
            roll, pitch, yaw = _vector(np.fromstring(origin.get("rpy", "0 0 0"), sep=" "), 3, "origin rpy")
            transform = np.eye(4)
            transform[:3, 3] = xyz
            transform[:3, :3] = rotation([0, 0, 1], yaw) @ rotation([0, 1, 0], pitch) @ rotation([1, 0, 0], roll)
            axis = _vector(np.fromstring(element.find("axis").get("xyz"), sep=" "), 3, "joint axis")
            self.joints.append((transform, axis))
            parent = element.find("child").get("link")
        if parent != "link6":
            raise ValueError("SDK endpoint must be the link6 flange")
        self.reference_origin_in_arm_base_m = self.matrix(np.zeros(6))[:3, 3].copy()

    def matrix(self, joints):
        result = np.eye(4)
        for angle, (origin, axis) in zip(_vector(joints, 6, "SDK joints"), self.joints):
            movement = np.eye(4)
            movement[:3, :3] = rotation(axis, angle)
            result = result @ origin @ movement
        return result

    def pose(self, joints):
        result = self.matrix(joints)
        return np.r_[result[:3, 3] - self.reference_origin_in_arm_base_m,
                     quaternion_wxyz(result[:3, :3])].tolist()


class SDKAlignment:
    def __init__(self, profile, *, urdf_path=None, native_urdf_path=None):
        if isinstance(profile, (str, Path)):
            self.profile_path = Path(profile).resolve(strict=True)
            self.profile_bytes = self.profile_path.read_bytes()
            self.profile = json.loads(self.profile_bytes)
        elif isinstance(profile, dict):
            self.profile_path = None
            self.profile = copy.deepcopy(profile)
            self.profile_bytes = (json.dumps(self.profile, sort_keys=True, allow_nan=False) + "\n").encode()
        else:
            raise TypeError("Alignment requires a pinned JSON profile")
        self.profile_sha256 = hashlib.sha256(self.profile_bytes).hexdigest()
        self._validate()
        self.fk = SDKForwardKinematics(urdf_path or ASSETS / "X5liteaa0.urdf",
                                      expected_sha256=self.profile["sdk_urdf_sha256"])
        self.native_urdf_path = Path(native_urdf_path or ASSETS / "native_lift.urdf").resolve(strict=True)
        self.verify_native_urdf(self.native_urdf_path)

    @classmethod
    def default_profile(cls):
        return cls(Path(__file__).resolve().parents[1] / "configs/sdk-alignment.arx-lift.v1.json")

    @classmethod
    def from_recording(cls, directory):
        """Use the immutable profile/geometry saved with this recording."""
        root = Path(directory).resolve(strict=True)
        profile, urdf = root / "profile.json", root / "X5liteaa0.urdf"
        native_urdf = root / "native_lift.urdf"
        if profile.is_symlink() or urdf.is_symlink() or native_urdf.is_symlink():
            raise ValueError("Recording calibration snapshots cannot be symlinks")
        return cls(profile, urdf_path=urdf, native_urdf_path=native_urdf)

    def _validate(self):
        p = self.profile
        if p.get("schema_version") != PROFILE_SCHEMA or not isinstance(p.get("profile_id"), str):
            raise ValueError("Unrecognized SDK alignment profile")
        validation = p.get("mapping_validation", {})
        if validation.get("status") not in ("verified_kinematic_equivalence", "explicit_joint_convention",
                                             "verified_frame_convention_with_model_difference"):
            raise ValueError("Conflicting or undeclared joint mapping cannot be selected implicitly")
        if not validation.get("decision") or not validation.get("source_hashes"):
            raise ValueError("Mapping must carry its explicit source and conflict resolution")
        native_sha = validation["source_hashes"].get("native_urdf", {}).get("sha256")
        if (not isinstance(native_sha, str) or len(native_sha) != 64
                or any(c not in "0123456789abcdef" for c in native_sha)):
            raise ValueError("Profile must pin the exact Native URDF SHA256")
        if p.get("sdk_urdf_sha256") != URDF_SHA256:
            raise ValueError("Unsupported SDK reference URDF")
        all_names = []
        for arm in ("left", "right"):
            value = p["arms"][arm]
            names = value["joint_names"]
            if len(names) != 6 or len(set(names)) != 6 or not all(isinstance(x, str) for x in names):
                raise ValueError("Arm mapping requires six unique named Native joints")
            signs = _vector(value["sdk_from_native_sign"], 6, "joint mapping signs")
            if not np.isin(signs, [-1, 1]).all():
                raise ValueError("Joint direction mapping must contain only +/-1")
            if value["sdk_from_native_sign"] != validation.get("resolved_sdk_from_native_sign", {}).get(arm):
                raise ValueError("Joint signs contradict the explicit mapping decision; stale profiles cannot be mixed")
            _vector(value["sdk_from_native_offset_rad"], 6, "joint mapping offsets")
            for name in ("T_lift_from_native_arm_base", "T_sdk_reference_from_native_arm_base",
                         "T_native_wrist_from_sdk_flange"):
                _transform(value[name], name)
            if len(value["native_chain"]) != 6:
                raise ValueError("Native action FK needs the exact six-joint chain")
            for joint in value["native_chain"]:
                _transform(joint["origin"], "Native joint origin")
                axis = _vector(joint["axis"], 3, "Native joint axis")
                if np.linalg.norm(axis) < 1e-12:
                    raise ValueError("Native joint axis must be nonzero")
            fingers = value["fingers"]
            if len(fingers["joint_names"]) != 2 or len(set(fingers["joint_names"])) != 2:
                raise ValueError("Both Native finger joints must be declared")
            if fingers["signed_stroke_signs"] != [-1, 1]:
                raise ValueError("This profile requires the documented negative/positive finger pair")
            if (not math.isfinite(fingers["maximum_per_finger_stroke_m"])
                    or fingers["maximum_per_finger_stroke_m"] <= 0
                    or fingers.get("sdk_open") != 5 or fingers.get("sdk_closed") != 0):
                raise ValueError("Finger convention must explicitly define the SDK stroke")
            all_names.extend(names + fingers["joint_names"])
        for axis in ("yaw", "pitch"):
            head = p["head"][axis]
            if head["sign"] not in (-1, 1) or not math.isfinite(head["offset_rad"]):
                raise ValueError("Head conversion needs an explicit sign and offset")
            all_names.append(head["joint_name"])
        if len(all_names) != len(set(all_names)):
            raise ValueError("Arm, finger and head channels cannot alias one another")
        if p.get("height", {}).get("status") != "deferred_by_user":
            raise ValueError("Height conversion is deferred, never inferred from metres")
        hardware = p["hardware_gripper"]
        if hardware != {"sdk_from_command_scale": -5 / 3.4, "sdk_from_command_offset": 0.0}:
            raise ValueError("Hardware command gripper mapping differs from the explicit Native convention")

    def verify_native_urdf(self, path):
        """Reject another episode geometry even when its DOF names are identical.

        The caller supplies the active simulator's real URDF path. Checking an
        archived SDK URDF, DOF list or a copied profile alone does not bind the
        projection to the physical session that produced this recording.
        """
        path = Path(path).resolve(strict=True)
        payload = path.read_bytes()
        actual = hashlib.sha256(payload).hexdigest()
        expected = self.profile["mapping_validation"]["source_hashes"]["native_urdf"]["sha256"]
        if actual != expected:
            raise ValueError("Active Native URDF does not match the pinned SDK alignment geometry")
        return {"status": "verified", "path": str(path), "bytes": len(payload),
                "sha256": actual, "expected_sha256": expected,
                "scope": "Exact Native URDF byte identity; meshes, stage composition and hardware mounting are separate"}

    def recording_sources(self):
        native_path = self.native_urdf_path
        self.verify_native_urdf(native_path)
        return {"profile.json": self.profile_bytes,
                "X5liteaa0.urdf": self.fk.path.read_bytes(),
                "native_lift.urdf": native_path.read_bytes(),
                "sdk_alignment.py": Path(__file__).read_bytes()}

    def metadata(self):
        return {"schema_version": OUTPUT_SCHEMA, "profile_id": self.profile["profile_id"],
                "profile_sha256": self.profile_sha256, "sdk_urdf_sha256": self.fk.sha256,
                "native_urdf_sha256": self.profile["mapping_validation"]["source_hashes"]["native_urdf"]["sha256"],
                "projection_source_hashes": {name: hashlib.sha256(data).hexdigest()
                                             for name, data in self.recording_sources().items()},
                "state_order": STATE_ORDER, "action_order": ACTION_ORDER,
                "position_unit": "m", "quaternion_order": "wxyz",
                "joint_unit": "rad", "gripper_unit": "virtual SDK position; linear Native finger convention",
                "gripper_measured_clipping": "none", "head_pitch": "already web-positive under explicit profile",
                "height": {"status": "deferred_by_user", "default": None, "mask": False},
                "eef_source": "Measured PhysX wrist transformed to SDK reference; commands use exact Native chain FK in that reference",
                "eef_endpoint": "link6/flange; no grasp, fingertip or camera offset",
                "eef_reference": "Each arm SDK reference: zero-joint link6 origin; mechanical arm-base axes",
                "sdk_model_reference_origin_in_arm_base_m": self.fk.reference_origin_in_arm_base_m.tolist(),
                "native_sdk_references": {arm: {key: copy.deepcopy(self.profile["arms"][arm][key])
                                                for key in ("sdk_reference_definition", "T_sdk_reference_from_native_arm_base",
                                                            "T_native_wrist_from_sdk_flange", "T_lift_from_native_arm_base")}
                                          for arm in ("left", "right")},
                "mapping_validation": copy.deepcopy(self.profile["mapping_validation"]),
                "sdk_model_fk": "Diagnostic only; exact SDK/Native geometry equivalence is not assumed",
                "pi05_training_ready": False}

    @staticmethod
    def _named(native, *, key="joint_positions"):
        names = native["dof_names"]
        if not isinstance(names, list) or not names or len(names) != len(set(names)):
            raise ValueError("Native data must declare unique dof_names")
        values = _vector(native[key], len(names), key)
        return dict(zip(names, values.tolist()))

    def _arm(self, arm, named, *, derivative=False):
        config = self.profile["arms"][arm]
        missing = set(config["joint_names"] + config["fingers"]["joint_names"]) - set(named)
        if missing:
            raise ValueError("Missing required Native joints: " + ", ".join(sorted(missing)))
        signs = np.asarray(config["sdk_from_native_sign"])
        joints = signs * np.array([named[n] for n in config["joint_names"]])
        if not derivative:
            joints += np.asarray(config["sdk_from_native_offset_rad"])
        fingers = config["fingers"]
        negative, positive = (named[n] for n in fingers["joint_names"])
        stroke = (-negative + positive) / 2
        gripper = 5 * stroke / fingers["maximum_per_finger_stroke_m"]
        return joints.tolist() + [gripper]

    def _native_fk(self, arm, native_joints):
        config = self.profile["arms"][arm]
        result = np.eye(4)
        for angle, joint in zip(_vector(native_joints, 6, "Native joint target"), config["native_chain"]):
            movement = np.eye(4)
            movement[:3, :3] = rotation(joint["axis"], angle)
            result = result @ np.asarray(joint["origin"]) @ movement
        return result

    def _target_pose(self, arm, native_joints):
        config = self.profile["arms"][arm]
        return matrix_pose(np.asarray(config["T_sdk_reference_from_native_arm_base"])
                           @ self._native_fk(arm, native_joints)
                           @ np.asarray(config["T_native_wrist_from_sdk_flange"]))

    def _measured_pose(self, arm, robot_state):
        if (not isinstance(robot_state, dict) or not robot_state.get("available")
                or robot_state.get("source") != "measured_physx_articulation"):
            raise ValueError("SDK measured EEF projection requires the actual robot_state")
        try:
            lift = robot_state["lift"]["link_pose"]
            wrist = robot_state["eef"][arm]
            if not lift["available"] or not wrist["available"]:
                raise ValueError("Measured lift/wrist unavailable")
            if (lift["reference_link"] != self.profile["reference_link"]
                    or wrist["reference_link"] != self.profile["arms"][arm]["native_flange_link"]
                    or wrist["source"] != "measured_physx_link"):
                raise ValueError("Measured pose link/frame identity differs from the pinned geometry")
            lift_pose, wrist_pose = lift["pose_world"], wrist["pose_world"]
            lift_world = pose_matrix(lift_pose["position_m"] + lift_pose["quaternion_wxyz"])
            wrist_world = pose_matrix(wrist_pose["position_m"] + wrist_pose["quaternion_wxyz"])
        except (KeyError, TypeError) as exc:
            raise ValueError("Actual lift and wrist world poses are required; world/base relabeling is forbidden") from exc
        config = self.profile["arms"][arm]
        arm_base_world = lift_world @ np.asarray(config["T_lift_from_native_arm_base"])
        return matrix_pose(np.asarray(config["T_sdk_reference_from_native_arm_base"])
                           @ np.linalg.inv(arm_base_world) @ wrist_world
                           @ np.asarray(config["T_native_wrist_from_sdk_flange"]))

    def project_state(self, measured, robot_state=None, *, height_sdk=None, height_provenance=None):
        named = self._named(measured)
        velocity = self._named(measured, key="joint_velocities") if measured.get("joint_velocities") is not None else None
        if isinstance(robot_state, dict):
            if (measured.get("simulation_time_s") is not None and robot_state.get("simulation_time_s") is not None
                    and not math.isclose(measured["simulation_time_s"], robot_state["simulation_time_s"], abs_tol=1e-9, rel_tol=0)):
                raise ValueError("Measured robot_state and named joints have different simulator timestamps")
            if (measured.get("session_step") is not None and robot_state.get("steps") is not None
                    and measured["session_step"] != robot_state["steps"]):
                raise ValueError("Measured robot_state and named joints have different simulator steps")
            recorded_joints = robot_state.get("joints", {}).get("positions")
            if recorded_joints is not None and any(recorded_joints.get(n) != q for n, q in named.items()):
                raise ValueError("Measured robot_state and named joint positions disagree")
        workers, state17 = {}, []
        for arm in ("left", "right"):
            joints = self._arm(arm, named)
            config = self.profile["arms"][arm]
            workers[arm] = {"joints": joints, "ee_pose": self._measured_pose(arm, robot_state),
                            "ee_pose_source": "measured_PhysX_wrist_transformed_to_SDK_reference",
                            "sdk_model_fk_ee_pose": self.fk.pose(joints[:6]),
                            "sdk_model_fk_role": "joint_derived_diagnostic; not a replacement for measured physical EEF",
                            "velocities": self._arm(arm, velocity, derivative=True) if velocity else None,
                            "velocities_available": velocity is not None,
                            "velocity_units": ["rad/s"] * 6 + ["virtual SDK position/s"],
                            "currents": None, "currents_status": "No calibrated motor-current measurement in simulation",
                            "native_finger_positions_m": {n: named[n] for n in config["fingers"]["joint_names"]}}
            if robot_state is not None:
                workers[arm]["native_measured_eef"] = copy.deepcopy(robot_state.get("eef", {}).get(arm))
            state17.extend(joints)
        head = {axis: named[value["joint_name"]] * value["sign"] + value["offset_rad"]
                for axis, value in self.profile["head"].items()}
        if height_sdk is not None:
            if not isinstance(height_provenance, str) or not height_provenance.strip() or not math.isfinite(height_sdk):
                raise ValueError("Height override requires a finite SDK value and explicit provenance")
            height_status = "explicit_user_override_not_measured"
        else:
            if height_provenance is not None:
                raise ValueError("Height provenance requires an explicit override value")
            height_status = "deferred_by_user"
        state17.extend([head["yaw"], head["pitch"], height_sdk])
        workers["body"] = {"head_yaw": head["yaw"], "head_pitch": head["pitch"], "height": height_sdk,
                           "height_status": height_status, "height_provenance": height_provenance}
        return {"schema_version": OUTPUT_SCHEMA + ".state", "profile_id": self.profile["profile_id"],
                "profile_sha256": self.profile_sha256, "simulation_time_s": measured.get("simulation_time_s"),
                "session_step": measured.get("session_step"), "state17": state17,
                "state17_valid_mask": [True] * 16 + [height_sdk is not None], "state_order": STATE_ORDER,
                "workers": workers, "source": "measured_native_state_mapped_to_virtual_SDK",
                "eef_source": "actual_measured_wrist_with_verified_reference_and_flange_axes",
                "height_status": height_status}

    def _action(self, joints14, native_joints, *, source_layer, command_id, simulation_time_s):
        if source_layer not in ("raw_command", "processed", "interpolated_commands", "native_targets"):
            raise ValueError("Command source layer must preserve its actual recorded meaning")
        action16 = []
        sdk_fk16 = []
        for arm, offset in (("left", 0), ("right", 7)):
            action16.extend(self._target_pose(arm, native_joints[arm]) + [joints14[offset + 6]])
            sdk_fk16.extend(self.fk.pose(joints14[offset:offset + 6]) + [joints14[offset + 6]])
        return {"schema_version": OUTPUT_SCHEMA + ".action", "profile_id": self.profile["profile_id"],
                "profile_sha256": self.profile_sha256, "simulation_time_s": simulation_time_s,
                "command_id": command_id, "source_layer": source_layer,
                "semantics": "issued_joint_command_target_in_SDK_coordinates",
                "causal_alignment": "issued during this transition; no future-state shift",
                "joint_command14": joints14, "action16": action16, "action_order": ACTION_ORDER,
                "eef_source": "exact_Native_chain_FK_of_issued_target_transformed_to_SDK_reference",
                "sdk_model_fk_action16": sdk_fk16,
                "sdk_model_fk_role": "diagnostic; Native and SDK link geometry may differ",
                "action_unit": "XYZ m; quaternion wxyz; virtual SDK gripper"}

    def project_action(self, native_targets, *, source_layer="native_targets", command_id=None, simulation_time_s=None):
        """Convert the actual named target passed to Native articulation once."""
        named = self._named(native_targets)
        joints = self._arm("left", named) + self._arm("right", named)
        native = {arm: [named[name] for name in self.profile["arms"][arm]["joint_names"]]
                  for arm in ("left", "right")}
        return self._action(joints, native, source_layer=source_layer, command_id=command_id,
                            simulation_time_s=simulation_time_s)

    def project_command(self, command14, *, source_layer, command_id=None, simulation_time_s=None):
        """Keep requested/processed/interpolated command layers distinguishable."""
        raw = _vector(command14, 14, "Native hardware command")
        joints = []
        for arm, offset in (("left", 0), ("right", 7)):
            config = self.profile["arms"][arm]
            joints.extend((raw[offset:offset + 6] * config["sdk_from_native_sign"]
                           + config["sdk_from_native_offset_rad"]).tolist())
            hardware = self.profile["hardware_gripper"]
            joints.append(float(raw[offset + 6] * hardware["sdk_from_command_scale"]
                                + hardware["sdk_from_command_offset"]))
        native = {"left": raw[:6].tolist(), "right": raw[7:13].tolist()}
        return self._action(joints, native, source_layer=source_layer, command_id=command_id,
                            simulation_time_s=simulation_time_s)
