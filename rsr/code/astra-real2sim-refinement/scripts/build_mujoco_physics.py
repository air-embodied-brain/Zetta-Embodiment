"""Assemble articulated motors and free rigid props from the archived scenes."""

import argparse
import copy
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

TASKS = ["PickUpTestTube", "PlaceBeaker", "PourWater", "PrepareSaltSolution", "Titration"]
LINKS = ["base_link"] + [f"link{i}" for i in range(1, 9)]


def text(values):
    return " ".join(f"{float(v):.10g}" for v in values)


def transform(position=(0, 0, 0), quat=(1, 0, 0, 0)):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(quat, scalar_first=True).as_matrix()
    result[:3, 3] = position
    return result


def pose(matrix):
    return dict(pos=text(matrix[:3, 3]), quat=text(Rotation.from_matrix(matrix[:3, :3]).as_quat(scalar_first=True)))


def inertia_element(body, mass, center, inertia):
    diagonal, axes = np.linalg.eigh(np.asarray(inertia))
    if diagonal.min() <= 0:
        raise ValueError("Non-positive source inertia")
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    ET.SubElement(body, "inertial", mass=str(mass), pos=text(center),
                  quat=text(Rotation.from_matrix(axes).as_quat(scalar_first=True)), diaginertia=text(diagonal))


class Assembly:
    def __init__(self, task, source, replay_dir, output, robot_assets=None, source_status="unknown"):
        self.task = task
        self.source, self.original, self.output = source, replay_dir, output
        self.robot_assets = robot_assets or source / "assets"
        self.source_status = source_status
        self.output.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.original / "assets", self.output / "assets", dirs_exist_ok=True)
        self.export = json.loads((self.original / "export_report.json").read_text())
        self.records = json.loads((self.output / "physics_source.json").read_text())["objects"]
        self.meta = {r["name"]: r for r in self.records}
        raw = np.load(self.output / "source_poses.npz")
        self.source_poses = {str(name): raw["poses"][:, i] for i, name in enumerate(raw["names"])}
        self.matrices = {name: transform(values[0, :3], values[0, 3:]) for name, values in self.source_poses.items()}
        self.xml = ET.parse(self.original / "model.xml").getroot()
        self.xml.set("model", task + "_rigid_dynamics")
        self.xml.find("compiler").set("inertiafromgeom", "false")
        option = self.xml.find("option")
        option.set("timestep", str(1 / 960))
        option.set("integrator", "implicitfast")
        option.set("solver", "Newton")
        option.set("iterations", "80")
        option.set("tolerance", "1e-9")
        option.set("cone", "elliptic")
        ET.SubElement(self.xml, "size", njmax="10000", nconmax="4000")
        self.world = self.xml.find("worldbody")
        self.asset = self.xml.find("asset")
        self.old_bodies = {body.get("name"): body for body in self.world.findall("body")}
        for body in self.world.findall("body"):
            self.world.remove(body)
        self.actuator = ET.SubElement(self.xml, "actuator")
        self.groups, self.parents, self.explicit = {}, {}, {}
        self.controls, self.joint_names, self.joint_initial = [], [], []
        self.dynamic = []
        self.mesh_counter = 0
        self.notes = []
        self.replaced_visuals = set()
        self.original_pose_error = 0.0

    def group(self, name, matrix, mass=None, center=(0, 0, 0), inertia=None, source_name=None):
        body = ET.SubElement(self.world, "body", name=name, **pose(matrix))
        if mass is not None:
            ET.SubElement(body, "freejoint", name="free_" + name)
            inertia_element(body, mass, center, inertia)
            self.dynamic.append({"name": name, "source": source_name, "mass_kg": mass})
        self.groups[name] = (body, matrix)
        if source_name:
            self.parents[source_name] = name
        return body

    def collider(self, group, kind="mesh", friction=.7, matrix=None, robot=False, **attrs):
        body, parent_matrix = self.groups[group]
        if matrix is not None:
            attrs.update(pose(np.linalg.inv(parent_matrix) @ matrix))
        attrs = {key: str(value) for key, value in attrs.items()}
        return ET.SubElement(body, "geom", name=f"contact_{self.mesh_counter:04d}", type=kind, group="3",
            contype="2" if robot else "1", conaffinity="1" if robot else "3",
            condim="4", friction=f"{friction} 0.002 0.0001",
            solref="0.003 1" if self.task == "PrepareSaltSolution" else "0.006 1",
            solimp="0.98 0.999 0.0002" if self.task == "PrepareSaltSolution" else "0.95 0.99 0.0005",
            margin="0.00002", rgba="0.3 0.8 0.3 0.25", **attrs)

    def mesh_collision(self, group, path, matrix=None, friction=.7, robot=False):
        self.mesh_counter += 1
        name = f"physics_mesh_{self.mesh_counter:04d}"
        target = self.output / "assets" / (name + ".obj")
        shutil.copy2(path, target)
        ET.SubElement(self.asset, "mesh", name=name, file=target.name, inertia="shell")
        return self.collider(group, mesh=name, matrix=matrix, friction=friction, robot=robot)

    def primitive(self, group, kind, size, matrix=None, friction=.7, robot=False):
        self.mesh_counter += 1
        return self.collider(group, kind, size=text(size), matrix=matrix, friction=friction, robot=robot)

    def box_for(self, name, group, robot=False, friction=.7):
        record = self.meta[name]
        bounds = np.asarray(record["bounds"]) * record["scale"]
        center = (bounds.min(axis=0) + bounds.max(axis=0)) / 2
        half = (bounds.max(axis=0) - bounds.min(axis=0)) / 2
        self.primitive(group, "box", half, self.matrices[name] @ transform(center), friction, robot)

    def add_hollow(self, group, radius, height, wall, matrix, friction=.7):
        self.primitive(group, "cylinder", [radius, wall / 2], matrix @ transform([0, 0, wall / 2]), friction)
        for index in range(32):
            angle = index * math.tau / 32
            local = transform([(radius - wall / 2) * math.cos(angle), (radius - wall / 2) * math.sin(angle), height / 2])
            local[:3, :3] = Rotation.from_euler("z", angle).as_matrix()
            self.primitive(group, "box", [wall / 2, radius * math.tan(math.pi / 32), height / 2], matrix @ local, friction)

    def enclosing_inertia(self, size, mass):
        x, y, z = size
        return np.diag(np.array([y*y+z*z, x*x+z*z, x*x+y*y]) * mass / 12)

    def standard_props(self):
        if self.task == "PickUpTestTube":
            parameters = json.loads((self.source / "body_parameters.json").read_text())
            roots = [(r, "BODY " + r["key"]) for r in parameters]
        elif self.task == "PlaceBeaker":
            parameters = json.loads((self.source / "replay_source/body_parameters.json").read_text())
            roots = [(r, "PHYSICS body " + r["key"]) for r in parameters]
        else:
            parameters = json.loads((self.source / "body_parameters.json").read_text())
            roots = [(r, r["name"] + " simulated rigid body") for r in parameters]
        for record, name in roots:
            group = "prop_" + record.get("key", record.get("name"))
            centered = self.task in {"PickUpTestTube", "PlaceBeaker"}
            self.group(group, self.matrices[name], record["mass_kg"],
                [0, 0, 0] if centered else record["center_of_mass_m"], record["inertia_kg_m2"], name)
            for collider in self.records:
                if collider["collision_asset"] and collider["parent"] == name:
                    self.mesh_collision(group, self.output / "collision_assets" / collider["collision_asset"],
                                        self.matrices[collider["name"]], record["friction"])

    def robot(self, side, mapping, urdf, custom_values=None):
        joints = urdf.findall("joint")
        links = {node.get("name"): node for node in urdf.findall("link")}
        base_matrix = self.matrices[mapping["base_link"]] if mapping else np.eye(4)
        base = self.group(f"{side}_base_link", base_matrix, source_name=mapping.get("base_link") if mapping else None)
        bodies = {"base_link": base}
        link_matrices = {"base_link": base_matrix}
        for index, joint in enumerate(joints):
            name = joint.get("name")
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            origin = joint.find("origin")
            position = np.fromstring(origin.get("xyz"), sep=" ")
            rotation = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
            local = np.eye(4)
            local[:3, :3], local[:3, 3] = rotation, position
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            axis /= np.linalg.norm(axis)
            if custom_values is None:
                a, b = self.source_poses[mapping[parent]], self.source_poses[mapping[child]]
                values = []
                for first, second in zip(a, b):
                    residual = np.linalg.inv(local) @ np.linalg.inv(transform(first[:3], first[3:])) @ transform(second[:3], second[3:])
                    value = Rotation.from_matrix(residual[:3, :3]).as_rotvec() @ axis if index < 6 else residual[:3, 3] @ axis
                    values.append(value)
                values = np.unwrap(values) if index < 6 else np.asarray(values)
                world_matrix = self.matrices[mapping[child]]
            else:
                values = custom_values[:, index]
                motion = np.eye(4)
                if index < 6:
                    motion[:3, :3] = Rotation.from_rotvec(axis * values[0]).as_matrix()
                else:
                    motion[:3, 3] = axis * values[0]
                world_matrix = link_matrices[parent] @ local @ motion
            body_name = side + "_" + child
            body = ET.SubElement(bodies[parent], "body", name=body_name, gravcomp="1", **pose(local))
            bodies[child] = body
            link_matrices[child] = world_matrix
            self.groups[body_name] = (body, world_matrix)
            if mapping:
                self.parents[mapping[child]] = body_name
            inertial = links[child].find("inertial")
            source_inertia = inertial.find("inertia").attrib
            mass = float(inertial.find("mass").get("value"))
            tensor = np.array([[float(source_inertia[key]) for key in keys] for keys in (("ixx", "ixy", "ixz"), ("ixy", "iyy", "iyz"), ("ixz", "iyz", "izz"))])
            mass_factor = 1.0 if index < 6 else 1.8
            inertia_element(body, mass * mass_factor, np.fromstring(inertial.find("origin").get("xyz"), sep=" "), tensor * mass_factor)
            limits = joint.find("limit")
            low, high = float(limits.get("lower")), float(limits.get("upper"))
            # Existing episodes use openings outside the vendor's nominal CAD range.
            low, high = min(low, float(min(values)) - .004), max(high, float(max(values)) + .005)
            joint_name = side + "_" + name
            ET.SubElement(body, "joint", name=joint_name, type="hinge" if index < 6 else "slide", axis=text(axis),
                range=text([low, high]), limited="true", armature="0.02" if index < 6 else "0.005", damping="0.2" if index < 6 else "1")
            force = min(float(limits.get("effort", 100)), 100) if index < 6 else 4
            ET.SubElement(self.actuator, "position", name="motor_" + joint_name, joint=joint_name,
                kp="3000" if index < 6 else "4000", kv="70" if index < 6 else "6",
                forcelimited="true", forcerange=text([-force, force]))
            target = np.asarray(values).copy()
            if index >= 6:
                target -= .001
            self.controls.append(target)
            self.joint_names.append(joint_name)
            self.joint_initial.append(float(values[0]))
        return link_matrices

    def robot_setup(self):
        urdf_paths = {"PickUpTestTube": "assets/robot/X5A.urdf", "PlaceBeaker": "replay_source/X5A.urdf", "PrepareSaltSolution": "assets/X5A.urdf", "PourWater": "assets/X5A.urdf", "Titration": "assets/X5A.urdf"}
        path = self.source / urdf_paths[self.task]
        if not path.is_file():
            path = self.robot_assets / "X5A.urdf"
            if not path.is_file():
                path = self.robot_assets / "urdf/X5A.urdf"
        urdf = ET.parse(path).getroot()
        if self.task == "PickUpTestTube":
            self.robot("right", {link: "Measured right arm " + link for link in LINKS}, urdf)
            self.explicit["right_cam"] = "right_link6"
        elif self.task == "PlaceBeaker":
            self.robot("left", {link: "ARX X5A active left arm base" if link == "base_link" else "joint" + link[4:] for link in LINKS}, urdf)
        elif self.task == "PrepareSaltSolution":
            for side in ("left", "right"):
                self.robot(side, {link: side + " ARX X5A base" if link == "base_link" else side + " " + link for link in LINKS}, urdf)
        elif self.task == "Titration":
            for side in ("left", "right"):
                self.robot(side, {link: side + "_" + link for link in LINKS}, urdf)
                for sign, finger in (("-1", "link8"), ("1", "link7")):
                    self.explicit[side + "_observed_foam_" + sign] = side + "_" + finger
        else:
            trajectory = json.loads((self.source / "data/trajectory.json").read_text())
            values = np.array(trajectory["q"])
            physics = json.loads((self.source / "data/physics_report_final.json").read_text())["parameters"]
            controls = np.column_stack((values[:, 7:13], np.zeros((len(values), 2))))
            frames = self.robot("right", {}, urdf, controls)
            # The source's arm boxes do not follow URDF FK; replace only these boxes
            # with the original URDF visuals so collisions and robot appearance agree.
            for link in LINKS:
                mesh = self.source / "assets/meshes" / (link + ".STL")
                if not mesh.exists():
                    mesh = self.robot_assets / "meshes" / (link + ".STL")
                target = self.output / "assets" / ("robot_" + link + ".stl")
                shutil.copy2(mesh, target)
                ET.SubElement(self.asset, "mesh", name="robot_" + link, file=target.name, inertia="shell")
                body = self.groups["right_" + link][0]
                ET.SubElement(body, "geom", name="robot_visual_" + link, type="mesh", mesh="robot_" + link, rgba="0.22 0.25 0.24 1", contype="0", conaffinity="0")
            for index, sign in enumerate((1, -1)):
                group = "right_link" + str(index + 7)
                self.controls[-2 + index] = -.0012 + (values[:, 13] - values[0, 13]) * .025
                finger_zero = frames["link" + str(index + 7)]
                for facet, quat in zip(physics["pad_geometry"][index]["facet_positions"], physics["pad_geometry"][index]["facet_quaternions_xyzw"]):
                    matrix = frames["link6"] @ transform([physics["jaw_local_x"], sign * physics["jaw_initial_half_span"], 0]) @ transform(facet, [quat[3], *quat[:3]])
                    geom = self.primitive(group, "box", physics["pad_geometry"][index]["facet_half_extents"], matrix, 1.3, True)
                    visual = copy.deepcopy(geom)
                    visual.set("name", geom.get("name") + "_visual")
                    visual.set("group", "0")
                    visual.set("rgba", "0.14 0.15 0.14 1")
                    visual.set("contype", "0")
                    visual.set("conaffinity", "0")
                    self.groups[group][0].append(visual)
            self.notes.append("PourWater's inaccurate block robot is replaced by the original X5A URDF arm and the source physics gripper facets; camera calibration remains legacy.")

    def find_group(self, name):
        if name in self.explicit:
            return self.explicit[name]
        candidate = name
        while candidate:
            if candidate in self.parents:
                return self.parents[candidate]
            candidate = self.meta[candidate]["parent"] if candidate in self.meta else None
        return None

    def special_props(self):
        if self.task == "PourWater":
            parameters = json.loads((self.source / "data/body_parameters.json").read_text())
            mapping = {"tube": "test tube", "beaker": "beaker", "rack": "rack"}
            for record in parameters:
                key = record["key"]
                name = mapping.get(key, key.replace("rack_tube_", "rack tube "))
                if name not in self.meta:
                    continue
                matrix = self.matrices[name]
                if key.startswith("rack_tube"):
                    matrix = matrix @ transform([0, 0, -self.meta[name]["dimensions"][2] / 2])
                group = "prop_" + key
                self.group(group, matrix, record["mass_kg"], record["com_m"], record["inertia_kg_m2"], name)
                for filename in record["pieces"]:
                    self.mesh_collision(group, self.source / "assets/collision" / filename, matrix, record["friction"])
                meshes = [trimesh.load(self.source / "assets/collision" / filename, force="mesh", process=False)
                          for filename in record["pieces"]]
                visual_mesh = "aligned_" + key
                trimesh.util.concatenate(meshes).export(self.output / "assets" / (visual_mesh + ".obj"))
                ET.SubElement(self.asset, "mesh", name=visual_mesh, file=visual_mesh + ".obj", inertia="shell")
                ET.SubElement(self.groups[group][0], "geom", name=visual_mesh, type="mesh", mesh=visual_mesh,
                    contype="0", conaffinity="0", rgba="0.82 0.86 0.85 1" if key == "rack" else "0.70 0.88 0.93 0.42")
                self.replaced_visuals.add(name)
            self.explicit["pink band"] = "prop_tube"
            self.notes.append("PourWater vessel and rack visual meshes are rebuilt from the hollow source collision pieces to align appearance with contact surfaces; two extra decorative tubes remain static.")
        elif self.task == "Titration":
            selected = json.loads((self.source / "selected_physics.json").read_text())["directory"]
            params = json.loads((self.source / selected / "parameters.json").read_text())
            for name in ("beaker", "bottle"):
                spec = params[name]
                matrix = self.matrices[name]
                center = spec["center_of_mass_in_body_frame"]
                self.group("prop_" + name, matrix, spec["mass"], center,
                    self.enclosing_inertia([spec["radius"]*2, spec["radius"]*2, spec["height"]], spec["mass"]), name)
                self.add_hollow("prop_" + name, spec["radius"], spec["height"], spec["wall"], matrix)
                self.explicit[name + "_white_label"] = "prop_" + name
            for name in ("rod", "paper"):
                spec = params[name]
                size = spec["size"] if name == "paper" else [spec["radius"]*2, spec["radius"]*2, spec["length"]]
                self.group("prop_" + name, self.matrices[name], spec["mass"], [0,0,0], self.enclosing_inertia(size, spec["mass"]), name)
                if name == "rod":
                    self.primitive("prop_rod", "capsule", [spec["radius"], spec["length"] / 2 - spec["radius"]])
                else:
                    self.primitive("prop_paper", "box", np.array(size) / 2)
            self.group("prop_rack", np.eye(4), .3, [.523,-.214,-.014], self.enclosing_inertia([.067,.238,.09], .3))
            for name in self.meta:
                if name.startswith("Rack"):
                    self.explicit[name] = "prop_rack"
                    if name != "Rack perforated top":
                        self.box_for(name, "prop_rack")
            # Exact through holes are approximated by convex annular sectors.
            for slot in range(6):
                center = np.array([.523, -.132 - slot*.0325, .025])
                for segment in range(12):
                    vertices = []
                    for angle in (segment*math.tau/12, (segment+1)*math.tau/12):
                        c, s = math.cos(angle), math.sin(angle)
                        far = min(.0315 / max(abs(c),1e-9), .01625 / max(abs(s),1e-9))
                        for radius in (.011, far):
                            for z in (-.004, .004):
                                vertices.append(center + [radius*c, radius*s, z])
                    mesh = trimesh.convex.convex_hull(vertices)
                    path = self.output / "collision_assets" / f"rack_sector_{slot}_{segment}.obj"
                    mesh.export(path)
                    self.mesh_collision("prop_rack", path, np.eye(4))
            for name in self.meta:
                if name.startswith("Test tube ") or name == "Unlabelled empty tube":
                    group = "prop_" + name.replace(" ", "_")
                    height = self.meta[name]["dimensions"][2]
                    # Infer local height from mesh bounds, not the tilted world AABB.
                    bounds = np.array(self.meta[name]["bounds"])
                    height = float(bounds[:,2].max() - bounds[:,2].min())
                    radius = .007 if name.startswith("Unlabelled") else .0085
                    mass = 2230 * (math.pi*(radius**2-(radius-.0008)**2)*height + math.pi*radius**2*.0008)
                    self.group(group, self.matrices[name], mass, [0,0,height/2], self.enclosing_inertia([radius*2,radius*2,height],mass),name)
                    self.add_hollow(group,radius,height,.0008,self.matrices[name],.5)
                    color = name.split()[-1]
                    for prefix in ("Tube band ", "Static tube contents "):
                        if prefix+color in self.meta:
                            self.explicit[prefix+color] = group

    def visuals_and_environment(self):
        hidden_liquid = []
        for record in self.export["objects"]:
            name = record["name"]
            if name in self.replaced_visuals:
                continue
            if "physical parcel" in name or name.startswith("water proxy"):
                hidden_liquid.append(name)
                continue
            if self.task == "PourWater" and (name.startswith("left link ") or name.startswith("right link ")):
                continue
            group = self.find_group(name)
            if not group:
                group = "static_" + record["body"]
                self.group(group, self.matrices[name], source_name=name)
            parent, parent_matrix = self.groups[group]
            local = np.linalg.inv(parent_matrix) @ self.matrices[name]
            wrapper = ET.SubElement(parent, "body", name="visual_" + record["body"], **pose(local))
            for geom in self.old_bodies[record["body"]].findall("geom"):
                wrapper.append(copy.deepcopy(geom))
            # Static furniture is collidable, and all gripper geometry uses finite-force fingers.
            robot = group.endswith(("_link7", "_link8"))
            if robot:
                if self.task == "PlaceBeaker":
                    continue
                if "foam" in name.lower() or "jaw" in name.lower():
                    self.box_for(name, group, True, 1.2)
                elif "link7" in name or "link8" in name:
                    for part in record["parts"]:
                        self.mesh_collision(group, self.output / "assets" / (part["geom"]+".obj"), self.matrices[name], .8, True)
            elif group.startswith("static_") and any(word in name.lower() for word in ("table", "floor", "wall", "slide supporting", "mechanical balance", "stationary foam", "stationary left foam")):
                self.box_for(name,group)
        if self.task == "PlaceBeaker":
            for record in self.records:
                if record["collision_asset"]:
                    group = self.find_group(record["name"])
                    if group and group.endswith(("_link7", "_link8")):
                        self.mesh_collision(group,self.output/"collision_assets"/record["collision_asset"],self.matrices[record["name"]],1.0,True)
        self.notes.append(f"{len(hidden_liquid)} saved liquid/salt parcels excluded from dynamics and rendering; liquid has no hydrodynamic model.")
        self.notes.append("Robot joints have URDF inertia, gravity compensation and finite motor effort. Collisions are enabled at grippers; upper-arm and robot self-collision are excluded as in source contact models.")
        self.notes.append("Decorative fixtures are fixed unless explicitly listed as free bodies. Property values are estimates inherited from source reconstruction.")

    def cameras(self):
        for camera in self.export["cameras"]:
            name = camera["source"]
            group = self.find_group(name)
            if group:
                body, matrix = self.groups[group]
                local = np.linalg.inv(matrix) @ self.matrices[name]
                element = copy.deepcopy(self.old_bodies[camera["body"]].find("camera"))
                element.attrib.update(pose(local))
                body.append(element)
            else:
                body = ET.SubElement(self.world,"body",name=camera["body"],mocap="true",**pose(self.matrices[name]))
                ET.SubElement(body,"inertial",pos="0 0 0",mass="1",diaginertia="1 1 1")
                body.append(copy.deepcopy(self.old_bodies[camera["body"]].find("camera")))

    def save(self):
        ET.indent(self.xml)
        model_path = self.output / "model.xml"
        ET.ElementTree(self.xml).write(model_path,encoding="utf-8",xml_declaration=True)
        model = mujoco.MjModel.from_xml_path(str(model_path))
        data = mujoco.MjData(model)
        for name,value in zip(self.joint_names,self.joint_initial):
            joint = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name)
            data.qpos[model.jnt_qposadr[joint]] = value
        data.ctrl[:] = np.array(self.controls)[:,0]
        mujoco.mj_forward(model,data)
        keyframe=ET.SubElement(self.xml,"keyframe")
        ET.SubElement(keyframe,"key",name="initial",qpos=text(data.qpos),ctrl=text(data.ctrl))
        ET.indent(self.xml)
        ET.ElementTree(self.xml).write(model_path,encoding="utf-8",xml_declaration=True)
        model=mujoco.MjModel.from_xml_path(str(model_path))
        mujoco.mj_saveModel(model,str(self.output/"model.mjb"),None)
        mocap_names, mocap_poses = [],[]
        for camera in self.export["cameras"]:
            name=camera["body"]
            body_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,name)
            if body_id>=0 and model.body_mocapid[body_id]>=0:
                mocap_names.append(name)
                mocap_poses.append(self.source_poses[camera["source"]])
        np.savez_compressed(self.output/"controls.npz",targets=np.array(self.controls).T,joint_names=np.array(self.joint_names),
            mocap_names=np.array(mocap_names),mocap_poses=np.stack(mocap_poses,axis=1) if mocap_poses else np.zeros((self.export["frames"],0,7)))
        report={"task":self.task,"frames":self.export["frames"],"fps":self.export["fps"],"width":320,"height":240,
            "mode":"mujoco_rigid_dynamics","free_bodies":self.dynamic,"motor_count":model.nu,"dofs":model.nv,
            "collision_geoms":int(np.count_nonzero(model.geom_contype)),"source_scene":str(self.source/"scene.blend"),
            "source_artifacts":str(self.source),"source_task_status":self.source_status,"limitations":self.notes,
            "object_animation_used_as_control":False,"timestep":float(model.opt.timestep),
            "gripper_force_limit_n":4,"gravity_compensated_robot":True}
        report["hidden_geoms_by_view"] = {}
        if self.task == "PlaceBeaker":
            hidden = [part["geom"] for record in self.export["objects"]
                      if record["name"].startswith("Right wrist stationary") for part in record["parts"]]
            report["hidden_geoms_by_view"] = {view: hidden for view in ("front", "left")}
        (self.output/"physics_model.json").write_text(json.dumps(report,indent=2))
        print("PHYSICS_MODEL",self.task,len(self.dynamic),"free bodies",model.nu,"motors",report["collision_geoms"],"colliders",flush=True)

    def build(self):
        if self.task in {"PickUpTestTube","PlaceBeaker","PrepareSaltSolution"}:
            self.standard_props()
        else:
            self.special_props()
        self.robot_setup()
        self.visuals_and_environment()
        self.cameras()
        self.save()


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--task",required=True,choices=TASKS)
    parser.add_argument("--source-artifacts",type=Path,required=True)
    parser.add_argument("--replay-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--robot-assets",type=Path)
    parser.add_argument("--source-status",choices=["unknown","succeeded","failed","blocked"],default="unknown")
    args=parser.parse_args()
    paths=[path.resolve() for path in (args.source_artifacts,args.replay_dir,args.output)]
    if any(a==b or a.is_relative_to(b) or b.is_relative_to(a) for i,a in enumerate(paths) for b in paths[i+1:]):
        parser.error("Source, replay and physics directories must be separate and must not contain each other")
    Assembly(args.task,*paths,args.robot_assets.resolve() if args.robot_assets else None,args.source_status).build()
