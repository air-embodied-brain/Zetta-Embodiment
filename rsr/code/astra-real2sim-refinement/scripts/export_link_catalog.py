"""Export the effective geometry, material and physics parameters of every link."""
import argparse,json
from pathlib import Path
import mujoco
from modeling_agent.storage import atomic_json
from modeling_agent.refinement.data import sha_file
from modeling_agent.refinement.scene import digest

def export(spec_path,model_path,output):
    output=Path(output)
    scene=json.loads(Path(spec_path).read_text());model=mujoco.MjModel.from_xml_path(str(model_path))
    links=[]
    for link in scene["links"]:
        b=model.body(link["id"]).id
        record={"id":link["id"],"parent":link["parent"],"dynamic":link["dynamic"],"geo":{"scale":link["geo"]["scale"],"geoms":[]},
                "texture":link["texture"],"physics":{"mass_kg":float(model.body_mass[b]),"center_of_mass_local_m":model.body_ipos[b].tolist(),
                "principal_inertia_kg_m2":model.body_inertia[b].tolist(),"inertial_frame_quaternion_wxyz":model.body_iquat[b].tolist(),
                "gravity_compensation":float(model.body_gravcomp[b]),"joints":[]}}
        for g in range(model.ngeom):
            if model.geom_bodyid[g]!=b:continue
            record["geo"]["geoms"].append({"name":model.geom(g).name,"type":int(model.geom_type[g]),
                "mesh":model.mesh(int(model.geom_dataid[g])).name if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH else None,
                "position_local_m":model.geom_pos[g].tolist(),"quaternion_wxyz":model.geom_quat[g].tolist(),
                "size":model.geom_size[g].tolist(),"visual":bool(model.geom_group[g]==2),
                "collision_type":int(model.geom_contype[g]),"collision_affinity":int(model.geom_conaffinity[g]),
                "friction":model.geom_friction[g].tolist(),"solref":model.geom_solref[g].tolist(),"solimp":model.geom_solimp[g].tolist(),
                "contact_dimension":int(model.geom_condim[g]),"margin_m":float(model.geom_margin[g])})
        for j in range(model.njnt):
            if model.jnt_bodyid[j]!=b:continue
            d=int(model.jnt_dofadr[j]);record["physics"]["joints"].append({"name":model.joint(j).name,"type":int(model.jnt_type[j]),
                "axis":model.jnt_axis[j].tolist(),"range":model.jnt_range[j].tolist(),"damping":float(model.dof_damping[d]),"armature":float(model.dof_armature[d])})
        links.append(record)
    cameras=[{'name':model.camera(c).name,'parent_link':model.body(int(model.cam_bodyid[c])).name if model.cam_bodyid[c] else None,
              'position_local_m':model.cam_pos[c].tolist(),'quaternion_wxyz':model.cam_quat[c].tolist(),'fovy':float(model.cam_fovy[c])} for c in range(model.ncam)]
    atomic_json(output,{"scene_revision":digest(scene),"model_sha256":sha_file(model_path),"units":"SI; quaternions wxyz",
                       "world_frame":scene["world_frame"],"links":links,"cameras":cameras,"controller":scene["controller"],"solver":scene["solver"],
                       "lighting":scene.get("lighting"),"initialization_model":scene.get("initialization_model"),
                       "support_groups":scene.get("support_groups",[]),
                       "episode_initialization":scene.get("episode_initialization",{}),
                       "note":"Effective values compiled from the shared scene and hash-pinned seed assets. Episode poses live separately."})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--scene-spec",required=True);p.add_argument("--model",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();export(a.scene_spec,a.model,a.output)
