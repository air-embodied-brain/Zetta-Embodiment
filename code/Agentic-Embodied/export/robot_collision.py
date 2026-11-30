"""Whole-robot collision setup and private, nonterminal contact reports."""
import time
from collections import deque


def declared_ownership(session):
    if session.robot_profile:
        return session.robot_profile, 'robot_profile'
    # Sealed replay scenes predate robot_config.json but already declare robot
    # ownership separately from task objects, even when paths share a parent.
    import json
    from pathlib import Path
    from pxr import Usd,UsdPhysics
    path=Path(session.root)/'scene_roles.json'
    if not path.is_file():
        raise ValueError('Whole-robot collisions require declared robot body ownership')
    declaration=json.loads(path.read_text())
    if declaration.get('schema_version')!='arx.scene_roles.v1':
        raise ValueError('Unsupported scene-role ownership declaration')
    roots=declaration['roles']['robot']
    bodies=set();joints={}
    for root in roots:
        prim=session.stage.GetPrimAtPath(root)
        if not prim or not prim.IsValid():
            raise ValueError('Declared robot ownership prim is missing: '+root)
        for child in Usd.PrimRange(prim):
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                bodies.add(str(child.GetPath()))
            if child.IsA(UsdPhysics.Joint):
                joints[str(child.GetPath())]=UsdPhysics.Joint(child)
    if session.config['articulation_prim'] not in bodies:
        raise ValueError('Declared robot ownership omits articulation root')
    owned=[]
    for name,joint in joints.items():
        targets={str(p) for p in (*joint.GetBody0Rel().GetTargets(),*joint.GetBody1Rel().GetTargets())}
        if targets and targets<=bodies:
            owned.append(name)
    expected={name for names in session.mapping.joint_names for name in names}
    if not expected<={path.rsplit('/',1)[-1] for path in owned}:
        raise ValueError('Declared robot ownership omits mapped control joints')
    return {'robot_bodies':sorted(bodies),'robot_joints':sorted(owned)},'scene_roles.json'


def configure(session):
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
    stage=session.stage
    from pathlib import Path
    asset=Path(getattr(session,'collision_geometry_asset',Path(__file__).parent/'assets/robot_collision_baked.usdc'))
    if not asset.is_file():raise FileNotFoundError('Missing qualified whole-robot collision overlay: '+str(asset))
    layer=stage.GetSessionLayer()
    if str(asset) not in layer.subLayerPaths:layer.subLayerPaths.append(str(asset))
    profile,ownership_source=declared_ownership(session)
    bodies=set(profile['robot_bodies']); added=[]; excluded=[]; coverage={}
    from .finger_collision import qualify
    with Usd.EditContext(stage,stage.GetSessionLayer()):
        qualified_fingers=qualify(stage,bodies)
    for path in sorted(bodies):
        link=stage.GetPrimAtPath(path)
        existing=[p for p in Usd.PrimRange(link) if p.HasAPI(UsdPhysics.CollisionAPI)]
        if not existing:
            for prim in Usd.PrimRange(link):
                if not prim.IsA(UsdGeom.Mesh): continue
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexDecomposition')
                api=PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
                api.CreateHullVertexLimitAttr(64);api.CreateMaxConvexHullsAttr(256)
                api.CreateVoxelResolutionAttr(1000000);api.CreateErrorPercentageAttr(.1)
                added.append(str(prim.GetPath()))
        for prim in existing:
            if prim.IsA(UsdGeom.Mesh) and not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
        enabled=[p for p in Usd.PrimRange(link) if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
        if not enabled:raise ValueError('Robot link has no enabled collision mesh: '+path)
        coverage[path]=len(enabled)
        PhysxSchema.PhysxContactReportAPI.Apply(link).CreateThresholdAttr(0.0)
    # Only directly joint-connected mechanical interfaces are excluded. Never
    # suppress a contact simply because it was found in the default pose.
    for path in profile['robot_joints']:
        joint=UsdPhysics.Joint(stage.GetPrimAtPath(path))
        a=joint.GetBody0Rel().GetTargets();b=joint.GetBody1Rel().GetTargets()
        if a and b and str(a[0]) in bodies and str(b[0]) in bodies:
            UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(a[0])).CreateFilteredPairsRel().AddTarget(b[0])
            excluded.append([str(a[0]),str(b[0])])
    session.config.setdefault('robot_physics',{}).setdefault('articulation',{})['self_collision']=True
    PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(session.config['articulation_prim'])).CreateEnabledSelfCollisionsAttr(True)
    return {'qualified_fingers':qualified_fingers,'ownership_source':ownership_source,'bodies':sorted(bodies),'added_meshes':added,'adjacent_filtered_pairs':excluded,'self_collision_enabled':True,'geometry_asset':str(asset),'geometry_method':'baked_component_convex_hulls','enabled_shapes_by_link':coverage}


class ContactMonitor:
    """Contact reports remain host-private; never inserted into recorded frames."""
    def __init__(self,session,manifest):
        import omni.physx
        self.session=session;self.manifest=manifest;self.bodies=set(manifest['bodies'])
        self.events=deque(maxlen=128);self.sequence=0;self.last={}
        self.expected_jaw_touches=0;self.expected_pairs={}
        from pxr import UsdPhysics
        joints={p.GetName():p for p in session.stage.Traverse() if p.IsA(UsdPhysics.PrismaticJoint)}
        signs=session.config.get('finger_joint_signs')
        if signs:
            for slot,channel in enumerate((6,13)):
                names=session.mapping.joint_names[channel]
                if len(names)!=2 or any(name not in joints for name in names):continue
                targets=[UsdPhysics.Joint(joints[name]).GetBody1Rel().GetTargets() for name in names]
                if any(len(body)!=1 for body in targets):continue
                pair=frozenset(str(body[0]) for body in targets)
                closed=[session.mapping.finger_ranges[slot][0]*sign for sign in signs[slot]]
                self.expected_pairs[pair]=(session.joint_indices[channel],closed,.05*abs(session.mapping.finger_ranges[slot][1]-session.mapping.finger_ranges[slot][0]))

        self.subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._contact)
    def _expected_jaw_touch(self,a,b,depth):
        # Only negligible residual contact between the two commanded-closed
        # jaws is expected. No other robot pair or substantial overlap is hidden.
        if depth < -1e-5:return False  # 10 micrometres
        expected=self.expected_pairs.get(frozenset((a,b)))
        target=getattr(self.session,'_last_native_target',None)
        if expected is None or target is None:return False
        indices,closed,tolerance=expected
        return all(abs(float(target[index])-value)<=tolerance for index,value in zip(indices,closed))

    def _contact(self,headers,data):
        from pxr import PhysicsSchemaTools
        for h in headers:
            a=str(PhysicsSchemaTools.intToSdfPath(h.actor0));b=str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            if a not in self.bodies or b not in self.bodies or a==b:continue
            points=list(data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data])
            # Positive separation is the speculative contact envelope, not contact.
            penetrating=[p for p in points if float(p.separation)<=0]
            if not penetrating:continue
            depth=min(float(p.separation) for p in penetrating)
            if self._expected_jaw_touch(a,b,depth):
                self.expected_jaw_touches+=1
                continue
            pair=tuple(sorted((a,b)));now=float(self.session.world.current_time)
            if now-self.last.get(pair,-100)<.25:continue
            self.last[pair]=now;self.sequence+=1
            self.events.append({'sequence':self.sequence,'simulation_time_s':now,'bodies':list(pair),
                'minimum_separation_m':min(float(p.separation) for p in penetrating),
                'contact_points':len(penetrating),'kind':'self_collision','terminal':False})
    def snapshot(self):
        return {'enabled':True,'expected_jaw_touch_count':self.expected_jaw_touches,'event_count':self.sequence,'recent':list(self.events),
                'warning':'Self-contact detected; inspect and avoid further contact.' if self.events else None,
                'terminates_episode':False}
