"""Portable controller for the newly generated PickUpTestTube MuJoCo seed."""
import json
from pathlib import Path
import mujoco
import numpy as np

class PickUpTestTubeEnv:
    def __init__(self, root=None, image_observations=False, max_steps=1000):
        self.root=Path(root or Path(__file__).parent)
        self.config=json.loads((self.root/'runtime_config.json').read_text())
        self.model=mujoco.MjModel.from_xml_path(str(self.root/'scene/scene.xml'))
        self.data=mujoco.MjData(self.model); self.max_steps=max_steps; self.steps=0
        self.joints=[self.model.joint(f'right_joint{i}').id for i in range(1,9)]
        self.qadr=np.array([self.model.jnt_qposadr[j] for j in self.joints])
        self.aids=np.array([self.model.actuator(f'motor_right_joint{i}').id for i in range(1,9)])
        self.link_names=[self.model.body(i).name for i in range(1,self.model.nbody)]
        self.bids=np.arange(1,self.model.nbody)
        self.initial_target=np.zeros(8);self.peak=np.zeros(self.model.nu);self.max_pen=0.;self.initial_z=0.
    def _target(self,a):
        a=np.asarray(a,float); out=np.zeros(8);out[:6]=a[7:13]
        lo,hi=self.model.jnt_range[self.joints[6]]
        closed=np.clip((-a[13])/3.4,0,1); out[6:]=hi+(lo-hi)*closed
        return out
    def reset(self, seed=None, options=None):
        eid=int((options or {}).get('episode_id',0)); self.steps=0
        mujoco.mj_resetDataKeyframe(self.model,self.data,0)
        with np.load(self.root/f'episodes/episode_{eid:06d}.npz') as z:
            state=z['state']; qpos=z['initial_qpos'].copy();qvel=z['initial_qvel'].copy();ctrl=z['initial_ctrl'].copy()
        if qpos.shape==self.data.qpos.shape:self.data.qpos[:]=qpos;self.data.qvel[:]=qvel;self.data.ctrl[:]=ctrl
        target=self._target(state);self.data.qpos[self.qadr]=target;self.data.ctrl[self.aids]=target
        self.target=target;self.peak[:]=0;self.max_pen=0.;mujoco.mj_forward(self.model,self.data)
        self.initial_z=float(self.data.xpos[self.model.body('pink_labelled_target_tube').id,2])
        return {},self._info()
    def step(self, action):
        target=self._target(action); n=round((1/30)/self.model.opt.timestep)
        for k in range(n):
            self.data.ctrl[self.aids]=self.target+(target-self.target)*(k+1)/n;mujoco.mj_step(self.model,self.data)
            self.peak=np.maximum(self.peak,np.abs(self.data.actuator_force))
            if self.data.ncon:self.max_pen=max(self.max_pen,float(-self.data.contact.dist.min()))
        self.target=target;self.steps+=1
        return {},0.,False,self.steps>=self.max_steps,self._info()
    def _info(self):
        z=float(self.data.xpos[self.model.body('pink_labelled_target_tube').id,2]);lift=z-self.initial_z
        return {'peak_actuator_force':self.peak.tolist(),'max_contact_penetration_m':self.max_pen,
                'max_lift_m':lift,'success_proxy':bool(lift>=self.config['success_proxy']['lift_m']),
                'warnings':{mujoco.mjtWarning(i).name:int(w.number) for i,w in enumerate(self.data.warning) if w.number}}
    def camera_calibration(self):
        return {self.model.camera(i).name:{'position':self.data.cam_xpos[i].tolist(),'rotation':self.data.cam_xmat[i].reshape(3,3).tolist(),'fovy':float(self.model.cam_fovy[i])} for i in range(self.model.ncam)}
    def close(self): pass
