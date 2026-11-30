"""Experimental scale/translation-invariant cloud metrics, disabled in promotion.

A shape score normalizes each object's visible cloud independently, so it cannot
measure successful lifting, position, or physical size. The trajectory score
instead fits a single gauge using corresponding static anchors, then freezes it.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree

def _cloud(points):
    a=np.asarray(points,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=3:
        raise ValueError("Expected N x 3 points")
    return a[np.isfinite(a).all(axis=1)]

def _chamfer(a,b,trim):
    if not 0<trim<=1:raise ValueError("trim must be in (0, 1]")
    distances=[cKDTree(b).query(a)[0],cKDTree(a).query(b)[0]]
    return float(np.mean([np.sort(d)[:max(1,int(np.ceil(trim*len(d))))].mean() for d in distances]))

def normalized_shape_distance(real,simulated,*,trim=.95,min_points=32):
    """Translation/positive-uniform-scale invariant; orientation is preserved.

    Visibility and object membership must be matched before calling. Independently
    centered visible fragments are biased by occlusion, not complete geometry GT.
    """
    a,b=_cloud(real),_cloud(simulated)
    if min(len(a),len(b))<min_points:
        return {"available":False,"distance":None,"reason":"insufficient_points"}
    center_a,center_b=a.mean(0),b.mean(0)
    a,b=a-center_a,b-center_b
    scale_a=np.sqrt(np.mean(np.sum(a*a,axis=1)))
    scale_b=np.sqrt(np.mean(np.sum(b*b,axis=1)))
    if min(scale_a,scale_b)<1e-9:
        return {"available":False,"distance":None,"reason":"degenerate_cloud"}
    return {"available":True,"distance":_chamfer(a/scale_a,b/scale_b,trim),
            "unit":"dimensionless","real_points":len(a),"sim_points":len(b),
            "real_rms_radius":float(scale_a),"sim_rms_radius":float(scale_b),
            "measures_action_effect":False}

@dataclass(frozen=True)
class FrozenSceneGauge:
    scale: float
    translation: tuple[float,float,float]
    reference_length: float
    anchor_rmse_normalized: float

    @classmethod
    def fit(cls,real_anchors,sim_anchors):
        """Fit ONLY corresponding static scene anchors once per episode.

        Rotation must already agree with the fixed world/camera orientation.
        Fitting a fresh transform to a manipulated object is explicitly forbidden.
        """
        a=np.asarray(real_anchors,dtype=np.float64)
        b=np.asarray(sim_anchors,dtype=np.float64)
        if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or len(a)<3:
            raise ValueError("At least three corresponding static 3D anchors required")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Nonfinite static anchors")
        ac,bc=a-a.mean(0),b-b.mean(0)
        variance=float(np.sum(ac*ac))
        ref=float(np.sqrt(np.mean(np.sum(bc*bc,axis=1))))
        if variance<1e-12 or ref<1e-9 or np.linalg.matrix_rank(ac)<2:
            raise ValueError("Degenerate static anchor configuration")
        scale=float(np.sum(ac*bc)/variance)
        if scale<=0:raise ValueError("Positive scale and matching orientation required")
        translation=b.mean(0)-scale*a.mean(0)
        residual=scale*a+translation-b
        rmse=float(np.sqrt(np.mean(np.sum(residual*residual,axis=1)))/ref)
        return cls(scale,tuple(translation),ref,rmse)

    def apply(self,points):
        return self.scale*np.asarray(points,dtype=float)+np.asarray(self.translation)

    def state_distance(self,real,simulated,*,trim=.95,min_points=32):
        a,b=_cloud(self.apply(real)),_cloud(simulated)
        if min(len(a),len(b))<min_points:
            return {"available":False,"distance":None,"reason":"insufficient_points"}
        value=_chamfer(a,b,trim)/self.reference_length
        return {"available":True,"distance":value,"unit":"static_anchor_rms_radius",
                "real_points":len(a),"sim_points":len(b),
                "anchor_rmse_normalized":self.anchor_rmse_normalized,
                "measures_action_effect":True,"alignment_refit":False}
