import json, runpy, sys
import numpy as np
from scipy.optimize import minimize, LinearConstraint
from scipy.spatial import ConvexHull
path=sys.argv.pop(1)
g=runpy.run_path(path)
paper=g['papers']; hulls=g['hulls']
for upper,V in hulls.items():
    if paper[upper]['floor_supported']: continue
    for lower,W in hulls.items():
        if upper==lower: continue
        A,a=np.split(ConvexHull(V).equations,[3],axis=1)
        B,b=np.split(ConvexHull(W).equations,[3],axis=1)
        joint=np.block([[A,np.zeros_like(A)],[np.zeros_like(B),B]])
        x0=np.r_[np.mean(V,axis=0),np.mean(W,axis=0)]
        d=lambda x:x[:3]-x[3:]
        fit=minimize(lambda x: np.sum(d(x)**2),x0,jac=lambda x: np.r_[2*d(x),-2*d(x)],
            constraints=LinearConstraint(joint,-np.inf,-np.r_[a[:,0],b[:,0]]),method='SLSQP',
            options={'ftol':1e-14,'maxiter':300})
        print(json.dumps(dict(upper=upper,lower=lower,gap=np.linalg.norm(d(fit.x)),x=fit.x.tolist(),success=bool(fit.success),max_constraint=float(np.max(joint@fit.x+np.r_[a[:,0],b[:,0]])))))

