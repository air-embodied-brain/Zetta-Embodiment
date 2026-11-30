"""Real-observation-defined foreground photometric supervision."""
from __future__ import annotations
import numpy as np

def foreground_mse(real, simulated, masks, valid, weights):
    real=np.asarray(real);simulated=np.asarray(simulated)
    masks=np.asarray(masks,dtype=bool);valid=np.asarray(valid,dtype=bool)
    weights=np.asarray(weights,dtype=float)
    if real.shape != simulated.shape or real.ndim != 3 or real.shape[-1] != 3:
        raise ValueError("Matching RGB images required")
    if masks.shape != (len(valid),*real.shape[:2]) or weights.shape != valid.shape or np.any(weights<0):
        raise ValueError("Matching nonnegative mask weights required")
    error=np.mean(((real.astype(float)-simulated.astype(float))/255)**2,axis=-1)
    values=np.full(len(valid),np.nan)
    for i in range(len(valid)):
        if valid[i] and masks[i].any():
            values[i]=float(error[masks[i]].mean())
    observed=np.isfinite(values)&(weights>0)
    if not observed.any():
        return None,values
    return float(np.sum(values[observed]*weights[observed])/weights[observed].sum()),values

def combine_photometric(global_loss, foreground_loss, mode):
    if mode=="whole_frame" or foreground_loss is None:
        return float(global_loss)
    if mode!="foreground_balanced":
        raise ValueError("Unknown photometric objective")
    return float(.5*global_loss+.5*foreground_loss)
