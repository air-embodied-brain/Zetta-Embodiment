"""Geometric support test for a rigid base resting on a flat tabletop."""
import numpy as np

def hull_xy(points):
    points=sorted(set(tuple(map(float,p[:2])) for p in points))
    if len(points)<3:raise ValueError('Support footprint needs at least three distinct points')
    def cross(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    lower=[];upper=[]
    for p in points:
        while len(lower)>=2 and cross(lower[-2],lower[-1],p)<=0:lower.pop()
        lower.append(p)
    for p in reversed(points):
        while len(upper)>=2 and cross(upper[-2],upper[-1],p)<=0:upper.pop()
        upper.append(p)
    result=np.array(lower[:-1]+upper[:-1])
    if len(result)<3:raise ValueError('Degenerate support footprint')
    return result

def area(polygon):
    if len(polygon)<3:return 0.0
    p=np.asarray(polygon);return abs(float(np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))))*.5

def intersection(subject,clip):
    output=[np.array(p,dtype=float) for p in subject]
    for a,b in zip(clip,np.roll(clip,-1,axis=0)):
        incoming=output;output=[]
        if not incoming:break
        edge=b-a
        def side(p):return edge[0]*(p[1]-a[1])-edge[1]*(p[0]-a[0])
        previous=incoming[-1];sp=side(previous)
        for point in incoming:
            sn=side(point)
            if (sn>=-1e-12)!=(sp>=-1e-12):
                denominator=sp-sn
                if abs(denominator)>1e-15:output.append(previous+(point-previous)*(sp/denominator))
            if sn>=-1e-12:output.append(point)
            previous=point;sp=sn
    return output

def support_test(target_points_world,support_polygon_xy,surface_z,*,max_gap_m=.01,max_penetration_m=.005,min_overlap_fraction=.5):
    target=np.asarray(target_points_world,dtype=float)
    polygon=np.asarray(support_polygon_xy,dtype=float)
    if target.ndim!=2 or target.shape[1]!=3 or not np.isfinite(target).all() or not np.isfinite(polygon).all() or not np.isfinite(surface_z):raise ValueError('Nonfinite/invalid support geometry')
    if max_gap_m<0 or max_penetration_m<0 or not 0<min_overlap_fraction<=1:raise ValueError('Invalid support thresholds')
    footprint=hull_xy(target);support=hull_xy(polygon)
    total=area(footprint)
    if total<=1e-12:raise ValueError('Degenerate target footprint')
    overlap=min(1.,max(0.,area(intersection(footprint,support))/total))
    gap=float(target[:,2].min()-surface_z)
    near=-max_penetration_m<=gap<=max_gap_m
    within=overlap>=min_overlap_fraction
    return {'on_support':bool(near and within),'support_method':'measured_base_tabletop_geometry_v2',
            'support_gap_m':gap,'support_overlap_fraction':overlap,
            'support_height_ok':bool(near),'support_footprint_ok':bool(within)}

def bounds_corners(low,high):
    return np.array([[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])],dtype=float)

def usd_support_geometry(stage,target_path,support_path):
    """Static local base bounds + actual tabletop vertices, never the desk origin."""
    from pxr import Usd,UsdGeom
    target=stage.GetPrimAtPath(target_path);support=stage.GetPrimAtPath(support_path)
    if not target or not support:raise ValueError('Missing target or support prim')
    cache=UsdGeom.BBoxCache(0,[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy],useExtentsHint=False)
    bounds=cache.ComputeUntransformedBound(target).ComputeAlignedRange()
    corners=bounds_corners(bounds.GetMin(),bounds.GetMax())
    vertices=[]
    for prim in Usd.PrimRange(support):
        if not prim.IsA(UsdGeom.Mesh):continue
        points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
        if points.size==0:continue
        T=np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0),dtype=float)
        vertices.append((np.c_[points,np.ones(len(points))]@T)[:,:3])
    if not vertices:raise ValueError('Tabletop support requires mesh geometry')
    points=np.concatenate(vertices)
    top=float(points[:,2].max())
    # The fixed room desk has a flat tabletop; exclude its legs and lower faces.
    surface=points[points[:,2]>=top-.002]
    return corners,hull_xy(surface),top
