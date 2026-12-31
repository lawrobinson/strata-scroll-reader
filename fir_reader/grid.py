"""Area reduction and centre correction for two tifxyz canvases from the same grid.

See https://github.com/slchicoineau-creator/tifxyz-canvas-map for the render convention.
Expect the same physical segment and orientation. This does not register unrelated meshes.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Grid:
    """Grid point counts, mesh scales and optional render scale in row/column order."""
    rows:int
    cols:int
    scale_y:float
    scale_x:float
    render:float=1.

    def __post_init__(self):
        if any(type(n)!=int or n<1 for n in (self.rows,self.cols)):
            raise ValueError("Expected positive mesh dimensions")
        if any(not math.isfinite(x) or x<=0 for x in (self.scale_y,self.scale_x,self.render)):
            raise ValueError("Expected positive finite scales")

    @property
    def shape(self):
        return tuple(max(1,math.floor(.5+n*self.render/s)) for n,s in
                     ((self.rows,self.scale_y),(self.cols,self.scale_x)))

    def axis(self,d):
        return (self.rows,self.cols)[d], (self.scale_y,self.scale_x)[d]/self.render, self.shape[d]


def move(p,source,dest,d):
    """Map integer-centred source pixels through the two mesh grids."""
    a,unit,extent=source.axis(d)
    b,other,size=dest.axis(d)
    centred=(np.asarray(p,dtype="f8")+.5-extent*.5)*unit
    return ((centred+.5)*(b/a)-.5)/other+size*.5-.5


def _plan(fine,coarse,d,start,stop,correct):
    f,c=fine.shape[d],coarse.shape[d]
    if f<c or not 0<=start<stop<=c:
        raise ValueError("Require finer source grid and a valid crop")
    idx=np.arange(start,stop,dtype="i8")
    u=(move(idx,coarse,fine,d)+.5)*(c/f)-.5 if correct else idx.astype("f8")
    valid=(u>=-.5)&(u<=c-.5)
    lower=np.floor(u).astype("i8")
    blend=(u-lower).astype("f4")
    lo=lower.clip(0,c-1)
    hi=(lower+1).clip(0,c-1)
    # Exact footprint overlaps in integer units. Divide only once.
    edges=np.arange(lo[0],hi[-1]+1,dtype="i8")*f
    cells=edges[:,None]//c+np.arange(1+(f+c-1)//c)
    overlaps=np.maximum(0,np.minimum((cells+1)*c,edges[:,None]+f)-np.maximum(cells*c,edges[:,None]))
    first,last=int(edges[0]//c),int((edges[-1]+f+c-1)//c)
    if not np.all(overlaps.sum(1)==f):
        raise ArithmeticError("Lost pixel coverage")
    footprint=(cells.clip(max=last-1)-first,(overlaps/f).astype("f4"))
    interp=(lo-lo[0],hi-lo[0],blend,valid)
    return slice(first,last),footprint,interp


def _linear(v,d,plan):
    left,right,w,valid=plan
    weights=w[:,None] if d==0 else w[None,:]
    value=(1-weights)*np.take(v,left,axis=d)+weights*np.take(v,right,axis=d)
    if d==0:
        value[~valid,:]=0
    else:
        value[:,~valid]=0
    return value


class Reduced:
    """Windowed float32 or rounded uint8 view of a finer prediction on the coarse canvas."""
    def __init__(self,source,fine,coarse,*,correct=True,rounded=True):
        if tuple(source.shape)!=fine.shape or source.dtype!=np.uint8:
            raise ValueError("Map does not match the finer grid")
        if any(a>b or b>16*a for a,b in zip(coarse.shape,fine.shape)):
            raise ValueError("Unsupported resolution ratio")
        self.source,self.fine,self.coarse=source,fine,coarse
        self.correct,self.rounded=correct,rounded
        self.shape=coarse.shape
        self.dtype=np.dtype("u1" if rounded else "f4")

    def __getitem__(self,key):
        if len(key)!=2 or any(not isinstance(a,slice) or a.step not in (1,None) for a in key):
            raise ValueError("Use two contiguous slices")
        spans=[s.indices(n)[:2] for s,n in zip(key,self.shape)]
        if any(b-a>512 for a,b in spans):
            raise ValueError("Read at most 512 pixels per side")
        if any(a>=b for a,b in spans):
            return np.empty(tuple(max(0,b-a) for a,b in spans),self.dtype)
        plans=[_plan(self.fine,self.coarse,d,a,b,self.correct) for d,(a,b) in enumerate(spans)]
        a=self.source[plans[0][0],plans[1][0]].astype("f4")
        for d in (1,0):
            ids,weight=plans[d][1]
            result=0
            for k in range(ids.shape[1]):
                w=weight[:,k,None] if d==0 else weight[None,:,k]
                result=result+np.take(a,ids[:,k],axis=d)*w
            a=result
        for d in (0,1):
            a=_linear(a,d,plans[d][2])
        return np.floor(a.clip(0,255)+.5).astype("u1") if self.rounded else a
