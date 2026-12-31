"""Tile-local stroke, contrast and continuity channels. No fit, mask or target labels here."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

CENTRE=np.s_[64:192,64:192]


def box(a):
    sums=np.pad(a.cumsum(0,dtype="f8").cumsum(1),((1,0),(1,0)))
    def avg(h,w=None,extra=0):
        if w is None:
            w=h
        if min(h,w)<0 or max(h,w)+extra>64:
            raise ValueError("Insufficient halo")
        n=128+2*extra
        def corner(i,j):
            i+=64-extra
            j+=64-extra
            return sums[i:i+n,j:j+n]
        return ((corner(h+1,w+1)-corner(-h,w+1)-corner(h+1,-w)+corner(-h,-w))
                /((h*2+1)*(w*2+1))).astype("f4")
    return avg


def local(levels):
    if levels.shape!=(256,256) or levels.dtype!=np.float32:
        raise ValueError("Expected float32 byte units on a 256 pixel patch")
    a=box(levels)
    sq=box(levels*levels)
    root=levels[CENTRE]
    out={"raw":root}
    for radius in (3,8,14,24,40,60):
        out["mean"+str(radius)]=a(radius)
    near,mid,far=out["mean8"],out["mean24"],out["mean60"]
    for radius,m in ((8,near),(24,mid),(60,far)):
        out["sd"+str(radius)]=np.sqrt(np.maximum(0,sq(radius)-m*m))
    out["half"]=.5*(root+out["mean14"])
    out["deviation"]=abs(root-near)
    out["unsharp"]=root+.4*(near-far)
    out["broad_contrast"]=(mid-far)*128/(20+out["sd60"])
    out["narrow_contrast"]=(root-mid)*80/(14+out["sd24"])
    out["variance_gate"]=near+(root-near)*(out["sd8"]/(out["sd8"]+12))
    out["saturation"]=np.maximum(0,root-192)
    out["logit"]=50*np.log((root+12)/(267-root))
    for width in (8,20):
        out["axes"+str(width)]=np.maximum(a(width,44),a(44,width))
    # Contrast against both sides of a proposed stroke. Opposite support avoids
    # treating every one-sided extension into a blank as a continuing stroke.
    for dist,rad in ((12,3),(26,6),(44,9)):
        pad=dist+3
        field=a(rad,extra=pad)
        path=np.full_like(root,-np.inf)
        closed=path.copy()
        ridge=path.copy()
        edge=path.copy()
        surround=np.zeros_like(root)
        affinity=np.zeros_like(root)
        centre=field[pad:pad+128,pad:pad+128]
        for theta in np.arange(8)*np.pi/8:
            dy,dx=round(dist*np.sin(theta)),round(dist*np.cos(theta))
            def at(y,x):
                i,j=pad+y,pad+x
                return field[i:i+128,j:j+128]
            u,v=at(dy,dx),at(-dy,-dx)
            cross=.5*(at(dx,-dy)+at(-dx,dy))
            ends=.5*(u+v)
            np.maximum(path,ends,out=path)
            np.maximum(closed,np.minimum(u,v),out=closed)
            np.maximum(ridge,np.minimum(u,v)+.4*(centre-cross),out=ridge)
            np.maximum(edge,abs(u-v),out=edge)
            for side in (u,v):
                weight=1/(1+((side-centre)/32)**2)
                surround+=weight*side
                affinity+=weight
        for name,value in (("axis",path),("closed",closed),("ridge",ridge),("edge",edge),
                           ("diffuse",(centre+surround)/(1+affinity))):
            out[name+str(dist)]=value
    return out


def coarse_features(low):
    if low.shape!=(3,256,256) or low.dtype!=np.uint8:
        raise ValueError("Three public maps required")
    x=low.astype("f4")
    centre=x[:,64:192,64:192]
    mean=x.mean(0)
    blend=.5*mean+.5*x[1]
    out=local(blend)
    out["average"]=mean[CENTRE]
    out["spread"]=centre.max(0)-centre.min(0)
    out["weakest"]=centre.min(0)
    out["strongest"]=centre.max(0)
    out["consensus"]=np.median(centre,axis=0)
    for name,u in zip(("v3","argus","v4"),x,strict=True):
        m=box(u)
        out[name]=u[CENTRE]
        out[name+"_small"]=m(10)
        out[name+"_large"]=m(40)
        out[name+"_residual"]=u[CENTRE]-m(20)
        out[name+"_high"]=np.maximum(0,u[CENTRE]-180)
    return out


def channels(mode,low,fine):
    if mode=="coarse":
        return coarse_features(low)
    hi=local(fine.astype("f4")/256)
    if mode=="single":
        return hi
    if mode!="dual":
        raise ValueError("Bad feature group")
    lo=coarse_features(low)
    out=dict(hi)
    out.update({"c_"+k:v for k,v in lo.items()})
    out["disagree"]=abs(hi["raw"]-lo["raw"])
    out["both"]=np.minimum(hi["mean8"],lo["mean8"])
    out["rescue"]=np.maximum(hi["mean24"],lo["mean24"])
    out["same_edge"]=np.minimum(hi["edge26"],lo["edge26"])
    return out


def infer(f,model):
    """A monotone display transform of the linear decision, not a posterior."""
    a=np.full_like(f["raw"],model["intercept"])
    for name,coef in model["weights"].items():
        a+=f[name]*coef
    return (127.5+(255/np.pi)*np.arctan(.4*a)).astype("f4")


@lru_cache(maxsize=1)
def weights():
    return json.loads(Path(__file__).with_name("weights.json").read_bytes())


def fitted(patch):
    """Experimental model trained on 9B, 841, 500P2 and 814. Never use for their holdout scores."""
    from .kernels import encode
    if patch.dtype!=np.uint8 or patch.shape!=(1,256,256):
        raise ValueError("One byte map is required")
    x=local(patch[0].astype("f4"))
    params=weights()
    return dict(original=encode(x["raw"]),pooled=encode(infer(x,params["box"])),
                directional=encode(infer(x,params["full"])),diffuse=encode(.6*x["raw"]+.4*x["diffuse26"]))
