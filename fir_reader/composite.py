"""Streaming fusion on matched fine and coarse papyrus renders. No study dependencies."""
from dataclasses import asdict
import json

import numpy as np

from . import __version__
from .grid import Grid,Reduced
from .diffusion import diffuse
from .kernels import encode
from .lift import Window,Field
from .model import THREE,MAX,ordinary
from .validation import check

CENTRE=np.s_[64:192,64:192]


def patch(source,i,j):
    h,w=source.shape
    y,x=128*i,128*j
    t,l=max(0,y-64),max(0,x-64)
    a=source[t:min(h,y+192),l:min(w,x+192)]
    v=np.zeros((256,256),a.dtype)
    r,c=t-y+64,l-x+64
    v[r:r+len(a),c:c+a.shape[1]]=a
    return v


def panel(low,high):
    """One 128-square field. The registered input retains fractional byte levels."""
    if high.dtype!=np.dtype("<u2") or high.shape!=(256,256) or np.any(high>MAX):
        raise ValueError("Expected a 256 square fine prediction in byte×256")
    if low.dtype!=np.uint8 or low.shape!=(3,256,256):
        raise ValueError("Need three coarse predictions")
    c=ordinary(low)["sensitive"]
    f=high[CENTRE].copy()
    return dict(original=f,coarse=c,equal=((f.astype("u4")+c)//2).astype("<u2"),
                fused=((3*f.astype("u4")+c)//4).astype("<u2"))


def interpolate(raw,window,fields):
    """Use native fine evidence without a resampling round trip."""
    c=window.sample(fields["coarse"],raw)
    return dict(original=raw.astype("<u2")*256,coarse=encode(c),
                equal=encode(.5*(raw+c)),fused=encode(.75*raw+.25*c))


def stream(high,low,fine,coarse,tick,*,native=False):
    """Yield (row, column, field) in output coordinates. No full-surface allocations."""
    check([high])
    check(low)
    if len(low)!=3 or low[0].shape!=coarse.shape or high.shape!=fine.shape:
        raise ValueError("Matched grids and three coarse maps required")
    reduced=Reduced(high,fine,coarse,rounded=False)
    def obtain(i,j):
        surfaces=np.stack([patch(a,i,j) for a in low])
        registered=encode(patch(reduced,i,j))
        data=panel(surfaces,registered)
        if not native:
            data["diffuse"]=diffuse(registered.astype("f4")/256)
        tick()
        return data
    field=Field(obtain)
    h,w=fine.shape if native else coarse.shape
    step=256 if native else 128
    for y in range(0,h,step):
        for x in range(0,w,step):
            u,v=min(h-y,step),min(w-x,step)
            if native:
                raw=high[y:y+u,x:x+v]
                a=Window(fine,coarse,y,x,u,v)
                values=interpolate(raw,a,field.crop(a))
            else:
                a=Window(coarse,fine,y,x,u,v)
                values={k:d[:u,:v] for k,d in obtain(y//128,x//128).items()}
                for key in ("fused","equal"):
                    values[key][~a.common]=values["coarse"][~a.common]
            values["common"]=a.common.astype("<u2")*MAX
            yield y,x,values
            tick()
    field.fetch.cache_clear()


def predict(src,dst,fmt,tick=lambda:None,*,native=False,origin=(0,0)):
    if fmt not in ("zarr","npy"):
        raise ValueError("Use npy or zarr")
    if dst.resolve().is_relative_to(src.resolve()):
        raise ValueError("Choose an output outside the input directory")
    grids=json.loads((src/"grids.json").read_bytes())
    fine,coarse=(Grid(**grids[k]) for k in ("fine","coarse"))
    shape=fine.shape if native else coarse.shape
    if len(origin)!=2 or not all(0<=i<n for i,n in zip(origin,shape)):
        raise ValueError("Preview origin outside output")
    def load(k):
        if fmt=="zarr":
            import zarr
            return zarr.open_array(str(src/(k+".zarr")),mode="r")
        return np.load(src/(k+".npy"),mmap_mode="r",allow_pickle=False)
    def create(k):
        if fmt=="zarr":
            import zarr
            return zarr.open_array(str(dst/(k+".zarr")),mode="w-",shape=shape,
                                   dtype="<u2",chunks=(128,128))
        return np.lib.format.open_memmap(dst/(k+".npy"),mode="w+",shape=shape,dtype="<u2")
    outputs={}
    common=0
    for y,x,s in stream(load("fine"),[load(k) for k in THREE],fine,coarse,tick,native=native):
        if not outputs:
            dst.mkdir()
            outputs={k:create(k) for k in s}
        for k,v in s.items():
            outputs[k][y:y+v.shape[0],x:x+v.shape[1]]=v
        common+=int(np.count_nonzero(s["common"]))
    for v in outputs.values():
        if hasattr(v,"flush"):
            v.flush()
    meta=dict(version=__version__,mode="fusion",fine=asdict(fine),coarse=asdict(coarse),
              output_grid="fine" if native else "coarse",shape=shape,layers=list(outputs),
              common=common,maximum=MAX,format=fmt)
    (dst/"complete.json").write_text(json.dumps(meta,indent=2)+"\n")
    return outputs
