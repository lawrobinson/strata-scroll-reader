"""Small, windowed reconstruction on the native prediction grid."""
from functools import lru_cache
import numpy as np

from .grid import move


class Window:
    """Bilinear sampling plan. Coordinates are pixel centres in the two renders."""
    def __init__(self,fine,coarse,y,x,h,w):
        self.plans=[]
        self.bounds=[]
        self.shape=(h,w)
        for d,(p,count,size) in enumerate(zip((y,x),(h,w),coarse.shape)):
            if not (0<count<=512 and 0<=p<p+count<=fine.shape[d]):
                raise ValueError("Native crop out of bounds")
            q=move(np.arange(p,p+count),fine,coarse,d)
            valid=(q>=-.5)&(q<=size-.5)
            q=q.clip(0,size-1)
            left=np.floor(q).astype("i8")
            right=np.minimum(left+1,size-1)
            self.bounds.append((int(left[0]),int(right[-1]+1)))
            self.plans.append((left-left[0],right-left[0],(q-left).astype("f4"),valid))
        self.common=self.plans[0][-1][:,None]&self.plans[1][-1][None,:]

    @property
    def support(self):
        return tuple(stop-start for start,stop in self.bounds)

    def sample(self,block,fallback):
        """Interpolate one byte×256 field, returning float32 byte levels."""
        if block.shape!=self.support or block.dtype!=np.dtype("<u2") or fallback.shape!=self.shape:
            raise ValueError("Mismatched reconstruction")
        a=block.astype("f4")/256
        for d in (1,0):
            left,right,w,_=self.plans[d]
            if d==0:
                w=w[:,None]
            a=(1-w)*np.take(a,left,axis=d)+w*np.take(a,right,axis=d)
        np.copyto(a,fallback,where=~self.common)
        return a


class Field:
    """Compute each intersecting 128-square coarse patch once within a short cache."""
    def __init__(self,obtain,capacity=12):
        self.fetch=lru_cache(maxsize=capacity)(obtain)

    def crop(self,window):
        (t,b),(l,r)=window.bounds
        out={}
        for i in range(t//128,b//128+1):
            y,z=max(t,128*i),min(b,128*i+128)
            if z<=y:
                continue
            for j in range(l//128,r//128+1):
                x,w=max(l,128*j),min(r,128*j+128)
                if w<=x:
                    continue
                values=self.fetch(i,j)
                if not out:
                    out={k:np.empty(window.support,"<u2") for k in values}
                if not out or set(values)!=set(out):
                    raise ValueError("Missing field")
                for name,u in values.items():
                    if u.shape!=(128,128) or u.dtype!=np.dtype("<u2"):
                        raise ValueError("Expected 128 square encoded field")
                    out[name][y-t:z-t,x-l:w-l]=u[y-i*128:z-i*128,x-j*128:w-j*128]
        return out
