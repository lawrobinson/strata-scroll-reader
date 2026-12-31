"""Find new above-threshold sites under an explicit limit on review work."""
import heapq
import json
from pathlib import Path

import numpy as np
from .model import MAX


def select(before, after, cutoff, limit, tick=lambda:None):
    """Rank newly admitted pixels by score, then global row and column."""
    if type(cutoff) is not int or not 0 <= cutoff <= MAX+1:
        raise ValueError("Cutoff must be an inclusive integer in 0..65281")
    if type(limit) is not int or not 1 <= limit <= 10000:
        raise ValueError("Review limit must be in 1..10000")
    if (before.shape != after.shape or len(before.shape)!=2 or min(before.shape)<1
            or any(a.dtype != np.dtype("<u2") for a in (before,after))):
        raise ValueError("Expected aligned output arrays")
    retained = added = 0
    top = []
    h,w = before.shape
    for y in range(0,h,128):
        for x in range(0,w,128):
            sl = np.s_[y:y+128,x:x+128]
            a,b = before[sl],after[sl]
            if np.any(b<a) or np.any(b>MAX):
                raise ValueError("Inconsistent score pair")
            retained += int(np.count_nonzero(a>=cutoff))
            i,j = np.nonzero((a<cutoff)&(b>=cutoff))
            added += len(i)
            if len(i):
                # Stable order retains row-major ties, including at a tile boundary.
                order = np.argsort(-b[i,j].astype("i4"),kind="stable")[:limit]
                for q in order:
                    r,c = int(i[q]),int(j[q])
                    item = (int(b[r,c]),-y-r,-x-c,int(a[r,c]))
                    if len(top)<limit:
                        heapq.heappush(top,item)
                    elif item>top[0]:
                        heapq.heapreplace(top,item)
                    else:
                        break
            tick()
    return dict(cutoff=cutoff,limit=limit,existing=retained,additional=added,
                coordinates="zero-based row y and column x in the input arrays",
                points=[dict(y=-i,x=-j,baseline=v,score=u) for u,i,j,v in sorted(top,reverse=True)])


def run(folder, cutoff, limit, tick=lambda:None):
    folder = Path(folder)
    meta = json.loads((folder/"complete.json").read_bytes())
    mode = meta["mode"]
    if mode=="winding":
        base,new = "sensitive","corroborated"
    elif mode in ("single","surface"):
        base,new = "original","supported"
    else:
        raise ValueError("Unknown input mode")
    if meta["maximum"]!=MAX or not {base,new} <= set(meta["layers"]):
        raise ValueError("Use a complete Strata 1.1 result")
    def read(name):
        if meta["format"]=="npy":
            return np.load(folder/(name+".npy"),mmap_mode="r",allow_pickle=False)
        if meta["format"]=="zarr":
            import zarr
            return zarr.open_array(str(folder/(name+".zarr")),mode="r")
        raise ValueError("Unknown array format")
    a,b = read(base),read(new)
    if list(a.shape)!=meta["shape"]:
        raise ValueError("Array shape differs from completion marker")
    return dict(mode=mode,baseline=base,candidate=new,maximum=MAX,shape=meta["shape"],
                **select(a,b,cutoff,limit,tick))
