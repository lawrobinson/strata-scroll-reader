"""Bound the effect of neighbourhoods on a score. Works on any 1.4 inspection output."""
import argparse
import json
from pathlib import Path

import numpy as np

from fir_reader.continuity import inspect


def preserve(original,along):
    """Move a score at most four byte levels, in 1/256-level fixed point."""
    if (original.dtype!=np.dtype("<u2") or along.dtype!=original.dtype or
            original.ndim!=2 or original.shape!=along.shape or not original.size or
            max(original.max(),along.max())>65280):
        raise ValueError("Use aligned nonempty uint16 score arrays in [0,65280]")
    delta=along.astype("i4")-original
    return (original.astype("i4")+np.clip(delta,-1024,1024)).astype("<u2")


def panel(patch):
    s=inspect(patch)
    return dict(original=s["original"],along=s["along"],continuity=s["continuity"],
                preserve=preserve(s["original"],s["along"]))


def convert(folder,output):
    meta=json.loads((folder/"complete.json").read_bytes())
    if meta.get("units")!="byte x 256" or output.suffix!=".npy":
        raise ValueError("Use a Strata inspection and choose a .npy destination")
    a,b=[np.load(folder/(k+".npy"),mmap_mode="r",allow_pickle=False) for k in ("original","along")]
    if list(a.shape)!=meta["shape"] or max(a.shape)>512:
        raise ValueError("Use a matching inspection window")
    result=preserve(a,b)
    with output.open("xb") as f:
        np.save(f,result,allow_pickle=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inspection",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    convert(args.inspection,args.output)
