"""Inspect a window of a public ink prediction without converting a whole TIFF."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time

if __name__ == "__main__":
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"

import numpy as np

from . import __version__
from .continuity import inspect
from .grid import Grid, Reduced
from .kernels import encode
from .validation import check
from .viewer import field, page


def open_source(path):
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff"):
        from .tiled_tiff import TiledMap
        return TiledMap(path)
    if ext == ".npy":
        return nullcontext(np.load(path, mmap_mode="r", allow_pickle=False))
    if ext == ".zarr":
        import zarr
        return nullcontext(zarr.open_array(str(path),mode="r"))
    raise ValueError("Expected a .tif, .tiff, .npy or .zarr input")


def plane(source, factor=None, grids=None):
    check([source])
    if grids is not None:
        if factor is not None:
            raise ValueError("Choose registration or integer pooling")
        fine, coarse = (Grid(**grids[k]) for k in ("fine","coarse"))
        if any(a>8*b for a,b in zip(fine.shape,coarse.shape)):
            raise ValueError("Unsupported grid ratio")
        return Reduced(source, fine, coarse, rounded=False)
    if factor not in (1,2,4) or any(n%factor for n in source.shape):
        raise ValueError("Factor must exactly divide both raster dimensions")
    h,w = source.shape
    return Reduced(source, Grid(h,w,1.,1.), Grid(h,w,1.,1.,1/factor), rounded=True)


def window(src, origin, size, tick=lambda:None):
    """Output coordinates refer to the analysis grid. Read context beyond the crop."""
    y,x = origin
    h,w = src.shape
    if not (0<=y<h and 0<=x<w and 1<=size<=512):
        raise ValueError("Use an in-bounds origin and a side length from 1 to 512")
    dims = min(h-y,size), min(w-x,size)
    out = {}
    for i in range(0,dims[0],128):
        for j in range(0,dims[1],128):
            top,left = y+i-64,x+j-64
            t,l = max(0,top),max(0,left)
            a = src[t:min(h,top+256),l:min(w,left+256)]
            patch = np.zeros((256,256),"f4")
            patch[t-top:t-top+len(a),l-left:l-left+a.shape[1]] = a
            levels = encode(patch).astype("f4")/256
            for key,value in inspect(levels).items():
                if key not in out:
                    out[key] = np.empty(dims,"<u2")
                v = out[key][i:i+128,j:j+128]
                v[:] = value[:len(v),:v.shape[1]]
            tick()
    return out


def run(path,dst,origin,size,*,factor=None,grids=None,tick=lambda:None):
    if dst.resolve().is_relative_to(path.resolve()) or dst.exists():
        raise ValueError("Choose a new destination outside the input")
    with open_source(path) as src:
        grid = plane(src,factor,grids)
        out = window(grid,origin,size,tick)
        meta = dict(version=__version__,source=path.name,source_shape=src.shape,
                    grid_shape=grid.shape,origin_yx=origin,factor=factor,
                    grids=None if grids is None else {k:grids[k] for k in ("fine","coarse")},
                    shape=out["original"].shape,units="byte x 256",layers=list(out))
    record = field(path.name,"inspection",out,origin,exact=True)
    record.update(baseline="original",candidate="along",
                  reduction="Coordinates use the analysis grid. Read the input alongside both stroke views.")
    dst.mkdir()
    for k,a in out.items():
        np.save(dst/(k+".npy"),a,allow_pickle=False)
    page(dst/"index.html",[record])
    (dst/"complete.json").write_text(json.dumps(meta,indent=2)+"\n")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--factor",type=int,choices=(1,2,4),help="Integer reduction to about 9 microns per pixel")
    group.add_argument("--grids",type=Path,help="Matched fine and coarse mesh metadata JSON")
    p.add_argument("--origin",type=int,nargs=2,required=True,metavar=("Y","X"),help="Analysis grid, zero-based")
    p.add_argument("--size",type=int,default=512)
    p.add_argument("--cpu",type=float,default=.09,help="Fraction of one core")
    args = p.parse_args()
    if not 0<args.cpu<=1:
        p.error("Expected 0 < cpu <= 1")
    grids = None if args.grids is None else json.loads(args.grids.read_bytes())
    wall,cpu = time.monotonic(),time.process_time()
    def tick():
        delay = (time.process_time()-cpu)/args.cpu-(time.monotonic()-wall)
        if delay>0:
            time.sleep(delay)
    run(args.input,args.output,args.origin,args.size,factor=args.factor,grids=grids,tick=tick)
    print(args.output/"index.html")


if __name__=="__main__":
    main()
