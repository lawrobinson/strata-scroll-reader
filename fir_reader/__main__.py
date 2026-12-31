"""FIR Scroll Reader CLI."""
import argparse
import json
import os
from pathlib import Path
import time

for k in ("OMP","VECLIB_MAXIMUM","OPENBLAS","MKL","BLIS","NUMEXPR"):
    os.environ[k+"_NUM_THREADS" if k!="VECLIB_MAXIMUM" else k+"_THREADS"]="1"

import numpy as np
from .model import apply, INPUTS, layers, MAX
from . import __version__
from .validation import check


def predict(mode,src,dst,fmt,tick=lambda:None,*,origin=(0,0)):
    if fmt not in ("npy","zarr"):
        raise ValueError("Use npy or zarr")
    if fmt=="zarr":
        import zarr
        def load(k):
            return zarr.open_array(str(src/(k+".zarr")),mode="r")
        def create(k):
            return zarr.open_array(str(dst/(k+".zarr")),mode="w-",shape=shape,dtype="<u2",chunks=(128,128))
    else:
        def load(k):
            return np.load(src/(k+".npy"),mmap_mode="r",allow_pickle=False)
        def create(k):
            return np.lib.format.open_memmap(dst/(k+".npy"),mode="w+",shape=shape,dtype="<u2")
    arr=[load(k) for k in INPUTS[mode]]
    check(arr)
    shape=arr[0].shape
    if len(origin)!=2 or not all(0<=i<n for i,n in zip(origin,shape)):
        raise ValueError("Preview origin outside input")
    names=list(layers(mode))
    if dst.resolve().is_relative_to(src.resolve()):
        raise ValueError("Give the output a directory outside the input")
    dst.mkdir()
    out={k:create(k) for k in names}
    sampling={}
    hist=apply(mode,arr,out,tick,metadata=sampling)
    for v in out.values():
        if hasattr(v,"flush"):
            v.flush()
    meta=dict(version=__version__,mode=mode,shape=shape,layers=names,maximum=MAX,format=fmt,
              **sampling,
              histograms=hist.tolist() if hist is not None else None)
    if mode=="context":
        from .context import weights
        meta["trained_on"]=weights()["full"]["training"]
    (dst/"complete.json").write_text(json.dumps(meta,indent=2)+"\n")
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="task",required=True)
    reports = ("replay","compare","shortlist","paired")
    for task in ("predict","combine","demo",*reports):
        s=sub.add_parser(task)
        if task=="predict":
            s.add_argument("mode",choices=list(INPUTS))
        if task=="combine":
            s.add_argument("--native",action="store_true",help="Output the fine prediction grid")
        if task in ("predict","combine"):
            s.add_argument("--origin",type=int,nargs=2,default=(0,0),metavar=("Y","X"))
        if task!="demo":
            s.add_argument("input",type=Path)
        s.add_argument("output",type=Path)
        if task=="shortlist":
            s.add_argument("--cutoff",required=True,type=int,help="Inclusive native score, 0..65281")
            s.add_argument("--limit",type=int,default=100,help="Maximum additional pixels to inspect")
        if task not in reports:
            s.add_argument("--zarr",action="store_true")
        s.add_argument("--cpu",type=float,default=.1,help="Fraction of one core, default 0.1")
    args=p.parse_args()
    if not 0<args.cpu<=1:
        p.error("Expected 0 < cpu <= 1")
    wall,cpu=time.monotonic(),time.process_time()
    def tick():
        wait=(time.process_time()-cpu)/args.cpu-(time.monotonic()-wall)
        if wait>0:
            time.sleep(wait)
    dst=args.output
    if args.task in reports:
        if dst.exists():
            p.error("Choose a new report file")
        if args.task=="shortlist":
            from .shortlist import run
            r=run(args.input,args.cutoff,args.limit,tick)
        else:
            if args.task=="paired":
                from .paired import run
            elif args.task=="compare":
                from .compare import run
            else:
                from .replay import run
            r=run(args.input,tick)
        with dst.open("x") as f:
            f.write(json.dumps(r,indent=2)+"\n")
        return
    from .viewer import page,field
    if args.task=="combine":
        from .composite import predict as combine
        out=combine(args.input,dst,"zarr" if args.zarr else "npy",tick,
                    native=args.native,origin=args.origin)
        i,j=args.origin
        crop={k:v[i:i+512,j:j+512] for k,v in out.items()}
        title="Matched renders · "+("fine" if args.native else "coarse")+" grid"
        record=field(title,"fusion",crop,(i,j),exact=True)
        record["candidate"]="fused"
        record["baseline"]="original"
        page(dst/"index.html",[record])
        print(dst/"index.html")
        return
    if args.task=="demo":
        dst.mkdir()
        src=dst/"maps"
        src.mkdir()
        from .synthetic import demo_maps
        data=demo_maps()
        for k,v in zip(INPUTS["surface"],data,strict=True):
            if args.zarr:
                import zarr
                array=zarr.open_array(str(src/(k+".zarr")),mode="w-",shape=v.shape,
                                      dtype=v.dtype,chunks=(128,128))
                array[:]=v
                tick()
            else:
                np.save(src/(k+".npy"),v,allow_pickle=False)
        dst=dst/"result"
        mode="surface"
        i=j=64
        size=384
    else:
        src=args.input
        mode=args.mode
        i,j=args.origin
        size=512
    if min(i,j)<0:
        p.error("Origin must be nonnegative")
    out=predict(mode,src,dst,"zarr" if args.zarr else "npy",tick,origin=(i,j))
    crop={k:v[i:i+size,j:j+size] for k,v in out.items()}
    name="Synthetic control · no scroll data" if args.task=="demo" else "Custom · "+mode
    origin=(i,j)
    record=field(name,mode,crop,origin,exact=True)
    if mode=="context":
        record.update(baseline="original",candidate="pooled",
                      reduction="Experimental. Trained on 9B, 841, 500P2 and 814. Scores are ranks, not probabilities.")
    page(dst/"index.html",[record])
    print(dst/"index.html")


if __name__=="__main__":
    main()
