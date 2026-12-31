"""Replay all seven fixed single-map comparisons with NumPy and a local input directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

if __name__ == "__main__":
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"

import numpy as np
from .compare import workload
from .continuity import inspect
from .metrics import counts,measure,N

TAGS=("ag896","ag405","w00","nine","814","500","ir")


def selected(arr,quota):
    return (arr>quota["score"])+quota["fraction"]*(arr==quota["score"])


def changes(shared,base,layer):
    """Match the viewer. Match partial ties by their common mass, then account for residuals."""
    total,hits=shared
    def part(n,m):
        return dict(pixels=float(n),ink=float(m),precision=float(m/n) if n>1e-8 else None)
    return dict(kept=part(total,hits),
                leaving=part(base["pixels"]-total,base["expected_ink"]-hits),
                entering=part(layer["pixels"]-total,layer["expected_ink"]-hits))


def replay(folder, tag, tick=lambda:None):
    if tag not in TAGS:
        raise ValueError("Unknown input")
    record=json.loads((folder/(tag+"-check.json")).read_bytes())
    path=folder/(tag+".zip")
    h=hashlib.sha256()
    with path.open("rb") as f:
        while chunk:=f.read(524288):
            h.update(chunk)
            tick()
    if h.hexdigest()!=record["input"]["sha256"]:
        raise ValueError("Wrong input pack")
    layers=record["scores"]
    hist={k:np.zeros((2,N),"i8") for k in layers}
    shared={k:{p:np.zeros(2,"f8") for p in ("5","20")} for k in ("along","continuity","checked")}
    with ZipFile(path) as z:
        info=json.loads(z.read("index.json"))
        if info["tag"]!=tag or len(info["tiles"])!=record["input"]["tiles"]:
            raise ValueError("Wrong tile manifest")
        seen=set()
        for k,(y,x,height,width) in enumerate(info["tiles"]):
            if (y,x) in seen or not (0<height<=128 and 0<width<=128):
                raise ValueError("Invalid tile position or shape")
            seen.add((y,x))
            patch=np.frombuffer(z.read(f"{k}.input"),"<u2").reshape(256,256)
            out=inspect(patch.astype("f4")/256)
            labels=np.frombuffer(z.read(f"{k}.truth"),"u1").reshape(height,width)
            if out.keys()!=hist.keys():
                raise ValueError("Layer mismatch")
            for key,values in out.items():
                hist[key]+=counts(values[:height,:width],labels)
            # These diagnostics use the known whole-mask quotas only after scoring.
            valid=labels>0
            ink=labels[valid]==2
            for p in ("5","20"):
                def weights(key):
                    return selected(out[key][:height,:width][valid],layers[key]["area"][p])
                anchor=weights("original")
                for name,stats in shared.items():
                    overlap=np.minimum(anchor,weights(name))
                    stats[p]+=(overlap.sum(),overlap[ink].sum())
            tick()
    result={}
    for k,arr in hist.items():
        stats=measure(arr)
        ref=layers[k]
        if stats is None or (
                list(arr.sum(1))!=[ref["ink"],ref["blank"]] or
                abs(stats["auc"]-ref["auc"])>1e-12 or
                abs(stats["r005"]-ref["curve"]["0.005"]["recall"])>1e-12):
            raise ValueError("Check failed for "+tag+" "+k)
        stats["area"]={str(p):workload(arr,p) for p in (1,5,10,20)}
        if stats["area"]!=ref["area"]:
            raise ValueError("Review area mismatch for "+tag+" "+k)
        if k in shared:
            stats["changes"]={p:changes(s,layers["original"]["area"][p],stats["area"][p])
                              for p,s in shared[k].items()}
        result[k]=stats
        tick()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--tag",choices=TAGS)
    p.add_argument("--changes",action="store_true",help="Print agreement and exchanged area diagnostics")
    p.add_argument("--cpu",type=float,default=.09,help="Fraction of one core")
    args=p.parse_args()
    if not 0<args.cpu<=1:
        p.error("Expected 0 < cpu <= 1")
    wall,cpu=time.monotonic(),time.process_time()
    def tick():
        delay=(time.process_time()-cpu)/args.cpu-(time.monotonic()-wall)
        if delay>0:
            time.sleep(delay)
    for tag in ((args.tag,) if args.tag else TAGS):
        result=replay(args.folder,tag,tick)
        print(tag,"AUROC / recall at 0.5% blank FPR")
        for name,v in result.items():
            print(f'  {name:12} {v["auc"]:.5f} / {v["r005"]:.2%}', flush=True)
            if args.changes and "changes" in v:
                print(json.dumps(v["changes"],indent=2,allow_nan=False))


if __name__=="__main__":
    main()
