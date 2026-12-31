"""Repeat the six-layer assessment from local 1.4 input packs without network access."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryFile
import time
from zipfile import ZipFile

if __name__=="__main__":
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
              "MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[k]="1"

import numpy as np
from fir_reader.continuity import inspect
from fir_reader.metrics import counts,measure,N
from fir_reader.compare import workload
from fir_reader.stroke_replay import TAGS
from .rule import preserve
from .runs import Spans

EVIDENCE=Path(__file__).resolve().parent/"evidence"
KEYS=("original","diffuse","sensitive","along","continuity","preserve")


class Edges:
    """Cache only the 17-pixel strips needed to count short spans across seams."""
    def __init__(self,fp,shape,keys):
        self.fp=fp
        self.shape=shape
        self.keys=keys
        self.index={}

    def add(self,i,j,y,scores):
        if not y.any():
            return
        self.shape.add(y,scores)
        for axis in (0,1):
            for side in (0,1):
                sl=[slice(None),slice(None)]
                sl[axis]=slice(-17,None) if side else slice(0,17)
                edge=tuple(sl)
                self.index[i,j,axis,side]=(self.fp.tell(),y[edge].shape)
                self.fp.write(y[edge].tobytes())
                for k in self.keys:
                    self.fp.write(scores[k][edge].tobytes())

    def get(self,record):
        start,hw=record
        self.fp.seek(start)
        n=hw[0]*hw[1]
        out={"truth":np.frombuffer(self.fp.read(n),"u1").reshape(hw)}
        for key in self.keys:
            out[key]=np.frombuffer(self.fp.read(2*n),"<u2").reshape(hw)
        return out

    def finish(self,tick):
        for (i,j,axis,side),position in self.index.items():
            if side:
                second=self.index.get((i+int(axis==0),j+int(axis==1),axis,0))
                if second:
                    self.shape.join(self.get(position),self.get(second),axis)
                    tick()
        return self.shape.result()


def replay(folder,tag,tick=lambda:None,*,temp=None):
    if tag not in TAGS:
        raise ValueError("Unknown view")
    source=json.loads((folder/(tag+"-check.json")).read_bytes())
    path=folder/(tag+".zip")
    h=hashlib.sha256()
    with path.open("rb") as f:
        while block:=f.read(524288):
            h.update(block)
            tick()
    if h.hexdigest()!=source["input"]["sha256"]:
        raise ValueError("Wrong input digest")
    refs=source["scores"]
    refs["preserve"]=json.loads((EVIDENCE/(tag+"-screen.json")).read_bytes())["preserve"]
    diag=json.loads((EVIDENCE/(tag+"-audit.json")).read_bytes())
    expected={**diag["spans"],**json.loads((EVIDENCE/(tag+"-baselines.json")).read_bytes())}
    hist={k:np.zeros((2,N),"i8") for k in KEYS}
    shape=Spans({k:refs[k]["area"]["20"] for k in KEYS})
    with ZipFile(path) as z,TemporaryFile(dir=temp) as fp:
        edges=Edges(fp,shape,KEYS)
        info=json.loads(z.read("index.json"))
        if info["tag"]!=tag or len(info["tiles"])!=source["input"]["tiles"]:
            raise ValueError("Wrong manifest")
        seen=set()
        for t,(i,j,height,width) in enumerate(info["tiles"]):
            if (i,j) in seen or not (0<height<=128 and 0<width<=128):
                raise ValueError("Invalid tile")
            seen.add((i,j))
            a=np.frombuffer(z.read(f"{t}.input"),"<u2").reshape(256,256)
            layers=inspect(a.astype("f4")/256)
            layers["preserve"]=preserve(layers["original"],layers["along"])
            values={k:layers[k][:height,:width] for k in KEYS}
            truth=np.frombuffer(z.read(f"{t}.truth"),"u1").reshape(height,width)
            for k,v in values.items():
                hist[k]+=counts(v,truth)
            edges.add(i,j,truth,values)
            tick()
        spans=edges.finish(tick)
    results={}
    for k in KEYS:
        entry=measure(hist[k])
        ref=refs[k]
        if (entry is None or list(hist[k].sum(1))!=[ref["ink"],ref["blank"]] or
            abs(entry["auc"]-ref["auc"])>1e-12 or
            abs(entry["r005"]-ref["curve"]["0.005"]["recall"])>1e-12 or
            any(workload(hist[k],p)!=ref["area"][str(p)] for p in (1,5,10,20))):
            raise ValueError("Score mismatch "+tag+" "+k)
        for metric,value in spans[k].items():
            prior=expected[k][metric]
            if value!=prior and (value is None or prior is None or not math.isclose(value,prior,abs_tol=1e-9)):
                raise ValueError("Span mismatch "+tag+" "+k+" "+metric)
        results[k]=entry
        tick()
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--tag",choices=TAGS)
    p.add_argument("--temp",type=Path,help="Existing directory for temporary seam data")
    p.add_argument("--cpu",type=float,default=.09)
    args=p.parse_args()
    if not 0<args.cpu<=1:
        p.error("Expected 0 < cpu <= 1")
    wall,cpu=time.monotonic(),time.process_time()
    def tick():
        delay=(time.process_time()-cpu)/args.cpu-(time.monotonic()-wall)
        if delay>0:
            time.sleep(delay)
    for tag in ((args.tag,) if args.tag else TAGS):
        results=replay(args.folder,tag,tick,temp=args.temp)
        print(tag,"verified all layers and spans",flush=True)
        for name,s in results.items():
            print(f'  {name:12} AUROC {s["auc"]:.5f}   strict recall {s["r005"]:.2%}')


if __name__=="__main__":
    main()
