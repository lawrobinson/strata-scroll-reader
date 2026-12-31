"""Two-stage local FPR calibration with independent reference labels on one fixed score map."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import time

if __name__=="__main__":
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        os.environ[key]="1"

import numpy as np
from . import risk
from .model import layers

PROTOCOL="strata-target-audit-1"


def array(path):
    if path.suffix==".npy":
        return np.load(path,mmap_mode="r",allow_pickle=False)
    if path.suffix==".zarr":
        import zarr
        return zarr.open_array(str(path),mode="r")
    raise ValueError("Expected a .npy or .zarr raster")


class Target:
    """Only score maps and an eligibility mask enter the draw."""
    def __init__(self,folder,layer,mask,tie):
        meta=json.loads((folder/"complete.json").read_bytes())
        self.shape=tuple(meta["shape"])
        self.mode=meta["mode"]
        self.layer=layer
        self.tie=tie
        if (layer not in layers(self.mode) or layer in ("registered","agreement")
                or layer not in meta["layers"] or meta["maximum"]!=risk.MAX):
            raise ValueError("Expected a prediction layer")
        if tie and layer!="supported":
            raise ValueError("The sensitive tie-breaker requires the supported layer")
        def read(k):
            a=array(folder/(k+"."+meta["format"]))
            if a.shape!=self.shape or a.dtype!=np.dtype("<u2") or len(a.shape)!=2:
                raise ValueError("Incorrect score grid")
            return a
        self.score=read(layer)
        self.second=read("sensitive") if tie else None
        self.mask=array(mask) if mask else None
        if self.mask is not None and (self.mask.shape!=self.shape or self.mask.dtype!=np.uint8):
            raise ValueError("Expected an aligned uint8 eligibility mask")

    def tiles(self,tick):
        for i in range(0,self.shape[0],128):
            for j in range(0,self.shape[1],128):
                sl=np.s_[i:i+128,j:j+128]
                a=self.score[sl]
                b=self.second[sl] if self.tie else None
                if np.any(a>risk.MAX) or (self.tie and np.any(b>risk.MAX)):
                    raise ValueError("Invalid score")
                if self.mask is None:
                    keep=np.ones_like(a,dtype=bool)
                else:
                    m=self.mask[sl]
                    if np.any(m>1):
                        raise ValueError("Use only 0 and 1 in eligibility mask")
                    keep=m>0
                yield i,j,a,b,keep
                tick()


def fingerprint(target,tick,*,consume=None):
    h=hashlib.sha256()
    h.update(json.dumps([target.shape,target.layer,target.mode,target.tie]).encode())
    counts=np.zeros(risk.MAX+1,"i8")
    for i,j,a,b,keep in target.tiles(tick):
        h.update(a.tobytes())
        h.update(keep.tobytes())
        if b is not None:
            h.update(b.tobytes())
        if consume is None:
            np.add.at(counts,a[keep],1)
        else:
            consume(i,j,a,b,keep)
    return h.hexdigest(),counts


def draw(target,seed,tick,*,family=1):
    if type(family)!=int or not 1<=family<=100:
        raise ValueError("Specify the total number of planned audits from 1 to 100")
    digest,h=fingerprint(target,tick)
    floor,count,n=risk.band(h)
    rng=np.random.default_rng(seed)
    indices=[np.sort(rng.integers(n,size=risk.PILOT)),np.sort(rng.integers(count,size=risk.TAIL))]
    collected=[[],[]]
    starts=[0,0]
    def extract(i,j,a,b,keep):
        for k,valid in enumerate((keep,keep&(a>=floor))):
            lo=starts[k]
            hi=lo+int(np.count_nonzero(valid))
            starts[k]=hi
            p,q=np.searchsorted(indices[k],[lo,hi])
            if p==q:
                continue
            y,x=np.nonzero(valid)
            for u in indices[k][p:q]-lo:
                r,c=int(y[u]),int(x[u])
                collected[k].append((i+r,j+c,int(a[r,c]),int(b[r,c]) if b is not None else 0))
    if fingerprint(target,tick,consume=extract)[0]!=digest or starts!=[n,count]:
        raise ValueError("Target changed during sampling")
    meta=dict(protocol=PROTOCOL,mode=target.mode,shape=list(target.shape),layer=target.layer,
              use_sensitive_ties=target.tie,masked=target.mask is not None,seed=seed,
              target_sha256=digest,band=[floor,count,n],draws=[risk.PILOT,risk.TAIL],family=family)
    return meta,collected[0]+collected[1]


def plan(target,directory,tick,*,family=1):
    if directory.exists():
        raise FileExistsError(directory)
    meta,rows=draw(target,secrets.randbits(128),tick,family=family)
    directory.mkdir()
    # Sort and deduplicate for annotation. Stage, score, ordering and multiplicity stay hidden.
    with (directory/"points.tsv").open("x") as f:
        f.write("y\tx\treference\n")
        for y,x in sorted({r[:2] for r in rows}):
            f.write(f"{y}\t{x}\t\n")
    with (directory/"plan.json").open("x") as f:
        json.dump(meta,f,indent=2)
    return meta


def labels_for(directory,reference,coordinates,shape,tick):
    found={}
    if reference is None:
        with (directory/"points.tsv").open() as f:
            if f.readline().rstrip()!="y\tx\treference":
                raise ValueError("Unexpected reference header")
            for line in f:
                y,x,label=line.rstrip("\r\n").split("\t")
                pt=(int(y),int(x))
                if pt in found or label not in ("ink","blank"):
                    raise ValueError("Each point needs one independent ink or blank label")
                found[pt]=1 if label=="blank" else 2
    else:
        ref=array(reference)
        if ref.shape!=shape or ref.dtype!=np.uint8:
            raise ValueError("Expected an aligned uint8 reference raster")
        for y,x in sorted(coordinates):
            found[y,x]=int(ref[y,x])
            if len(found)%32==0:
                tick()
    if set(found)!=coordinates or not set(found.values())<={1,2}:
        raise ValueError("Missing, unknown or unexpected reference labels")
    return found


def fit(target,directory,reference,tick):
    meta=json.loads((directory/"plan.json").read_bytes())
    actual,rows=draw(target,meta["seed"],tick,family=meta["family"])
    if meta!=actual:
        raise ValueError("Wrong map, layer, mask, protocol or draw")
    labels=labels_for(directory,reference,{r[:2] for r in rows},target.shape,tick)
    y=np.array([labels[r[:2]] for r in rows])
    s=np.array(rows[risk.PILOT:],dtype="i8")
    args=(meta["band"],y[:risk.PILOT],s[:,2],y[risk.PILOT:])
    decision=(risk.ordered(*args,s[:,3],family=meta["family"]) if target.tie
              else risk.infer(*args,family=meta["family"]))
    return dict(**decision,plan=meta,unique_labels=len(labels),
                scope="This fixed eligible population only, conditional on independent and correct reference labels.")


def write_calls(target,result,path,tick):
    """Only create a call raster after calibration. Never silently replace a failed audit."""
    if result["status"]!="calibrated":
        raise ValueError("Abstention, no automatic calls")
    if path.suffix!=".npy":
        raise ValueError("Use a new .npy calls file")
    size=np.prod(target.shape,dtype="i8")
    from io import BytesIO
    header=BytesIO()
    np.lib.format.write_array_header_1_0(header,dict(descr="|u1",fortran_order=False,shape=target.shape))
    with path.open("xb") as f:
        # No valid NPY header until we verify every source byte against the plan.
        start=header.tell()
        f.truncate(start+int(size))
        def emit(i,j,a,b,keep):
            c=result["cutoff"]
            chosen=a>=c
            if target.tie:
                chosen &= (a>c)|(b>=result["secondary_min"])
            for r,row in enumerate(chosen&keep):
                f.seek(start+(i+r)*target.shape[1]+j)
                f.write((row.astype("u1")*255).tobytes())
        if fingerprint(target,tick,consume=emit)[0]!=result["plan"]["target_sha256"]:
            raise ValueError("Target changed during export, discard incomplete output")
        f.seek(0)
        f.write(header.getvalue())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="action",required=True)
    for action in ("plan","fit"):
        parser=commands.add_parser(action)
        parser.add_argument("result",type=Path)
        parser.add_argument("directory",type=Path)
        parser.add_argument("--mask",type=Path)
        if action=="plan":
            parser.add_argument("--layer",required=True)
            parser.add_argument("--sensitive-ties",action="store_true")
            parser.add_argument("--family",type=int,default=1,help="Number of planned layer or region audits")
        else:
            parser.add_argument("report",type=Path)
            parser.add_argument("--reference",type=Path,help="Aligned independent uint8 labels, 1 blank and 2 ink")
            parser.add_argument("--calls",type=Path)
    args=p.parse_args()
    wall,cpu=time.monotonic(),time.process_time()
    def tick():
        time.sleep(max(0.,10*(time.process_time()-cpu)-(time.monotonic()-wall)))
    if args.action=="plan":
        t=Target(args.result,args.layer,args.mask,args.sensitive_ties)
        plan(t,args.directory,tick,family=args.family)
        print("Use independent reference labels for the coordinates in",args.directory/"points.tsv")
        return
    if args.report.exists() or (args.calls and (args.calls.exists() or args.calls.resolve()==args.report.resolve())):
        p.error("Choose separate, unused output paths")
    meta=json.loads((args.directory/"plan.json").read_bytes())
    t=Target(args.result,meta["layer"],args.mask,meta["use_sensitive_ties"])
    result=fit(t,args.directory,args.reference,tick)
    if args.calls and result["status"]=="calibrated":
        write_calls(t,result,args.calls,tick)
    with args.report.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(result["status"],args.report)


if __name__=="__main__":
    main()
