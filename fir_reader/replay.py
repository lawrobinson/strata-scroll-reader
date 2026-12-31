"""Score supplied predictions first. Open the matching annotation tile only afterwards."""
import hashlib
import json
from zipfile import ZipFile
import numpy as np
from .model import ordinary,winding,rarity
from . import align
from .metrics import compare,cut,apply

TAGS=("nine","w00","ag896","ag405","w058","w060")
SURFACE=("original","reader_v3","reader_v4","average","control","enhanced","detail","sensitive")
WIND=("original","loo","average","joint","enhanced","detail","sensitive")


def unpack(z,i,n,lut):
    p=np.frombuffer(z.read(f"{i}.map"),"u1")
    if lut is None:
        x=p.reshape(3,256,256)
        s=ordinary(x)
        t=x[:,64:192,64:192]
        s.update(reader_v3=t[0].astype("u2")*256,reader_v4=t[2].astype("u2")*256,
                 average=(t.sum(0)*256//3).astype("u2"))
        y=np.frombuffer(z.read(f"{i}.truth"),"u1").reshape(128,128)
    else:
        x=p.reshape(10,1,n)
        s=winding(x,lut)
        for name,k in (("loo",6),("joint",1)):
            s[name]=np.where(x[4],x[k],x[0]).astype("u2")*256
        s["average"]=np.where(x[4],x[7:].sum(0)*256//3,x[0].astype("u2")*256).astype("u2")
        idx=np.frombuffer(z.read(f"{i}.idx"),"<u2")
        def place(v):
            a=np.zeros((128,128),v.dtype)
            a.ravel()[idx]=v.ravel()
            return a
        s={k:place(v) for k,v in s.items()}
        y=place(np.frombuffer(z.read(f"{i}.truth"),"u1"))
    if np.count_nonzero(y)!=n or np.any(y>2):
        raise ValueError("Missing annotation")
    return s,y


def archive(folder,tag):
    path=folder/(tag+".zip")
    digest=json.loads((folder/"inputs.json").read_bytes())[tag]
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError("Input hash mismatch")
    return ZipFile(path)


def score(folder,tag,tick):
    with archive(folder,tag) as z:
        ref=json.loads(z.read("meta.json"))
        wind="counts" in ref
        lut=rarity(ref["counts"]) if wind else None
        pair=("enhanced","sensitive") if wind else ("original","enhanced")
        names=WIND if wind else SURFACE
        calibration=np.zeros((2,16,2),"i8")
        def tiles():
            for i,(a,b,n) in enumerate(ref["tiles"]):
                s,y=unpack(z,i,n,lut)
                yield (a,b),s,y
        result,hist=compare(tiles,names,pair,tick)
        # Applied once, excluding sites with no registered comparison.
        for _,s,y in tiles():
            good=(s["registered"]>0) if wind else (y>0)
            score=s[pair[1]]//4096
            for j,agree in enumerate((s["agreement"]<192*256,s["agreement"]>=192*256)):
                for c in (0,1):
                    calibration[j,:,c]+=np.bincount(score[good&agree&(y==2-c)],minlength=16)
            tick()
        return result,hist,calibration


def reliability(train,test):
    # Beta(1,1) smoothing. Score conditioned on agreement vs score alone.
    out={}
    for name,a,b in (("score",train.sum(0),test.sum(0)),("score_and_agreement",train,test)):
        p=(a[...,0]+1)/(a.sum(-1)+2)
        brier=(((1-p)**2)*b[...,0]+p**2*b[...,1]).sum()/b.sum()
        out[name]=dict(brier=float(brier),probability=p.tolist(),
                       weighted_bin_error=float(abs(b[...,0]-b.sum(-1)*p).sum()/b.sum()))
    return out


def run(folder,tick=lambda:None):
    calibrations={}
    results={}
    cuts={}
    lattice={}
    for tag in TAGS:
        r,h,c=score(folder,tag,tick)
        calibrations[tag]=c
        results[tag]=r
        if tag in TAGS[-2:]:
            cuts[tag]=h
            with archive(folder,tag) as z:
                lattice[tag]=json.loads(z.read("meta.json"))["counts"]
        del h
        print(tag,r["ink"]+r["blank"],flush=True)
    for tag in TAGS:
        if tag in cuts:
            donor="w058" if tag=="w060" else "w060"
            shift=align.shift(lattice[donor],lattice[tag])
            results[tag]["shift"]=shift
            for i,name in enumerate(WIND):
                results[tag][name]["transfer"]=apply(cuts[tag][i],cut(cuts[donor][i]))
                level=align.adjust(cut(cuts[donor][i]),shift)
                results[tag][name]["aligned"]=apply(cuts[tag][i],level)
            train=calibrations[donor]
        else:
            others=TAGS[1:4] if tag=="nine" else ["nine"]
            donor="+".join(others)
            train=sum(calibrations[t] for t in others)
        results[tag]["reliability"]=dict(donor=donor,observations=calibrations[tag].tolist(),
                                      **reliability(train,calibrations[tag]))
    return results
