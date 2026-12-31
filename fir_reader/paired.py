"""Portable paired evaluation. Open annotation tiles only after computing the score maps."""
import hashlib
import json
from zipfile import ZipFile

import numpy as np

from .composite import panel
from .metrics import counts,measure,N
from .compare import workload
from .replay import archive

TAGS=("nine","w00","ag896","ag405")


def patches(folder,tag,tick):
    if tag not in TAGS:
        raise ValueError("Unknown paired view")
    path=folder/(tag+"-registered.zip")
    pin=json.loads((folder/"registered.json").read_bytes())[tag]
    h=hashlib.sha256()
    with path.open("rb") as f:
        while chunk:=f.read(524288):
            h.update(chunk)
            tick()
    if h.hexdigest()!=pin:
        raise ValueError("Registered map checksum mismatch")
    with archive(folder,tag) as base,ZipFile(path) as fine:
        tiles=json.loads(base.read("meta.json"))["tiles"]
        info=json.loads(fine.read("meta.json"))
        if info["tag"]!=tag or info["tiles"]!=[a[:2] for a in tiles]:
            raise ValueError("Mismatched grid positions")
        for k,(i,j,n) in enumerate(tiles):
            low=np.frombuffer(base.read(f"{k}.map"),"u1").reshape(3,256,256)
            high=np.frombuffer(fine.read(f"{k}.fine"),"<u2").reshape(256,256)
            out=panel(low,high)
            out["plain"]=np.frombuffer(fine.read(f"{k}.plain"),"<u2").reshape(128,128)
            truth=np.frombuffer(base.read(f"{k}.truth"),"u1").reshape(128,128)
            if np.count_nonzero(truth)!=n or np.any(truth>2):
                raise ValueError("Bad annotation")
            yield i,j,out,truth
            tick()


def score(folder,tag,tick):
    hist={}
    for i,j,maps,y in patches(folder,tag,tick):
        for name,s in maps.items():
            if name not in hist:
                hist[name]=np.zeros((2,N),"i8")
            hist[name]+=counts(s,y)
    result={}
    for name,h in hist.items():
        m=measure(h)
        if m is None:
            raise ValueError("Missing class")
        m["area"]={str(p):workload(h,p) for p in (1,5,10,20)}
        result[name]=m
        tick()
    return dict(ink=int(h[0].sum()),blank=int(h[1].sum()),methods=result)


def run(folder,tick):
    return {tag:score(folder,tag,tick) for tag in TAGS}
