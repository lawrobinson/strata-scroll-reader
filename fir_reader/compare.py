"""Recompute the 1.1 comparisons from the eight portable input packs."""
import json

import numpy as np

from . import align, metrics, replay, transfer
from .model import rarity


def workload(hist,percent):
    """Expected hits when ties at the boundary receive equal selection probability."""
    if type(percent)!=int or not 0<percent<=100:
        raise ValueError("Invalid review percentage")
    n=int(hist.sum())*percent//100
    if not n:
        return None
    total=hist.sum(0)
    c=total[::-1].cumsum()
    i=int(np.searchsorted(c,n))
    boundary=len(total)-1-i
    needed=n-int(c[i-1] if i else 0)
    fraction=needed/int(total[boundary])
    p=hist[0]
    hits=float(p[boundary+1:].sum()+fraction*p[boundary])
    return dict(pixels=n,score=boundary,fraction=fraction,expected_ink=hits,
                precision=hits/n,recall=hits/float(p.sum()))


def summarize(items, winding, tick, *, single=False):
    candidate = "corroborated" if winding else "supported"
    baseline = "sensitive" if winding else "original"
    names = replay.WIND if winding else replay.SURFACE
    if single:
        names = ("original","control","enhanced","detail","sensitive","protected")
    hist = {k: np.zeros((2,metrics.N),"i8") for k in (*names,candidate)}
    for _,s,y in items:
        if np.any(s[candidate]<s[baseline]):
            raise ValueError("Candidate demoted a baseline score")
        for key,h in hist.items():
            h += metrics.counts(s[key],y)
        tick()
    methods = {k:metrics.measure(h) for k,h in hist.items()}
    if any(r is None for r in methods.values()):
        raise ValueError("Both reference classes are required")
    for k,h in hist.items():
        methods[k]["top_percent"]={str(p):workload(h,p) for p in (1,5,10,20)}
    cutoff = methods[baseline]["whole"]["bin"]
    return dict(base=baseline,candidate=candidate,methods=methods,
                old_cut=metrics.apply(hist[candidate],cutoff)),hist


def cross(report, hist, calibration=None):
    """Use each donor's complete-group threshold without consulting the target labels."""
    a,b=hist
    for target,donor in ((a,b),(b,a)):
        dst=report[target]
        dst["donor"]=donor
        if calibration is not None:
            dst["shift"]=align.shift(calibration[donor],calibration[target])
        for k,r in dst["methods"].items():
            cutoff=report[donor]["methods"][k]["whole"]["bin"]
            h=hist[target][k]
            r["transfer"]=metrics.apply(h,cutoff)
            if calibration is not None:
                r["aligned"]=metrics.apply(h,align.adjust(cutoff,dst["shift"]))


def run(folder,tick):
    report = {}
    hist,calibration={},{}
    for tag in replay.TAGS:
        with replay.archive(folder,tag) as z:
            meta = json.loads(z.read("meta.json"))
            lut = rarity(meta["counts"]) if "counts" in meta else None
            def items():
                for i,(a,b,n) in enumerate(meta["tiles"]):
                    yield (a,b),*replay.unpack(z,i,n,lut)
            report[tag],h = summarize(items(),lut is not None,tick)
            if lut is not None:
                hist[tag]=h
                calibration[tag]=meta["counts"]
            del h
    cross(report,hist,calibration)
    hist.clear()
    for tag in ("500","814"):
        report[tag],hist[tag] = transfer.replay(folder,tag,tick,evaluate=lambda items:summarize(items,False,tick,single=True))
    cross(report,hist)
    return report
