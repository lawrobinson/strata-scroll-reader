"""Deterministic engineering checks, never saved as reader judgments."""
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fir_reader.metrics import N
from fir_reader.compare import workload
from .rule import panel,preserve,convert
from .runs import Spans,probability



def numeric(tick):
    for n in range(1,8):
        for r in range(n+1):
            draws=list(combinations(range(n),r))
            for k in range(1,n+1):
                for keep in (True,False):
                    p=sum(all((i in d)==keep for i in range(k)) for d in draws)/len(draws)
                    assert abs(probability(np.ones(k),1,n,r,keep)-p)<1e-12
    a=np.array([[0,25,1025,65280,6550]],"u2")
    b=np.array([[65280,12,0,0,6550]],"u2")
    assert preserve(a,b).tolist()==[[1024,12,1,64256,6550]]
    rng=np.random.default_rng(2398)
    patch=rng.integers(0,N,(256,256)).astype("f4")/256
    p=panel(patch)
    np.testing.assert_array_equal(p["preserve"], np.clip(p["along"].astype("i4") - p["original"], -1024, 1024) + p["original"])
    assert np.max(np.abs(p["preserve"].astype("i4")-p["original"]))<=1024
    with TemporaryDirectory() as d:
        root=Path(d)
        (root/"complete.json").write_text(json.dumps(dict(units="byte x 256",shape=[128,128])))
        for k in ("original","along"):
            np.save(root/(k+".npy"),p[k],allow_pickle=False)
        convert(root,root/"bounded.npy")
        np.testing.assert_array_equal(np.load(root/"bounded.npy",allow_pickle=False),p["preserve"])
        try:
            convert(root,root/"bounded.npy")
        except FileExistsError:
            pass
        else:
            raise AssertionError("Overwrote a result")
    tick()
    # A high midpoint without two visible flanks must not count as a bridge.
    y=np.array([[2,1,1,1,2,0,2,1,1,2]],"u1")
    v=np.array([[9,1,9,1,1,0,9,9,9,9]],"u2")
    q=dict(pixels=6,score=9,fraction=1)
    shape=Spans(dict(layer=q))
    shape.add(y,dict(layer=v))
    res=shape.result()["layer"]
    assert res["gaps"]==2 and res["mid_error"]==1 and res["bridged"]==1
    for axis in (0,1):
        y=rng.integers(0,3,(150,155),dtype="u1")
        s=rng.integers(0,9,y.shape,dtype="u2")
        valid=y>0
        h=np.stack([np.bincount(s[y==k],minlength=N) for k in (2,1)])
        q=dict(layer=workload(h,20))
        ref,test=Spans(q),Spans(q)
        ref.add(y,dict(layer=s))
        cells=[]
        for v,t in zip(np.split(s,[128],axis),np.split(y,[128],axis)):
            test.add(t,dict(layer=v))
            cells.append(dict(truth=t,layer=v))
        test.join(*cells,axis)
        for k,v in ref.result()["layer"].items():
            assert abs(test.result()["layer"][k]-v)<1e-9,k
        tick()
    print("Quota ties, full spans, partial tiles, both seam directions, bounded scores and new-map conversion passed")


if __name__ == "__main__":
    numeric(lambda: None)
