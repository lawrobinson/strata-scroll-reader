"""Standalone replay of the fixed additional test, starting after 4× reduction."""
from zipfile import ZipFile
import argparse
import json
from pathlib import Path
import hashlib
import time
from .model import ordinary
from .metrics import compare
import numpy as np


def replay(folder,key,tick,*,evaluate=None):
    path=folder/(key+".zip")
    expected=json.loads((folder/"transfer.json").read_bytes())[key]
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
            raise ValueError("Damaged transfer input")
    with ZipFile(path) as z:
        rows=json.loads(z.read("index.json"))
        def items():
            for i,ij in enumerate(rows):
                v=np.frombuffer(z.read(f"{i}.map"),"u1").reshape(1,256,256)
                s=ordinary(v)
                y=np.frombuffer(z.read(f"{i}.truth"),"u1").reshape(128,128)
                yield tuple(ij),s,y
        if evaluate is not None:
            return evaluate(items())
        return compare(items,["original","control","enhanced","detail","sensitive"],
                       ["original","enhanced"],tick)[0]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    start=time.monotonic()
    mark=time.process_time()
    def pace():
        time.sleep(max(0,(time.process_time()-mark)*10-(time.monotonic()-start)))
    result={k:replay(args.folder,k,pace) for k in ("500","814")}
    with args.output.open("x") as f:
        f.write(json.dumps(result,indent=2)+"\n")
