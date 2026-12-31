"""Generate an offline comparison from one pinned public prediction or its local copy."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.parse import quote
from urllib.request import urlopen

for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
          "MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"

from fir_reader.inspect_map import run
from fir_review.rule import preserve

HERE=Path(__file__).resolve().parent
EXAMPLES=json.loads((HERE/"sources"/"examples.json").read_text())
BASE="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def get(item,path):
    url=BASE+quote(item["key"],safe="/")
    size=item["bytes"]
    if not 0<size<52_000_000:
        raise ValueError("Unexpected source size")
    with urlopen(url,timeout=35) as f,path.open("xb") as out:
        if not f.geturl().startswith(BASE):
            raise ValueError("Unexpected host")
        while chunk:=f.read(256*1024):
            if out.tell()+len(chunk)>size:
                raise ValueError("Oversized response")
            out.write(chunk)
        if out.tell()!=size:
            raise ValueError("Incomplete response")


def example(tag,source,folder,tick):
    item=EXAMPLES[tag]
    if source.stat().st_size!=item["bytes"] or digest(source)!=item["sha256"]:
        raise ValueError("The TIFF does not match the recorded source")
    grids=None
    if item["factor"] is None:
        grids=json.loads((HERE/"sources"/(tag+"-register.json")).read_text())
        if grids["source"]["sha256"]!=item["sha256"]:
            raise ValueError("Registration mismatch")
    patch=run(source,folder,tuple(item["origin"]),512,grids=grids,factor=item["factor"],tick=tick)
    for key in ("original","along"):
        if digest(folder/(key+".npy"))!=item[key]:
            raise ValueError("Window differs from the recorded analysis grid")
    a=patch["original"]
    b=preserve(a,patch["along"])
    def encode(x):
        return base64.b64encode(x.astype("<u2",copy=False).tobytes()).decode("ascii")
    return dict(tag=tag,origin=item["origin"],a=encode(a),b=encode(b))


def render(records,path):
    raw=json.dumps(records,separators=(",",":")).replace("<","\\u003c")
    src=(HERE/"Strata.html").read_text()
    marker="const presets=[];"
    if src.count(marker)!=1:
        raise ValueError("Incompatible viewer")
    with path.open("x",encoding="utf-8") as f:
        f.write(src.replace(marker,"const presets="+raw+";"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag",choices=EXAMPLES)
    p.add_argument("out",type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--local",type=Path,help="A matching source TIFF on this device")
    group.add_argument("--download",action="store_true",help="Download one official TIFF into temporary storage")
    args=p.parse_args()
    if args.out.exists() or args.out.suffix.lower()!=".html":
        p.error("Choose a new .html destination")
    start,cpu=time.monotonic(),time.process_time()
    def tick():
        wait=(time.process_time()-cpu)/.06-(time.monotonic()-start)
        if wait>0:
            time.sleep(wait)
    with tempfile.TemporaryDirectory() as d:
        source=args.local
        if source is None:
            source=Path(d)/"prediction.tif"
            get(EXAMPLES[args.tag],source)
        rec=example(args.tag,source,Path(d)/"scores",tick)
        render([rec],args.out)
    print(args.out)


if __name__=="__main__":
    main()
