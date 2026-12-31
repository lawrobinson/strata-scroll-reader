"""Create a single offline HTML document with lossless byte previews."""
import base64
import json
from pathlib import Path
import struct
import zlib
import numpy as np

HERE=Path(__file__).parent


def png(a):
    def part(t,data):
        return struct.pack(">I",len(data))+t+data+struct.pack(">I",zlib.crc32(t+data))
    h,w=a.shape
    if a.dtype!=np.uint8:
        raise TypeError("Byte raster")
    b=np.zeros((h,w+1),"u1")
    b[:,1:]=a
    return (b"\x89PNG\r\n\x1a\n"+part(b"IHDR",struct.pack(">2I5B",w,h,8,0,0,0,0))
            +part(b"IDAT",zlib.compress(b.tobytes(),2))+part(b"IEND",b""))


def data(a):
    return "data:image/png;base64,"+base64.b64encode(png(a)).decode()


def byte(a):
    return ((a.astype("u4")+128)//256).clip(0,255).astype("u1")


def field(title,mode,maps,origin,truth=None,depth=None,summary=None,missing=False,*,exact=False):
    h,w=maps["original"].shape
    layers={}
    for k,v in maps.items():
        layers[k]=data((v//256).astype("u1") if exact else byte(v))
        if exact and np.any(v%256):
            layers["low_"+k]=data((v%256).astype("u1"))
    if truth is not None:
        layers["trace"]=data((truth*120).astype("u1"))
    if depth is not None:
        for n,a in enumerate(depth):
            layers["ct"+str(n)]=data(a)
    return dict(title=title,mode=mode,origin=origin,h=h,w=w,layers=layers,
                summary=summary,missing=missing,exact=exact)


def page(path,records):
    text=(HERE/"reader.html").read_text().replace("/*APP*/",(HERE/"reader.js").read_text())
    raw=json.dumps(records,separators=(",",":")).replace("<","\\u003c")
    path.write_text(text.replace("/*DATA*/",raw),encoding="utf-8")
