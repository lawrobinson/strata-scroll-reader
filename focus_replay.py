"""Recheck the two addition queues on pinned 1.4 packs. Python 3.11+, NumPy 2, Node.js."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from fir_reader.context import CENTRE, box
from fir_reader.continuity import endpoints
from fir_reader.diffusion import diffuse
from fir_reader.kernels import encode
from fir_review.rule import preserve, panel

HERE = Path(__file__).resolve().parent
QUEUE = """
const items=JSON.parse(require("fs").readFileSync(0,"utf8"));
function decode(v){
  const b=Buffer.from(v,"base64");
  return new Uint16Array(b.buffer,b.byteOffset,256*256)
}
console.log(JSON.stringify(items.map(v=>{
  const a=decode(v[0]),b=decode(v[1]);
  return ["all","ink"].map(mode=>reviewQueue(a,b,256,20,mode).filter(p=>p.sign>0).slice(0,10))
})));
"""


def pair(a):
    # Compute only the two layers used here, retaining the original halo.
    mean = box(a)
    peaks = [np.maximum.reduce(list(endpoints(mean, d, average=True))) for d in (32, 48)]
    centre = .5 * (a[CENTRE] + mean(8))
    line = .5 * centre + .25 * (peaks[0] + peaks[1])
    raw = encode(a[CENTRE])
    along = encode(.5 * (diffuse(a).astype("f4") / 256 + line))
    return raw, preserve(raw, along)


def compare(folder, tag, origin, kernel):
    pin = json.loads((HERE / "rescue" / (tag + "-check.json")).read_bytes())["input"]
    path = folder / (tag + ".zip")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != pin["sha256"]:
            raise ValueError("Pack digest mismatch")
    y, x = origin
    groups = {}
    counts = np.zeros((2, 3), dtype=int)
    with ZipFile(path) as z:
        info = json.loads(z.read("index.json"))
        if info["tag"] != tag or len(info["tiles"]) != pin["tiles"]:
            raise ValueError("Tile manifest mismatch")
        for k, (i, j, h, w) in enumerate(info["tiles"]):
            if h == w == 128 and not (y <= i*128 < y+512 and x <= j*128 < x+512):
                groups.setdefault((i//2, j//2), []).append((k, i%2*128, j%2*128))
        windows = [g for g in groups.values() if len(g) == 4]
        for start in range(0, len(windows), 6):
            batch = windows[start:start+6]
            data = []
            for cells in batch:
                maps = np.empty((2, 256, 256), dtype="<u2")
                if len({(r, c) for _, r, c in cells}) != 4:
                    raise ValueError("Duplicate tile")
                for k, r, c in cells:
                    a = np.frombuffer(z.read(f"{k}.input"), "<u2").reshape(256, 256).astype("f4") / 256
                    original, bounded = pair(a)
                    if not data:
                        np.testing.assert_array_equal(bounded, panel(a)["preserve"])
                    maps[:, r:r+128, c:c+128] = [original, bounded]
                    time.sleep(.034)
                data.append([base64.b64encode(m.tobytes()).decode() for m in maps])
            queues = json.loads(subprocess.check_output(["node", "-e", kernel + QUEUE],
                                                        input=json.dumps(data).encode()))
            for cells, picks in zip(batch, queues, strict=True):
                if len(picks[0]) != len(picks[1]):
                    raise ValueError("Unequal review workload")
                labels = np.zeros((256, 256), "u1")
                for k, r, c in cells:
                    labels[r:r+128, c:c+128] = np.frombuffer(z.read(f"{k}.truth"), "u1").reshape(128, 128)
                for arm, points in enumerate(picks):
                    values = [labels[p["y"], p["x"]] for p in points]
                    counts[arm] += np.bincount(values, minlength=3)[[2, 1, 0]]
            time.sleep(.66)
    return len(windows), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packs", type=Path)
    args = parser.parse_args()
    kernel = (HERE / "Strata.html").read_text().split('<script id="kernel">')[1].split('</script>')[0]
    origins = {k: v["origin"] for k, v in json.loads((HERE / "sources/examples.json").read_text()).items()}
    origins["ir"] = [1024, 512]
    total = np.zeros((2, 3), dtype=int)
    for tag, origin in origins.items():
        windows, counts = compare(args.packs, tag, origin, kernel)
        print(tag, windows, counts.tolist(), flush=True)
        total += counts
    print("Input-order additions and context-order additions [ink, blank, unknown]", total.tolist())
    np.testing.assert_array_equal(total, [[466, 573, 304], [487, 557, 299]])


if __name__ == "__main__":
    main()
