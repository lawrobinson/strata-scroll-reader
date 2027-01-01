"""Check Strata on OneSheet Bench Mini using the published v0.9.0 pairs ZIP.

Only score arrays and annotations are read. No model or archive code is run.
Python 3.11+, NumPy 2, Node.js. Writes the report only to a new directory.
"""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

PACK = "5a54323e9e7aa156480dac888f381274d5a85e195b80aef64e6d297df78534cf"
PREFIX = "onesheet-bench-pairs/"
NAMES = {"argus_v3": "Argus V3", "reader_v3": "Reader V3", "reader_v4": "Reader V4",
         "scribble_pu": "Scribble PU", "ink_9um": "Ink 9 µm"}
PAIR = "Argus V3 + Reader V4"
METHODS = ("Native", "8-bit", "Bounded")
EXPECTED = {"INT8": [.90720, .88688, .89849, .81885, .74716],
            "FP32": [.90859, .88882, .90253, .82179, .75110]}
JS = """
const batch=JSON.parse(require("fs").readFileSync(0,"utf8"));
for(const item of batch){
  const src=Buffer.from(item,"base64");
  const {input,bounded}=boundedMap(src,256,256,0,0,256,256);
  const candidates=["all","ink"].map(mode=>reviewQueue(input,bounded,256,20,mode)
        .filter(p=>p.sign>0).slice(0,10).map(p=>p.y*256+p.x));
  console.log(JSON.stringify([Buffer.from(bounded.buffer).toString("base64"),candidates]));
}
"""


def metrics(values, labels):
    """Precision-recall staircase, midrank ROC area and whole-bin FPR at 80% recall."""
    q = np.rint(values.astype("f8") * 65535).astype("i4")
    p, n = [np.bincount(q[labels == k], minlength=65536)[::-1] for k in (2, 1)]
    tp, fp = p.cumsum(), n.cumsum()
    if min(tp[-1], fp[-1]) == 0:
        raise ValueError("Missing reference class")
    ap = (p * tp / np.maximum(tp + fp, 1)).sum() / tp[-1]
    auc = (p * (fp[-1] - fp + n / 2)).sum() / (tp[-1] * fp[-1])
    index = int(np.searchsorted(tp, tp[-1] * .8))
    fpr = fp[index] / fp[-1]
    return [float(ap), float(auc), float(fpr)], q >= 65535 - index


def array(z, directory, sid):
    data = z.read(f"{PREFIX}data/bench/{directory}/{sid}.npy")
    image = np.load(io.BytesIO(data), allow_pickle=False)
    if image.shape != (256, 256):
        raise ValueError("Unexpected chip shape")
    return image


def predict(z, sid, precision, kernel):
    suffix = "_fp32" if precision == "FP32" else ""
    native = {name: array(z, model + suffix, sid) for model, name in NAMES.items()}
    if any(v.dtype.kind != "f" or not 0 <= v.min() <= v.max() <= 1 for v in native.values()):
        raise ValueError("Expected probability maps")
    native[PAIR] = .5 * (native["Argus V3"] + native["Reader V4"])
    byte = {k: np.rint(v.astype("f8") * 255).astype("u1") for k, v in native.items()}
    outputs = []
    values = list(byte.values())
    for first in range(0, len(values), 2):
        inputs = [base64.b64encode(v.tobytes()).decode() for v in values[first:first+2]]
        lines = subprocess.check_output(["node", "--single-threaded", "-e", kernel + JS],
                                        input=json.dumps(inputs).encode(), timeout=30)
        outputs.extend(map(json.loads, lines.splitlines()))
        time.sleep(.65)
    layers = {}
    for name, (encoded, picks) in zip(native, outputs, strict=True):
        raw = byte[name].astype("f8") / 255
        limited = np.frombuffer(base64.b64decode(encoded), "<u2").reshape(256, 256) / 65280
        if np.max(np.abs(limited - raw)) > 4/255 + 1e-9 or len(picks[0]) != len(picks[1]):
            raise ValueError("Score or queue constraint failed")
        layers[name] = (native[name], raw, limited, picks)
    return layers


def summarise(views):
    result = {}
    for name in [*NAMES.values(), PAIR]:
        groups = {}
        for scroll in sorted({v["scroll"] for v in views}):
            rows = [v["rows"][name] for v in views if v["scroll"] == scroll]
            groups[scroll] = {m: np.mean([r[m] for r in rows], axis=0).tolist() for m in METHODS}
        result[name] = {m: np.mean([r[m] for r in groups.values()], axis=0).tolist() for m in METHODS}
        result[name]["scrolls"] = groups
    return result


def image(a):
    from fir_reader.viewer import data
    return data(np.rint(255 * a).clip(0, 255).astype("u1"))


def plate(sid, scroll, layers, y):
    """Three linked views of the exact same chip. Grey pixels lack reference labels."""
    _, byte, bounded, _ = layers[PAIR]
    panels = [("Input average · 8-bit", byte), ("Bounded · same scale", bounded)]
    before, after = (metrics(v, y)[1] for v in (byte, bounded))
    good = (before != (y == 2)) & (after == (y == 2)) & (y > 0)
    bad = (after != (y == 2)) & (before == (y == 2)) & (y > 0)
    delta = np.full(y.shape, .19)
    delta[y == 0] = .42
    delta[good] = 1
    delta[bad] = 0
    panels.append(("Changed calls · white better, black worse", delta))
    text = f'<section><h2>PHerc. {scroll} · {sid}</h2><div>'
    for title, a in panels:
        text += f'<figure><img alt="{title}" src="{image(a)}"><figcaption>{title}</figcaption></figure>'
    return text + f'</div><p>{good.sum():,} corrected · {bad.sum():,} introduced</p></section>'


def report(result, plates):
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>Strata · OneSheet Mini comparison</title>
<style>
body{color:#f7f3e7;background:#101613;max-width:1040px;margin:auto;padding:4%;font:16px/1.55 system-ui}
h1,h2{font:normal 28px Georgia,serif}h1{font-size:38px}a,strong{color:#92e4c1}
p{max-width:85ch}section{border-top:1px solid #45534a;margin:25px 0}div{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
figure{margin:0}img{width:100%;image-rendering:pixelated}figcaption{font-size:14px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid #45534a;padding:6px}
td:first-child,th:first-child{text-align:left}small{color:#c2d3ca}tr:last-child{color:#9ce6c2}
@media(max-width:660px){div{grid-template-columns:1fr}body{font-size:14px}td,th{padding:4px}}
</style><body><small>STRATA / READER COMPARISON</small><h1>Does filtering help?</h1>
<p>Blank sites called ink when at least 80% of labelled ink is found. <strong>Lower is better.</strong>
Each map gets its own threshold. We average views within a scroll, then give each of four scrolls equal weight.
Native uses the supplied probabilities. The browser rounds the input to 8-bit before filtering.
The last row averages two published probability maps before rounding.</p>"""
    for precision, r in result.items():
        html += f"<h2>{precision} predictions</h2><table><tr><th>Reader</th><th>Native</th><th>8-bit</th><th>Bounded</th></tr>"
        for name, row in r["scores"].items():
            html += "<tr><td>" + name + "</td>" + "".join(f"<td>{row[m][2]:.2%}</td>" for m in METHODS) + "</tr>"
        html += "</table>"
    html += """<h2>Eight fixed windows</h2><p>INT8 Argus V3 and Reader V4 average compared with its filtered version.
White and black show corrected and newly introduced calls at separately chosen thresholds. Dark grey means unchanged,
lighter grey means unlabelled. These panels use reference labels for evaluation only.</p>"""
    html += "".join(plates)
    return html + """<p>The eight 256 × 256 crops were selected for mixed labels. They are a diagnostic,
not a competition ranking. Predictions refer to the same locations under both precisions.
Padding beyond each crop is zero. The selected pair was motivated by the published Mini results.
No independent generalisation claim is warranted.</p>
<p>Local analysis from <a href="https://github.com/praysimanjuntak/onesheet/blob/main/docs/ink.md#bench-mini">OneSheet Bench Mini</a>
v0.9.0 pairs. Source data and predictions CC BY-NC 4.0. Credit to the Vesuvius Challenge contributors,
OneSheet, ruiconte, Domenico Russo, ScrollPrize and archie-fox. Local transformations by Strata.</p></body></html>"""


def run(pack, out, viewer):
    if out.exists():
        raise FileExistsError("Choose an unused report directory")
    with pack.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != PACK:
            raise ValueError("Expected the OneSheet v0.9.0 pairs ZIP")
    kernel = viewer.read_text().split('<script id="kernel">')[1].split('</script>')[0]
    results, plates = {}, []
    with ZipFile(pack) as z:
        cases = json.loads(z.read(PREFIX + "data/bench/cases.json"))
        if len(cases) != 8 or sum(c["n"] for c in cases) != 481354:
            raise ValueError("Unexpected test support")
        for precision, expected in EXPECTED.items():
            views = []
            for case in cases:
                sid = case["sid"]
                layers = predict(z, sid, precision, kernel)
                y = array(z, "labels", sid)
                if y.max() > 2 or np.count_nonzero(y) != case["n"] or (y == 2).sum() != case["ink"]:
                    raise ValueError("Reference labels changed")
                rows = {}
                for name, (native, raw, bounded, picks) in layers.items():
                    rows[name] = {m: metrics(v, y)[0] for m, v in zip(METHODS, (native, raw, bounded))}
                    rows[name]["queues_ink_blank_unknown"] = [
                        np.bincount(y.ravel()[pts] if pts else [], minlength=3)[[2, 1, 0]].tolist()
                        for pts in picks]
                    time.sleep(.035)
                if precision == "INT8":
                    plates.append(plate(sid, case["scroll"], layers, y))
                views.append(dict(sid=sid, scroll=case["scroll"], rows=rows))
                print(precision, sid, flush=True)
            scores = summarise(views)
            for model, value in zip(NAMES.values(), expected, strict=True):
                if abs(scores[model]["Native"][0] - value) > .000006:
                    raise ValueError("Published average precision mismatch")
            results[precision] = dict(scores=scores, views=views)
    out.mkdir()
    summary = dict(order=["AP", "AUROC", "FPR80"], zip_sha256=PACK, results=results)
    (out / "scores.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    (out / "index.html").write_text(report(results, plates), encoding="utf-8")
    print(out / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--viewer", type=Path, default=Path(__file__).with_name("Strata.html"))
    args = parser.parse_args()
    run(args.pack, args.out, args.viewer)
