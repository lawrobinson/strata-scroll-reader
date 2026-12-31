"""Add a Bounded comparison to a completed Strata inspection, leaving its original files intact."""
import argparse
import json
from pathlib import Path
import numpy as np
from fir_reader.viewer import field, page
from .rule import convert


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inspection", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    src, dst = args.inspection, args.output
    meta = json.loads((src / "complete.json").read_text())
    dst.mkdir()
    convert(src, dst / "bounded.npy")
    layers = {k: np.load(src / (k+".npy"), allow_pickle=False)
              for k in ("original", "along", "continuity", "diffuse", "sensitive")}
    layers["bounded"] = np.load(dst / "bounded.npy", allow_pickle=False)
    record = field(meta["source"], "inspection", layers, meta["origin_yx"], exact=True)
    record.update(baseline="original", candidate="bounded")
    page(dst / "index.html", [record])
    print(dst / "index.html")


if __name__ == "__main__":
    main()
