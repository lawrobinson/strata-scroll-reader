"""Translate a donor threshold by the robust change of public map quantiles."""
import argparse
import json
from pathlib import Path
from statistics import median
from itertools import accumulate
from bisect import bisect_left

QUANTILES=(.8,.9,.95)


def shift(donor,target,levels=QUANTILES):
    """The same unlabelled 32-pixel lattice must be used on both images."""
    differences=[]
    if len(donor)!=5 or len(target)!=5:
        raise ValueError("Expected five registered score maps")
    def table(h):
        if len(h)!=256 or any(type(x)!=int or x<0 for x in h) or sum(h)<1:
            raise ValueError("Invalid score histogram")
        return list(accumulate(h))
    for a,c in zip(donor,target,strict=True):
        x,y=table(a),table(c)
        for p in levels:
            if not 0<p<1:
                raise ValueError("Invalid quantile")
            differences.append(bisect_left(y,p*y[-1])-bisect_left(x,p*x[-1]))
    return median(differences)


def adjust(threshold,levels):
    if type(threshold)!=int or not 0<=threshold<=65281:
        raise ValueError("Expected a raw integer score cutoff")
    return max(0,min(65281,int(round(threshold+levels*256))))


def correction_for(donor,target):
    for m in (donor,target):
        if (m.get("mode")!="winding" or m.get("sampling","stride32")!="stride32"
                or not m.get("histograms")):
            raise ValueError("Threshold transfer needs two winding results with registered stride-32 samples")
    return shift(donor["histograms"],target["histograms"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("donor",type=Path)
    parser.add_argument("target",type=Path)
    parser.add_argument("cutoff",type=int,help="Donor threshold in output integer units")
    args=parser.parse_args()
    x,y=[json.loads((f/"complete.json").read_text()) for f in (args.donor,args.target)]
    correction=correction_for(x,y)
    print(json.dumps(dict(change_in_byte_levels=correction,inclusive_cutoff=adjust(args.cutoff,correction))))
