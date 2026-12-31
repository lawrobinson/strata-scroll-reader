"""Design-based upper-tail control for a fixed map with independent reference labels."""
from functools import lru_cache
import math

import numpy as np

PILOT=512
TAIL=1536
MAX=65280
LIMIT=.005
ERROR=.05


def band(hist):
    """Include the score group crossing one fifth of the eligible population."""
    hist=np.asarray(hist)
    if hist.shape!=(MAX+1,) or hist.dtype.kind not in "iu" or np.any(hist<0):
        raise ValueError("Expected nonnegative integer counts per score")
    population=int(hist.sum())
    if population<1:
        raise ValueError("Empty population")
    counts=hist[::-1].cumsum()
    j=int(np.searchsorted(counts,(population+4)//5))
    return MAX-j,int(counts[j]),population


@lru_cache(maxsize=4096)
def rank(n,p,delta):
    """Largest k with Pr[Binomial(n,p) < k] <= delta, for the small tails used here."""
    if not 0<=n<=PILOT+TAIL or not 0<=p<=.03 or not 0<delta<1:
        raise ValueError("Invalid risk parameters")
    probability=math.exp(n*math.log1p(-p))
    cumulative=probability
    k=0
    while k<n and cumulative<=delta-1e-12:
        probability*=(n-k)*p/((k+1)*(1-p))
        cumulative+=probability
        k+=1
    return k


def _result(threshold, k):
    if threshold is None or threshold>MAX:
        return dict(status="abstain",cutoff=None,rank=k)
    return dict(status="calibrated",cutoff=int(threshold),rank=k)


def infer(band_info, pilot_labels, tail_scores, tail_labels, *, family=1):
    """Match the protocol exactly. Reference coding is 1 for blank and 2 for ink."""
    floor,count,total=band_info
    if not 0<=floor<=MAX or not 0<count<=total or count*5<total:
        raise ValueError("Invalid upper band")
    first,s,y=map(np.asarray,(pilot_labels,tail_scores,tail_labels))
    if first.shape!=(PILOT,) or y.shape!=(TAIL,) or s.shape!=(TAIL,):
        raise ValueError("Incomplete calibration draw")
    if any(a.dtype.kind not in "iu" for a in (first,s,y)):
        raise ValueError("Scores and independent labels must be integers")
    if not np.all((s>=floor)&(s<=MAX)) or not (np.isin(y,(1,2)).all() and np.isin(first,(1,2)).all()):
        raise ValueError("Unknown labels or scores outside the upper band")
    if type(family)!=int or not 1<=family<=100:
        raise ValueError("Predeclare between 1 and 100 audits")
    error=ERROR/family
    lower=max(0.,float(np.mean(first==1))-math.sqrt(math.log(2/error)/(2*PILOT)))
    q=LIMIT*lower*total/count
    k=rank(TAIL,q,error/2)
    blanks=s[y==1]
    # The kth highest draw is a sentinel below the band when fewer than k are blank.
    cutoff=None if not k else floor if len(blanks)<k else int(np.partition(blanks,-k)[-k])+1
    return dict(**_result(cutoff,k),blank_lower=lower,band_floor=int(floor),band_sites=int(count),
                population=int(total),pilot_blanks=int(np.sum(first==1)),tail_blanks=int(len(blanks)),
                target_fpr=LIMIT,design_error=error)


def uniform(scores,labels):
    """Equal-cost comparator. Conditional on the number of blanks, draw from their scores."""
    if len(labels)!=PILOT+TAIL or len(scores)!=len(labels) or not np.all(np.isin(labels,[1,2])):
        raise ValueError("Expected complete uniform sample")
    blanks=np.asarray(scores)[np.asarray(labels)==1]
    k=rank(len(blanks),LIMIT,ERROR)
    return _result(int(np.partition(blanks,-k)[-k])+1 if k else None,k)


def paired_scores(primary,secondary):
    """Lexicographic order, with the primary score always taking precedence."""
    x,y=np.asarray(primary),np.asarray(secondary)
    if x.shape!=y.shape or any(a.dtype.kind not in "ui" or np.any(a<0) or np.any(a>MAX) for a in (x,y)):
        raise ValueError("Expected two valid aligned score arrays")
    return x.astype("u4")*(MAX+1)+y.astype("u4")


def ordered(info,pilot,primary,labels,secondary,*,family=1):
    """Re-evaluate the fixed rank using a preselected second score to break ties."""
    result=infer(info,pilot,primary,labels,family=family)
    a=paired_scores(primary,secondary)[np.asarray(labels)==1]
    k=result["rank"]
    result["secondary_min"]=None
    if k and len(a)>=k:
        v=int(np.partition(a,-k)[-k])+1
        high,low=divmod(v,MAX+1)
        result.update(_result(high,k))
        result["secondary_min"]=low if high<=MAX else None
    elif k:
        result["secondary_min"]=0
    return result
