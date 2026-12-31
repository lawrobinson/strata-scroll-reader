"""Axial spans on complete labels, including seams and finite-population score ties."""
import numpy as np
from fir_study.shape import runs


def spans(y):
    labels,widths,start,_,_,end=runs(y)
    for label,width,left,right in zip(labels,widths,start,end):
        if 2<=width<=16:
            step=(right-left)//(width+1)
            yield int(label),slice(left,right+1,step)


def probability(values,cutoff,total,take,above=True):
    """Probability that every requested point is selected (or all excluded)."""
    if above:
        if values.min()<cutoff:
            return 0.
    else:
        take=total-take
        if values.max()>cutoff:
            return 0.
    ties=int(np.count_nonzero(values==cutoff))
    if ties>take:
        return 0.
    p=1.
    for i in range(ties):
        p*=(take-i)/(total-i)
    return p


class Spans:
    def __init__(self,quotas):
        self.q=quotas
        self.ties={k:[0,0] for k in quotas}
        self.rows=[]

    def collect(self,y,scores,sign):
        for label,span in spans(y):
            row={key:values.ravel()[span].copy() for key,values in scores.items()}
            self.rows.append((label,sign,row))

    def add(self,y,scores):
        for k,a in scores.items():
            v=a[y>0]
            c=self.q[k]["score"]
            self.ties[k][0]+=int(np.count_nonzero(v==c))
            self.ties[k][1]+=int(np.count_nonzero(v>c))
        self.collect(y,scores,1)

    def join(self,first,last,axis):
        # A qualifying span has at most 18 sites and crosses exactly one seam.
        key=[slice(None),slice(None)]
        key[axis]=slice(-17,None)
        a={k:v[tuple(key)] for k,v in first.items()}
        key[axis]=slice(0,17)
        b={k:v[tuple(key)] for k,v in last.items()}
        full={k:np.concatenate((a[k],b[k]),axis=axis) for k in a}
        for part,sign in ((full,1),(a,-1),(b,-1)):
            self.collect(part.pop("truth"),part,sign)

    def result(self):
        result={}
        for key,q in self.q.items():
            ties,above=self.ties[key]
            take=q["pixels"]-above
            if not ties or not 0<=take<=ties or abs(take/ties-q["fraction"])>1e-12:
                raise ValueError("Mismatched quota")
            def rate(v,keep=True):
                return probability(v,q["score"],ties,take,keep)
            gaps=ink=0
            flanks=bridged=kept=lost=gap_mid=ink_mid=0.
            for label,sign,data in self.rows:
                v=data[key]
                mid=sum(rate(v[i:i+1]) for i in ((len(v)-1)//2,len(v)//2))*.5
                if label==1:
                    gaps+=sign
                    flanks+=sign*rate(v[[0,-1]])
                    bridged+=sign*rate(v)
                    gap_mid+=sign*mid
                else:
                    ink+=sign
                    lost+=sign*rate(v[1:-1],False)
                    kept+=sign*rate(v[1:-1])
                    ink_mid+=sign*(1-mid)
            if not (-1e-8<=bridged<=flanks+1e-8 and flanks<=gaps+1e-8 and
                    min(lost,kept)>=-1e-8 and lost+kept<=ink+1e-8):
                raise ValueError("Invalid span accounting")
            result[key]=dict(gaps=gaps,visible_flanks=flanks,bridged=bridged,
                             bridge_rate=bridged/gaps if gaps else None,
                             given_flanks=bridged/flanks if flanks>1e-8 else None,
                             mid_error=gap_mid/gaps if gaps else None,ink=ink,
                             missing=lost,complete=kept,missing_rate=lost/ink if ink else None,
                             ink_mid_error=ink_mid/ink if ink else None,
                             ties=ties,take=take)
        return result
