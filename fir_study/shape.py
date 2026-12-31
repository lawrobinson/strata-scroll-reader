"""Conditional geometry of labelled strokes and gaps. Unknown pixels end a run."""
import numpy as np


def transitions(y,step):
    """Opposite endpoints, with all intermediate sites annotated."""
    rows=[]
    for vertical in (False,True):
        a=y.T if vertical else y
        w=a.shape[1]
        t,l=np.nonzero((a[:,:-step]>0)&(a[:,step:]>0)&(a[:,:-step]!=a[:,step:]))
        if step>1:
            # Require exactly one ink/blank transition at this separation.
            count=np.zeros_like(l)
            for k in range(step):
                count+=a[t,l+k]!=a[t,l+k+1]
            t,l=t[count==1],l[count==1]
        start,end=((l*y.shape[1]+t,(l+step)*y.shape[1]+t) if vertical
                   else (t*w+l,t*w+l+step))
        positive=a[t,l]==2
        rows.append((np.where(positive,start,end),np.where(positive,end,start)))
    return [np.concatenate(q) for q in zip(*rows)]


def runs(y,unit=1):
    """Per-axis interior runs with at least 'unit' labelled pixels on both flanks."""
    out=[]
    for vertical in (False,True):
        a=y.T if vertical else y
        t,x=np.nonzero(a[:,1:]!=a[:,:-1])
        x+=1
        if len(x)<2:
            continue
        idx=np.flatnonzero((t[1:]==t[:-1])&(x[:-1]>=unit)&(x[1:]<=a.shape[1]-unit))
        r=t[idx]
        lo,hi=x[idx],x[idx+1]
        ok=(a[r,lo]!=0)&(a[r,lo-1]!=0)&(a[r,hi]!=0)
        for k in range(1,unit):
            ok&=(a[r,lo-1-k]==a[r,lo-1])&(a[r,hi+k]==a[r,hi])
        # With only two observed classes the two sides must be equal.
        r,lo,hi=r[ok],lo[ok],hi[ok]
        mid=(lo+hi-1)//2
        stride=y.shape[1] if vertical else 1
        at=(r if vertical else r*y.shape[1])
        # Preserve both midpoints of even-length runs for reflection invariance.
        out.append((a[r,lo],hi-lo,at+(lo-1)*stride,at+mid*stride,
                    at+((lo+hi)//2)*stride,at+hi*stride))
    return [np.concatenate(v) for v in zip(*out)] if out else [np.empty(0,"i8") for _ in range(6)]


class Geometry:
    """Use a common review area with each method's fractional threshold tie."""
    def __init__(self,thresholds,unit=1):
        self.cut=thresholds
        self.unit=unit
        self.counts={name:np.zeros((3,2),"i8") for name in thresholds}
        self.ends={name:np.zeros((2,2,4),"f8") for name in thresholds}

    def add(self,scores,y):
        if set(scores)!=set(self.cut):
            raise ValueError("Layer mismatch")
        steps=(1,4*self.unit,12*self.unit)
        for k,step in enumerate(steps):
            p,n=transitions(y,step)
            for name,s in scores.items():
                a,b=s.ravel()[p],s.ravel()[n]
                self.counts[name][k]+=(2*int((a>b).sum())+int((a==b).sum()),2*len(p))
        v,length,left,m0,m1,right=runs(y,self.unit)
        for name,s in scores.items():
            z=s.ravel()
            cut=self.cut[name]["score"]
            frac=self.cut[name]["fraction"]
            def select(indices):
                a=z[indices]
                return (a>cut)+frac*(a==cut)
            hit=.5*(select(m0)+select(m1))
            before,after=select(left),select(right)
            for i,sel in enumerate((v==1,v==2)):
                # Blank midpoints scored high may close a gap, low ink may break a stroke.
                e=hit if i==0 else 1-hit
                flank=.5*(before+after) if i==0 else 1-.5*(before+after)
                for j,(lo,hi) in enumerate(((1,16),(16,48))):
                    a=sel&(length>lo*self.unit)&(length<=hi*self.unit)
                    self.ends[name][i,j]+=(a.sum(),e[a].sum(),flank[a].sum(),
                                           (flank[a]-e[a]).sum())

    def result(self):
        out={}
        for name,ar in self.ends.items():
            points={str(k):dict(pairs=int(n//2),correct=float(v/n) if n else None)
                    for (v,n),k in zip(self.counts[name],(1,4*self.unit,12*self.unit))}
            stats={}
            for i,which in enumerate(("blank_gaps","ink_runs")):
                stats[which]={}
                for j,key in enumerate(("short","medium")):
                    n,e,f,t=ar[i,j]
                    stats[which][key]=dict(n=int(n),mid_error=float(e/n) if n else None,
                                           flank_correct=float(f/n) if n else None,
                                           contrast=float(t/n) if n else None)
            out[name]=dict(boundary=points,**stats)
        return out
