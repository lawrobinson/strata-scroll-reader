"""Exact rank and operating-point scores for registered maps."""
import numpy as np

N=65281


def counts(scores, truth):
    y=truth.ravel()
    s=scores.ravel()
    if s.shape!=y.shape or np.any(y>2) or np.any(s>=N):
        raise ValueError("Bad scores or reference")
    return np.stack([np.bincount(s[y==v],minlength=N) for v in (2,1)])


def apply(h,c):
    p,n=h[:,c:].sum(1)
    pos,neg=h.sum(1)
    return dict(bin=int(c),recall=float(p/pos),fpr=float(n/neg),ink=int(p),false=int(n))


def cut(h,limit=.005):
    return len(h[1])-int(np.searchsorted(h[1,::-1].cumsum(),limit*h[1].sum(),side="right"))


def auc(h):
    p,n=h
    return float(p @ (n.cumsum()-.5*n)/(float(p.sum())*n.sum()))


def measure(h):
    if not h.sum(1).min():
        return None
    p,n=h
    c=cut(h)
    point=apply(h,c)
    extra=(.005*n.sum()-point["false"])/n[c-1]
    return dict(auc=auc(h),r005=float((point["ink"]+extra*p[c-1])/p.sum()),whole=point)


def quota(h):
    # Exact top fifth. Equal scores go to earlier (tile row, tile column, row, column).
    size=int(h.sum())//5
    cum=h[:,::-1].sum(0).cumsum()
    i=int(np.searchsorted(cum,size))
    return [len(cum)-1-i,size-int(cum[i-1] if i else 0)]


def shape(s,y,threshold):
    c,n=threshold
    mask=np.ascontiguousarray((y>0)&(s>c))
    ties=np.flatnonzero((s==c)&(y>0))[:n]
    mask.ravel()[ties]=True
    threshold[1]-=len(ties)
    out=np.zeros(10,dtype="i8")
    out[0]=np.count_nonzero(mask & (y==2))
    out[1]=np.count_nonzero(mask)
    for a,z,b in ((s,y,mask),(s.T,y.T,mask.T)):
        i,j=z[:,:-1],z[:,1:]
        pairs=(i>0)&(j>0)&(i!=j)
        delta=(a[:,:-1][pairs].astype("i4")-a[:,1:][pairs])*(i[pairs].astype("i4")-j[pairs])
        out[2]+=len(delta)
        out[3]+=2*np.count_nonzero(delta>0)+np.count_nonzero(delta==0)
        outer=(z[:,:-2]==2)&(z[:,2:]==2)
        both=b[:,:-2]&b[:,2:]
        ink=outer&(z[:,1:-1]==2)
        gap=outer&(z[:,1:-1]==1)
        out[4:]+=list(map(np.count_nonzero,(ink,ink&both&~b[:,1:-1],ink&both&b[:,1:-1],
                                            gap,gap&both&b[:,1:-1],gap&b[:,1:-1])))
    return out


def describe(v,positive):
    tp,k,pairs,wins,solid,miss,all3,gaps,bridge,fill=map(int,v)
    def ratio(n,d):
        return n/d if d else None
    return dict(called=k,top20_iou=ratio(tp,k+int(positive)-tp),pairs=pairs,order=ratio(wins,2*pairs),
                triples=solid,broken=ratio(miss,solid),complete=ratio(all3,solid),gaps=gaps,
                false_bridge=ratio(bridge,gaps),gap_filled=ratio(fill,gaps))


def interval(groups, tick, reps=500):
    """Paired 512-grid block bootstrap of pooled AUROC changes, rounded to byte bins."""
    if len(groups)<2:
        return None
    h=np.stack(list(groups.values()))
    rng=np.random.default_rng(31226)
    draws=[]
    recall=[]
    for i in range(reps):
        m=rng.integers(len(h),size=len(h))
        x=h[m].sum(0)
        if x[0].sum(1).min():
            draws.append(auc(x[1])-auc(x[0]))
            recall.append(measure(x[1])["r005"]-measure(x[0])["r005"])
        if i%25==0:
            tick()
    return dict(groups=len(h),replicates=len(draws),
                recall_delta95=np.percentile(recall,[2.5,97.5]).tolist() if recall else None,
                delta95=np.percentile(draws,[2.5,97.5]).tolist() if draws else None)


def compare(tiles,names,pair,tick):
    hist=np.zeros((len(names),2,N),"i8")
    groups={}
    baseline={}
    for (i,j),outputs,y in tiles():
        if not np.any(y):
            continue
        block=groups.setdefault((i//4,j//4),np.zeros((2,2,256),"i4"))
        if pair[0]!="original":
            base=baseline.setdefault((i//4,j//4),np.zeros((2,2,256),"i4"))
            for k,key in enumerate(("original",pair[1])):
                for q,v in enumerate((2,1)):
                    base[k,q]+=np.bincount((outputs[key][y==v]+128)//256,minlength=256).astype("i4")
        for k,key in enumerate(names):
            s=outputs[key]
            hist[k]+=counts(s,y)
            if key in pair:
                for q,v in enumerate((2,1)):
                    block[pair.index(key),q]+=np.bincount((s[y==v]+128)//256,minlength=256).astype("i4")
        tick()
    totals=hist[0].sum(1)
    result=dict(ink=int(totals[0]),blank=int(totals[1]))
    if not min(totals):
        return result,hist
    targets=[quota(h) for h in hist]
    stats=np.zeros((len(names),10),"i8")
    for _,outputs,y in tiles():
        if not np.any(y):
            continue
        for k,key in enumerate(names):
            stats[k]+=shape(outputs[key],y,targets[k])
        tick()
    for key,h,v in zip(names,hist,stats):
        if v[1]!=sum(totals)//5:
            raise ValueError("Quota mismatch")
        result[key]=dict(**measure(h),**describe(v,totals[0]))
    if baseline:
        result["paired_original"]=dict(reference="original",candidate=pair[1],bootstrap=interval(baseline,tick))
    result["paired"]=dict(reference=pair[0],candidate=pair[1],bootstrap=interval(groups,tick))
    return result,hist
