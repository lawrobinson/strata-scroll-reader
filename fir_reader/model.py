"""Tile-local scoring. This module has no access to annotation files."""
import numpy as np
from .kernels import cues, encode, evaluate, rarity, surface
from .validation import check
from .protect import protected, supported
from .support import corroborated
from .diffusion import diffuse
from .context import fitted

THREE = ("reader_v3", "argus", "reader_v4")
WINDING = ("v8in", "joint", "plus", "seven", "registered", "upstream", "loo", *THREE)
INPUTS = {"single": ("map",), "surface": THREE, "winding": WINDING, "context": ("map",)}
LAYERS = ("original", "enhanced", "sensitive", "detail", "agreement")
MAX = 65280


def layers(mode):
    if mode=="context":
        return ("original","pooled","directional","diffuse")
    if mode=="winding":
        return (*LAYERS,"corroborated","registered")
    if mode=="single":
        return (*LAYERS[:-1],"control","protected","supported","diffuse")
    if mode=="surface":
        return (*LAYERS,"control","supported")
    raise ValueError("Unknown mode")


def agreement(p):
    """Score proximity only. No conversion to posterior probabilities."""
    spread = p.max(0).astype("i4") - p.min(0)
    return ((255-spread)*256).astype("<u2")


def ordinary(patch):
    one = len(patch) == 1
    if one:
        patch = np.broadcast_to(patch, (3,256,256))
    raw = patch[:,64:192,64:192]
    fields = surface(patch)
    x = cues(patch)
    arc = encode(fields["search"]/256. + .25*(x["arc"]-fields["control"]/256.))
    scores = dict(original=raw[1].astype("<u2")*256, enhanced=fields["search"],
                  sensitive=arc, detail=fields["detail"], control=fields["control"])
    scores["supported"]=supported(scores["original"],arc)
    if one:
        scores["protected"]=protected(scores["original"],arc)
        scores["diffuse"]=diffuse(patch[0].astype("f4"))
    else:
        scores["agreement"] = agreement(raw)
    return scores


def winding(patch, lut):
    if lut is None:
        if patch[4].any():
            raise ValueError("Registered sites require tail tables")
        return {k:patch[0].astype("<u2")*256 if k not in ("agreement","registered")
                else np.zeros_like(patch[0],dtype="<u2") for k in layers("winding")}
    s = evaluate(patch[:6], patch[6:], lut)
    return dict(original=patch[0].astype("<u2")*256, enhanced=s["search"],
                sensitive=s["sensitive"], detail=s["detail"],
                corroborated=corroborated(patch,lut,s["search"]),
                agreement=np.where(patch[4]>0, agreement(patch[7:]), 0).astype("<u2"),
                registered=patch[4].astype("<u2")*MAX)


def histogram(a, tick, metadata=None):
    h = np.zeros((5,256),"i8")
    for i in range(8,a[0].shape[0],1024):
        for j in range(8,a[0].shape[1],1024):
            sl = np.s_[i:i+1024:32,j:j+1024:32]
            mask = a[4][sl] > 0
            for n,k in enumerate((0,6,7,8,9)):
                h[n] += np.bincount(a[k][sl][mask], minlength=256)
            tick()
    sampling="stride32"
    if not h.any():
        # A short crop or a sparse mask can put every valid site between lattice points.
        for i in range(0,a[0].shape[0],128):
            for j in range(0,a[0].shape[1],128):
                sl=np.s_[i:i+128,j:j+128]
                mask=a[4][sl]>0
                if mask.any():
                    for n,k in enumerate((0,6,7,8,9)):
                        h[n]+=np.bincount(a[k][sl][mask],minlength=256)
                tick()
        sampling="all_registered" if h.any() else "unregistered"
    if metadata is not None:
        metadata["sampling"]=sampling
    return h


def tile(mode, arrays, i, j, lut=None):
    h,w = arrays[0].shape
    nh,nw = min(128,h-i),min(128,w-j)
    if mode == "winding":
        raw = np.stack([v[i:i+nh,j:j+nw] for v in arrays])
        return winding(raw,lut)
    patch = np.zeros((len(arrays),256,256),"u1")
    top,left = max(i-64,0),max(j-64,0)
    r,c = top-i+64,left-j+64
    for k,v in enumerate(arrays):
        part = v[top:i+192,left:j+192]
        patch[k,r:r+part.shape[0],c:c+part.shape[1]] = part
    scores=fitted(patch) if mode=="context" else ordinary(patch)
    return {k:v[:nh,:nw] for k,v in scores.items()}


def apply(mode, arrays, output, tick=lambda:None, *, metadata=None):
    if mode not in INPUTS or len(arrays)!=len(INPUTS[mode]):
        raise ValueError("Incorrect input mode or channel count")
    check(arrays)
    h,w = arrays[0].shape
    if not output or set(output).difference(layers(mode)):
        raise ValueError("Specify available layers for this mode")
    destinations=[]
    for key,v in output.items():
        if v.shape != (h,w) or v.dtype != np.dtype("<u2"):
            raise ValueError(f"{key} needs an aligned uint16 output")
        for previous in [*arrays,*destinations]:
            if v is previous or (isinstance(v,np.ndarray) and isinstance(previous,np.ndarray)
                                  and np.may_share_memory(v,previous)):
                raise ValueError("Use independent output arrays")
        destinations.append(v)
    hist = histogram(arrays,tick,metadata) if mode=="winding" else None
    lut = rarity(hist) if hist is not None and hist.any() else None
    for i in range(0,h,128):
        for j in range(0,w,128):
            data = tile(mode,arrays,i,j,lut)
            for k,v in data.items():
                if k in output:
                    output[k][i:i+128,j:j+128] = v
            tick()
    return hist
