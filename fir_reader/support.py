"""Additional experimental PHerc. 1447 ranking based on the existing five tail tables."""
import numpy as np
from .kernels import encode


def corroborated(fields, lut, enhanced):
    """Use the existing sensitive terms plus stronger support from the held-out and projected maps."""
    a,b,c,d,e=(np.clip(lut[j,fields[k]],0,5) for j,k in enumerate((0,6,7,8,9)))
    native=np.median(np.stack([c,d,e]),axis=0)
    shared=np.minimum(np.minimum(a,b),native)
    term=4*(b-a)+4*shared+(c+d)
    # Argus also appears in the native group. These are weights on correlated scores.
    shift=term+2*d+4*np.minimum(b,native)
    return encode(np.where(fields[4]>0,enhanced/256.+shift,fields[0]))
