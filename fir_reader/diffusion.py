"""One bounded, edge-aware averaging step on approximately 9 µm prediction maps."""
import numpy as np

from .context import box,CENTRE
from .kernels import encode


def diffuse(a):
    """Return 128×128 byte×256 scores from a 256×256 float32 byte-unit halo patch."""
    if a.shape!=(256,256) or a.dtype!=np.float32 or not (a.min()>=0 and a.max()<=255):
        raise ValueError("Expected float32 byte units on a 256-square patch")
    field=box(a)(6,extra=29)
    def at(y,x):
        i,j=29+y,29+x
        return field[i:i+128,j:j+128]
    centre=at(0,0)
    numerator=np.zeros_like(centre)
    denominator=np.zeros_like(centre)
    for theta in np.arange(8)*np.pi/8:
        dy,dx=round(26*np.sin(theta)),round(26*np.cos(theta))
        for side in (at(dy,dx),at(-dy,-dx)):
            weight=1/(1+((side-centre)/32)**2)
            numerator+=weight*side
            denominator+=weight
    nearby=(centre+numerator)/(1+denominator)
    return encode(.6*a[CENTRE]+.4*nearby)
