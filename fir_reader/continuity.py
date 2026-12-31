"""Corroborate a centre using opposite endpoints along eight axes, at two scales."""
import numpy as np

from .context import CENTRE, box
from .kernels import encode


def endpoints(mean, distance, *, average=False):
    """Weaker of each pair of opposing windows. Fixed integer, reflection-symmetric offsets."""
    offsets = {
        32: ((0,32),(12,30),(23,23),(30,12),(32,0),(30,-12),(23,-23),(12,-30)),
        48: ((0,48),(18,44),(34,34),(44,18),(48,0),(44,-18),(34,-34),(18,-44)),
    }
    band = mean(distance//4, extra=distance)

    def sample(y, x):
        i, j = distance+y, distance+x
        return band[i:i+128, j:j+128]

    for y, x in offsets[distance]:
        a, b = sample(y,x), sample(-y,-x)
        yield .5*(a+b) if average else np.minimum(a,b)


def strongest_two(mean, distance):
    best = np.zeros((128,128), dtype="f4")
    other = np.zeros_like(best)
    for value in endpoints(mean, distance):
        other = np.maximum(other, np.minimum(best, value))
        best = np.maximum(best, value)
    return best, other


def continuity(a):
    """Byte-unit float32 patch with 64 pixels of context. No mask or calibration."""
    if a.shape != (256,256) or a.dtype != np.float32 or not (a.min()>=0 and a.max()<=255):
        raise ValueError("Expected 256-square float32 levels in [0,255]")
    mean = box(a)
    inner, next_inner = strongest_two(mean, 32)
    outer, next_outer = strongest_two(mean, 48)
    centre = .5*(a[CENTRE]+mean(8))
    return encode(.5*centre+.125*(inner+outer)+.125*(next_inner+next_outer))


def inspect(a):
    """Baselines and alternatives. Retain fractional levels on a registered grid."""
    from .diffusion import diffuse
    from .model import ordinary
    both = continuity(a)
    mean = box(a)
    peaks = []
    for distance in (32,48):
        best = np.zeros_like(a[CENTRE])
        for pair in endpoints(mean, distance, average=True):
            np.maximum(best, pair, out=best)
        peaks.append(best)
    diffuse_map = diffuse(a)
    centre = .5*(a[CENTRE]+mean(8))
    along = .5*centre+.25*(peaks[0]+peaks[1])
    soft = .5*(diffuse_map.astype("f4")/256+along)
    byte = np.floor(a+.5).astype("u1")
    original = encode(a[CENTRE])
    # Only lower isolated peaks. Avoid wrapping the sum of two uint16 scores.
    checked = ((original.astype("u4")+np.minimum(original,both))//2).astype("<u2")
    return dict(original=original, diffuse=diffuse_map,
                sensitive=ordinary(byte[None])["sensitive"],
                along=encode(soft), continuity=both, checked=checked)
