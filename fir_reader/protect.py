"""An ordering constraint for one-map refinement. No labels or fitted thresholds."""
import numpy as np

SCALE=256
CEILING=255*SCALE
BOUNDARY=128*SCALE


def supported(original, context):
    """Add half of positive contextual evidence only. Never demote an existing call."""
    if original.shape != context.shape or original.dtype != np.uint16 or context.dtype != np.uint16:
        raise ValueError("Expected aligned uint16 scores")
    if np.any(original > CEILING) or np.any(context > CEILING):
        raise ValueError("Scores exceed the FIR range")
    # Take the maximum before unsigned subtraction. The sum cannot exceed context or original.
    return original + (np.maximum(original, context) - original) // 2


def protected(original,context):
    """Keep high input bytes in order. Below midscale, limit context to the weak band."""
    if original.shape != context.shape or original.dtype != np.uint16 or context.dtype != np.uint16:
        raise ValueError("Expected aligned uint16 scores")
    if np.any(original%SCALE) or np.any(original>CEILING) or np.any(context>CEILING):
        raise ValueError("Expected an original byte × 256 and a valid FIR score")
    # Above midscale only the spare low byte changes. Saturated pixels stay tied.
    high=np.minimum(original+context//SCALE,CEILING)
    # The average fits uint16 because we clamp both arrays before adding.
    low=(np.minimum(original,BOUNDARY-1)+np.minimum(context,BOUNDARY-1))//2
    return np.where(original>=BOUNDARY,high,low).astype("<u2")
