"""Read-only validation shared by input adapters and the routed CT kernels."""
import numpy as np


def check(images):
    if len(images)==0 or len(images[0].shape) != 2 or min(images[0].shape) < 1:
        raise ValueError("Expected nonempty two-dimensional rasters")
    for image in images:
        if image.shape != images[0].shape or image.dtype != np.dtype("u1"):
            raise ValueError("Require aligned uint8 maps with equal height and width")
