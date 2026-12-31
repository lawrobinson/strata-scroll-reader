"""Reproducible toy maps for exercising the interface without distributing scan data."""
import numpy as np


def demo_maps():
    y, x = np.mgrid[:512, :512].astype("f4")
    rng = np.random.default_rng(314)
    image = 39 + 12*np.sin(.16*y + np.sin(x/77)) + 5*np.sin(.6*x)
    for cy in (149, 265, 372):
        for cx in (117, 209, 313, 399):
            u, v = x-cx, y-cy
            r = np.hypot(u+.11*v, .76*v)
            image += rng.uniform(70, 145)*np.exp(-((r-23)/4.5)**2)*(u<17)
            image += 95*np.exp(-((u-21)/4)**2)*(np.abs(v)<34)
    return np.stack([np.clip(image+rng.normal(0,s,image.shape),0,255).astype("u1")
                     for s in (15, 19, 22)])
