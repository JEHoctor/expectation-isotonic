import sys
import numpy as np
from numpy.random import RandomState
from expectation_isotonic.sampling import GibbsSampler

out = {}
for n in (1, 4, 5, 50):
    for inc in (True, False):
        shapes = RandomState(n)
        alpha, beta = shapes.uniform(1, 6, n), shapes.uniform(1, 6, n)
        points = np.sort(shapes.uniform(size=(3, n)), axis=1)
        if not inc:
            points = points[:, ::-1]
        out[f"{n}_{inc}"] = GibbsSampler().build(alpha, beta, RandomState(7), increasing=inc).sample(points, 20)
np.savez(sys.argv[1], **out)
