import sys, time, numpy as np
sys.path.insert(0, "/tmp/claude-1000/s/517388364333/scratchpad")
from fastgrid import posterior_mean, log_uniform
from expectation_isotonic_dev.forward_backward import posterior_mean as exact
rng = np.random.default_rng(0)
for n in [int(a) for a in sys.argv[1].split(",")]:
    p = np.sort(rng.random(n) ** 3)
    y = (rng.random(n) < p).astype(float)
    t = time.time(); ex = exact(1 + y, 2 - y); te = time.time() - t
    for pp, q in [tuple(map(float, c.split(":"))) for c in sys.argv[2].split(",")]:
        t = time.time(); m, info = posterior_mean(y, 1 - y, log_uniform, per_panel=pp, q=int(q), return_info=True); tg = time.time() - t
        print(f"n={n} per_panel={pp} q={int(q)} max={np.abs(m-ex).max():.1e} exact {te:.1f}s grid {tg:.1f}s {info}", flush=True)
