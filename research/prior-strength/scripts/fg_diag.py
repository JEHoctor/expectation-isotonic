import numpy as np, time
from fastgrid import *
from fastgrid import _sweep, _windows
rng = np.random.default_rng(0)
n=8400; p = np.sort(rng.random(n) ** 3); y = (rng.random(n) < p).astype(float); s,f=y,1-y
fine = Grid(make_edges(log_uniform, n, per_panel=3, coarse=0.5, zmax=40), 10); M=fine.z.shape[0]
z0=np.zeros(n,dtype=np.int64)
_, pm = _sweep(s,f,log_uniform(fine.z),fine,z0,np.full(n,M))
tl=np.array([np.flatnonzero(x>-30)[0] for x in pm]); th=np.array([np.flatnonzero(x>-30)[-1]+1 for x in pm])
w=th-tl; print("true -30 support in panels: median",np.median(w),"max",w.max(), "monotone-hull mean", np.mean(np.maximum.accumulate(th)-np.minimum.accumulate(tl[::-1])[::-1]))
rough = Grid(make_edges(log_uniform, n, per_panel=24, coarse=2, zmax=40), 6)
_, rm = _sweep(s,f,log_uniform(rough.z),rough,z0,np.full(n,rough.z.shape[0]))
lo,hi=_windows(rough,rm,z0,fine,40,1.0)
bad_lo=np.flatnonzero(lo>tl); bad_hi=np.flatnonzero(hi<th)
print("window mean",np.mean(hi-lo),"miss lo",bad_lo[:10],len(bad_lo),"miss hi",bad_hi[:10],len(bad_hi))
print("true z support at misses", fine.edges[th[bad_hi[:5]]] if len(bad_hi) else None, "window hi", fine.edges[hi[bad_hi[:5]]] if len(bad_hi) else None)
print("rough vs fine means at end", np.round(_[-5:],4))
