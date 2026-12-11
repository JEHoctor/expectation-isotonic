import numpy as np
from fastgrid import *
from fastgrid import _sweep, _windows
rng = np.random.default_rng(0)
n=1000; p = np.sort(rng.random(n) ** 3); y = (rng.random(n) < p).astype(float); s,f=y,1-y
fine = Grid(make_edges(log_uniform, n, per_panel=3, coarse=0.5, zmax=40), 10); M=fine.z.shape[0]
z0=np.zeros(n,dtype=np.int64)
rough = Grid(make_edges(log_uniform, n, per_panel=12, coarse=0.5, zmax=40), 8)
_, rm = _sweep(s,f,log_uniform(rough.z),rough,z0,np.full(n,rough.z.shape[0]))
pad=np.full(n,8)
lo,hi=_windows(rough,rm,z0,fine,30,pad,pad.copy())
_, pm = _sweep(s,f,log_uniform(fine.z),fine,lo,hi)
le=np.array([x[0] if a>0 else -np.inf for x,a in zip(pm,lo)]); he=np.array([x[-1] if b<M else -np.inf for x,b in zip(pm,hi)])
for name,e in (("lo",le),("hi",he)):
    bad=np.flatnonzero(e>-25); print(name, len(bad), bad[:8], np.round(e[bad[:8]],1))
    for i in bad[:3]:
        print("  i",i,"y",y[i],"window z",fine.edges[lo[i]].round(3),fine.edges[hi[i]].round(3),"pm head/tail",np.round(pm[i][:4],1),np.round(pm[i][-4:],1))
