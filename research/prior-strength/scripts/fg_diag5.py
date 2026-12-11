import numpy as np
from fastgrid import *
from fastgrid import _sweep, _windows, _adjust
rng = np.random.default_rng(0)
n=3000; p = np.sort(rng.random(n) ** 3); y = (rng.random(n) < p).astype(float); s,f=y,1-y
fine = Grid(make_edges(log_uniform, n, per_panel=3, coarse=0.5, zmax=40), 10); M=fine.z.shape[0]
z0=np.zeros(n,dtype=np.int64)
rough = Grid(make_edges(log_uniform, n, per_panel=12, coarse=0.5, zmax=40), 8)
_, rm = _sweep(s,f,log_uniform(rough.z),rough,z0,np.full(n,rough.z.shape[0]))
pad=np.full(n,8)
lo,hi=_windows(rough,rm,z0,fine,25,pad,pad.copy())
E=fine.edges; watch=None
for it in range(5):
    _, pm = _sweep(s,f,log_uniform(fine.z),fine,lo,hi)
    he=np.array([x[-1] if b<M else -np.inf for x,b in zip(pm,hi)])
    bh=np.flatnonzero(he>-15)
    if watch is None and len(bh): watch=bh[0]
    i=watch
    print(it,"nfail",len(bh),"watch",i,"hi",hi[i],"tail",np.round(pm[i][-6:],1), "max idx", np.argmax(pm[i]), "size", pm[i].size)
    lo,hi=_adjust(pm,lo,hi,E,15)
