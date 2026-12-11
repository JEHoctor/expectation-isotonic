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
E=fine.edges
for it in range(7):
    _, pm = _sweep(s,f,log_uniform(fine.z),fine,lo,hi)
    le=np.array([x[0] if a>0 else -np.inf for x,a in zip(pm,lo)]); he=np.array([x[-1] if b<M else -np.inf for x,b in zip(pm,hi)])
    bl=np.flatnonzero(le>-15); bh=np.flatnonzero(he>-15)
    print(it,"win",np.mean(hi-lo).round(1),"fail lo",len(bl),bl[:4],"fail hi",len(bh),bh[:4])
    for i in list(bl[:2])+list(bh[:2]):
        print("    i",i,"z",E[lo[i]].round(2),E[hi[i]].round(2),"head",np.round(pm[i][:4],1),"tail",np.round(pm[i][-4:],1), "widths", np.round(np.diff(E[hi[i]-4:hi[i]+1]),3))
    lo,hi=_adjust(pm,lo,hi,E,15)
