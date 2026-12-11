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
lo,hi=_windows(rough,rm,z0,fine,30,pad,pad.copy())
full=[np.zeros(M)]*n
for it in range(5):
    _, pm = _sweep(s,f,log_uniform(fine.z),fine,lo,hi)
    le=np.array([x[0] if a>0 else -np.inf for x,a in zip(pm,lo)]); he=np.array([x[-1] if b<M else -np.inf for x,b in zip(pm,hi)])
    bl=np.flatnonzero(le>-25); bh=np.flatnonzero(he>-25)
    print(it, "fail lo",len(bl),bl[:5],"fail hi",len(bh),bh[:5], "mean window", np.mean(hi-lo))
    for i in list(bl[:2])+list(bh[:2]):
        print("   i",i,lo[i],hi[i],"win head",np.round(pm[i][:3],1),"tail",np.round(pm[i][-3:],1),"| full at those panels",np.round(full[i][lo[i]:lo[i]+3],1),np.round(full[i][hi[i]-3:hi[i]],1))
    lo,hi=_adjust(pm,lo,hi,M,25)
    print("   edges max", le.max().round(1), he.max().round(1))
