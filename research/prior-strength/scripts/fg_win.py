import sys, time, numpy as np
from fastgrid import *
rng = np.random.default_rng(0)
n=int(sys.argv[1]); p = np.sort(rng.random(n) ** 3); y = (rng.random(n) < p).astype(float); s,f=y,1-y
fine = Grid(make_edges(log_uniform, n, per_panel=3, coarse=0.5, zmax=40), 10)
M=fine.z.shape[0]; z0=np.zeros(n,dtype=np.int64)
t=time.time(); mtrue, pmt = posterior_mean(s,f,log_uniform,windowed=False,return_info=True); print("full", time.time()-t)
# true z-ranges with log mass > -30 on fine
from fastgrid import _sweep
_, pm = _sweep(s,f,log_uniform(fine.z),fine,z0,np.full(n,M))
tl=np.array([fine.edges[np.flatnonzero(x>-30)[0]] for x in pm]); th=np.array([fine.edges[np.flatnonzero(x>-30)[-1]+1] for x in pm])
for pp,q,co in ((6,8,1.0),(12,8,1.0),(24,6,2.0),(12,6,1.0)):
    r=Grid(make_edges(log_uniform,n,per_panel=pp,coarse=co,zmax=40),q); Mr=r.z.shape[0]
    t=time.time(); _, pr=_sweep(s,f,log_uniform(r.z),r,z0,np.full(n,Mr)); tt=time.time()-t
    rl=np.array([r.edges[np.flatnonzero(x>-40)[0]] for x in pr]); rh=np.array([r.edges[np.flatnonzero(x>-40)[-1]+1] for x in pr])
    print(pp,q,co,f"{tt:.1f}s","miss lo",(rl>tl).sum(),"miss hi",(rh<th).sum(), "worst", (rl-tl).max(), (th-rh).max())
