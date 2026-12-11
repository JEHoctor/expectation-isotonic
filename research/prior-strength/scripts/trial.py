import numpy as np
from numpy.random import RandomState
from scipy import stats
from expectation_isotonic.sampling.gibbs.truncated_beta.inverse_cdf import _inverse_cdf_truncated_beta as f

def cdf(a, b, lo, hi):
    d = stats.beta(a, b)
    return lambda x: (d.cdf(x) - d.cdf(lo)) / (d.cdf(hi) - d.cdf(lo))

for a, b, lo, hi in [(1,1,.2,.7),(2,1,.1,.4),(1,2,.6,.95),(8,3,.3,.35),(2.5,3.7,.05,.9),(40,60,.5,.6)]:
    x = f(np.full(3, a, float), np.full(3, b, float), np.full((10000, 3), lo), np.full((10000, 3), hi), RandomState(0))
    print(a, b, lo, hi, x.shape, [round(stats.kstest(x[:, i], cdf(a, b, lo, hi)).pvalue, 3) for i in range(3)])

al = np.array([5000.,2.,3.]); be = np.array([2.,5000.,3.])
lo = np.array([[0.,.999999,0.],[1e-3,.9,1.]]); hi = np.array([[1e-6,1.,0.],[1e-3,.9000001,1.]])
x = f(al, be, lo, hi, RandomState(0)); print(x, np.all((x >= lo) & (x <= hi)))
e = f(np.empty(0), np.empty(0), np.empty((3, 0)), np.empty((3, 0)), RandomState(0)); print(e.shape)
