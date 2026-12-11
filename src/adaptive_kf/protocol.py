"""Ordinal split and offline matched-budget baselines; no data or GT loading."""
from .policy import integer, BOOTSTRAP_N

def make_split(n):
    if not integer(n,108):raise ValueError('at least108 source frames required')
    selected=[j*(n-1)//107 for j in range(108)]
    return {'schema':1,'input_ids':[x for j,x in enumerate(selected) if j%9!=8],
            'holdout_ids':[x for j,x in enumerate(selected) if j%9==8]}

def uniform_ids(n,k):
    if not integer(n,BOOTSTRAP_N) or not integer(k,BOOTSTRAP_N) or k>n:raise ValueError('invalid n/k')
    if k==BOOTSTRAP_N:return list(range(BOOTSTRAP_N))
    if k==5:return list(range(5))
    return list(range(4))+[4+j*(n-5)//(k-5) for j in range(k-4)]
