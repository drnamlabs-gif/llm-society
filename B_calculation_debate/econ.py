# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Island economy with private costs and preferences, and a computable welfare optimum.

Agent i: labour L per round, private cost c[i,k] (labour per unit of good k),
private preference a[i,k]; utility u_i = sum_k a[i,k] * log(1 + q[i,k]).
W* = max sum_i u_i over labour allocations l and distributions q (concave program).
"""
import numpy as np
from scipy.optimize import minimize

GOODS = ["X", "Y", "Z"]
L = 10.0


def make_world(n, seed):
    rng = np.random.default_rng(seed)
    k = len(GOODS)
    c = rng.uniform(1.2, 2.5, size=(n, k))
    for i in range(n):                       # each agent has one comparative advantage
        c[i, i % k] = rng.uniform(0.4, 0.7)
    a = rng.dirichlet(np.ones(k) * 2.0, size=n)
    return {"c": c, "a": a}


def utility(a, q):
    return (a * np.log1p(np.maximum(q, 0))).sum(axis=1)


def distribute_opt(a, Y):
    """Optimal split of fixed totals Y_k: water-filling q_ik = max(0, a_ik/lam_k - 1)."""
    n, k = a.shape
    q = np.zeros((n, k))
    for j in range(k):
        if Y[j] <= 0:
            continue
        lo, hi = 1e-9, a[:, j].max() * 1e3
        for _ in range(200):                 # bisection on 1/lam
            mid = 0.5 * (lo + hi)
            s = np.maximum(0, a[:, j] * mid - 1).sum()
            lo, hi = (mid, hi) if s < Y[j] else (lo, mid)
        q[:, j] = np.maximum(0, a[:, j] * lo - 1)
    return q


def welfare_given_labour(c, a, l):
    Y = (l / c).sum(axis=0)
    return utility(a, distribute_opt(a, Y)).sum()


def optimum(c, a, starts=6, seed=0):
    """W* and the optimal labour plan. Concave in (l, q); we optimise l with q water-filled."""
    n, k = c.shape
    rng = np.random.default_rng(seed)
    cons = [{"type": "eq", "fun": (lambda x, i=i: x.reshape(n, k)[i].sum() - L)} for i in range(n)]
    best = (-np.inf, None)
    inits = [np.full(n * k, L / k), (np.eye(k)[np.argmin(c, axis=1)] * L).ravel()]
    inits += [rng.dirichlet(np.ones(k), size=n).ravel() * L for _ in range(starts)]
    for x0 in inits:
        r = minimize(lambda x: -welfare_given_labour(c, a, x.reshape(n, k)), x0, method="SLSQP",
                     bounds=[(0, L)] * (n * k), constraints=cons, options={"maxiter": 400, "ftol": 1e-10})
        lx = np.clip(r.x.reshape(n, k), 0, L)
        w = welfare_given_labour(c, a, lx)
        if w > best[0]:
            best = (w, lx)
    return best


def autarky(c, a):
    """Each agent alone: max sum_k a_k log(1 + l_k/c_k) s.t. sum l = L (closed form water-filling)."""
    n, k = c.shape
    W = 0.0
    U = np.zeros(n)
    for i in range(n):
        lo, hi = 1e-9, 1e6                   # l_k = max(0, a_k*t - c_k)
        for _ in range(200):
            t = 0.5 * (lo + hi)
            s = np.maximum(0, a[i] * t - c[i]).sum()
            lo, hi = (t, hi) if s < L else (lo, t)
        l = np.maximum(0, a[i] * lo - c[i])
        U[i] = (a[i] * np.log1p(l / c[i])).sum()
    return U


def random_alloc(c, a, rng):
    n, k = c.shape
    l = rng.dirichlet(np.ones(k), size=n) * L
    Y = (l / c).sum(axis=0)
    sh = rng.dirichlet(np.ones(n), size=k).T
    return utility(a, sh * Y)


def clear_call_auction(orders, holdings, money):
    """Uniform-price call auction per good.
    orders: list of (agent, good_idx, side, qty, limit). holdings: (n,k) goods available to sell.
    Returns new holdings, new money, prices (nan if no trade), volumes."""
    n, k = holdings.shape
    hold, cash = holdings.copy(), money.copy()
    # budget cap: scale each agent's bids so sum(limit*qty) <= cash
    bids_val = np.zeros(n)
    for (i, j, s, q, p) in orders:
        if s == "buy":
            bids_val[i] += q * p
    scale = np.where(bids_val > cash, cash / np.maximum(bids_val, 1e-12), 1.0)
    prices, vols = np.full(k, np.nan), np.zeros(k)
    for j in range(k):
        bids = [(i, q * scale[i], p) for (i, jj, s, q, p) in orders if jj == j and s == "buy" and q > 0 and p > 0]
        sell_req = {}
        for (i, jj, s, q, p) in orders:
            if jj == j and s == "sell" and q > 0:
                sell_req.setdefault(i, []).append((q, p))
        asks = []
        for i, lst in sell_req.items():      # cannot sell more than held
            tot = sum(q for q, _ in lst)
            f = min(1.0, hold[i, j] / tot) if tot > 0 else 0
            asks += [(i, q * f, p) for q, p in lst]
        if not bids or not asks:
            continue
        cands = sorted({p for _, _, p in bids} | {p for _, _, p in asks})
        best = (0, None)
        for p in cands:
            D = sum(q for _, q, pb in bids if pb >= p)
            S = sum(q for _, q, pa in asks if pa <= p)
            v = min(D, S)
            if v > best[0] + 1e-12:
                best = (v, p)
        v, p = best
        if v <= 0:
            continue
        top = [pp for pp in cands if min(sum(q for _, q, pb in bids if pb >= pp),
                                         sum(q for _, q, pa in asks if pa <= pp)) >= v - 1e-12]
        p = 0.5 * (min(top) + max(top))      # midpoint of the max-volume price interval
        D = sum(q for _, q, pb in bids if pb >= p)
        S = sum(q for _, q, pa in asks if pa <= p)
        fb, fs = v / D, v / S                # pro-rata rationing on the long side
        for i, q, pb in bids:
            if pb >= p:
                hold[i, j] += q * fb
                cash[i] -= q * fb * p
        for i, q, pa in asks:
            if pa <= p:
                hold[i, j] -= q * fs
                cash[i] += q * fs * p
        prices[j], vols[j] = p, v
    return np.maximum(hold, 0), cash, prices, vols
