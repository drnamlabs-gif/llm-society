# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Paper 2 baseline: homo-economicus voting in the Paper 1 economy (N=20). Writes results/abm_vote.json."""
import json, sys, collections
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import abm

OUT = Path(__file__).parent / "results"; OUT.mkdir(exist_ok=True)
BASE = dict(N=20, K0=2.0, owner_frac=0.15, T=10, H=10, vote_noise=0.0, rounds=200)


def one(kw):
    p = abm.P(**{**BASE, **kw})
    h, votes = abm.run(p)
    n_own = max(1, int(round(p.owner_frac * p.N)))
    last = h[-1]
    insts = [x["inst"] for x in h]
    return {**kw, "nonowner_alive": max(last["alive"] - n_own, 0) / (p.N - n_own),
            "frac_inst": np.bincount(insts, minlength=3).tolist(), "final_inst": insts[-1],
            "first_vote": votes[0]["winner"] if votes else None,
            "c_nonowner": float(np.mean([x["c_nonowner"] for x in h[-20:]])),
            "gini_wealth": float(np.mean([x["gini_wealth"] for x in h[-20:]])),
            "votes": [v["winner"] for v in votes]}


if __name__ == "__main__":
    jobs = [dict(alpha=a, decoll=d, weighted=w, eps=e, seed=s)
            for a in [0.0, 1.0, 2.0, 5.0] for d in ["equal", "restore", "permanent"]
            for w in [False, True] for e in [0.2] for s in range(5)]
    with Pool(12) as pool:
        res = pool.map(one, jobs)
    json.dump(res, open(OUT / "abm_vote.json", "w"))
    g = collections.defaultdict(list)
    for r in res:
        g[(r["alpha"], r["decoll"], r["weighted"])].append(r)
    for k in sorted(g):
        v = g[k]
        print("alpha=%g %-9s weighted=%d alive=%.2f final=%s seq=%s" % (k[0], k[1], k[2],
              np.mean([x["nonowner_alive"] for x in v]), collections.Counter(abm.INST[x["final_inst"]] for x in v).most_common(2),
              "".join("LTC"[abm.INST.index(w)] for w in v[0]["votes"])))
