# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Paper 1 sweeps (laissez-faire, no voting). Writes results/*.json next to this file.

E0  threshold window: fine alpha grid near alpha*, 2000 rounds, 10 seeds
E1  baseline phase diagrams: alpha x satiation and alpha x owner share, 600 rounds, 10 seeds
E2  relaxations: ell x owner_spend x glut x alpha, 600 rounds, 20 seeds
"""
import json, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import abm

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)


def one(kw):
    p = abm.P(T=0, **kw)
    h, _ = abm.run(p)
    n_own = max(1, int(round(p.owner_frac * p.N)))
    n_non = p.N - n_own
    last = h[-1]
    first_fail = next((x["t"] for x in h if x["alive"] < p.N), None)
    tail = h[-50:]
    return {**kw, "nonowner_alive": max(last["alive"] - n_own, 0) / n_non, "first_fail": first_fail,
            "labour_share": float(np.mean([x["labour_share"] for x in tail])),
            "c_nonowner": float(np.mean([x["c_nonowner"] for x in tail])),
            "unsold": float(np.mean([x["unsold"] for x in tail])), "K": last["K"]}


def run_all(name, jobs):
    t0 = time.time()
    with Pool(12) as pool:
        res = pool.map(one, jobs, chunksize=4)
    json.dump(res, open(OUT / f"{name}.json", "w"))
    print(f"{name}: {len(res)} runs in {time.time() - t0:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    which = sys.argv[1:] or ["E0", "E1", "E2"]
    if "E0" in which:
        al = [0.30, 0.32, 0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.40, 0.41, 0.42, 0.43, 0.44, 0.46, 0.48, 0.5, 0.6]
        run_all("E0_window", [dict(alpha=a, rounds=2000, seed=s) for a in al for s in range(10)])
    if "E1" in which:
        al = [0.1, 0.25, 0.4, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10]
        jobs = [dict(alpha=a, c_max=c, rounds=600, seed=s) for c in [1.2, 1.5, 2, 3, 5, 10, 30] for a in al for s in range(10)]
        jobs += [dict(alpha=a, owner_frac=o, rounds=600, seed=s) for o in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.9] for a in al for s in range(10)]
        run_all("E1_phase", jobs)
    if "E2" in which:
        al = [0.25, 0.5, 1, 2, 5, 10]
        jobs = [dict(alpha=a, ell=l, owner_spend=o, glut=g, rounds=600, seed=s)
                for l in [0.0, 0.1, 0.3, 1.0] for o in [False, True] for g in ["prorata", "machine_first"]
                for a in al for s in range(20)]
        run_all("E2_relax", jobs)
