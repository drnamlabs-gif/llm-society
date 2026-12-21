# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Automation ABM: Marx vs Musk vs Meltzer-Richard vs technofeudalism, homo-economicus baseline.

One good, money, machines. Each alive agent works 1 unit of labour -> 1 unit of good.
Each machine makes alpha units with no labour. Owners divert a share s of machine output into new
machines (kappa goods per machine); machines depreciate at delta.
Market: sticky price p; agents spend a fraction beta of money, capped at satiation c_max units.
If demand < supply the excess is unsold (realisation gap); if demand > supply buyers are rationed.
Agent fails after `fail_k` consecutive rounds consuming below c_min.

Institutions (voted every T rounds; each agent votes for the one that maximises its OWN
sum_t log(0.1 + c_t) over the next H rounds, computed by exact counterfactual simulation):
  0 laissez-faire
  1 tax tau on machine revenue, paid out equally to all alive agents (UBI / "universal high income")
  2 collective ownership: all machines pooled, machine revenue shared equally, machine output
    scaled by (1 - eps) (calculation/incentive loss), collective reinvests at the same s.
Voting rule: one agent one vote, or votes weighted by wealth (money + machine value).
"""
import copy, json, sys
from dataclasses import dataclass, asdict
import numpy as np

INST = ["laissez-faire", "tax+UBI", "collective"]


@dataclass
class P:
    N: int = 100
    alpha: float = 5.0          # goods per machine per round (automation knob)
    K0: float = 10.0            # initial machines
    owner_frac: float = 0.1     # share of agents who own all initial machines
    s: float = 0.3              # share of machine output reinvested
    kappa: float = 5.0          # goods per new machine
    delta: float = 0.02         # depreciation
    payback: int = 20           # invest only if a machine repays kappa within this many rounds
    beta: float = 0.6           # share of money spent per round
    c_min: float = 0.6
    c_max: float = 3.0
    fail_k: int = 10
    lam: float = 0.3            # price adjustment speed
    tau: float = 0.5
    eps: float = 0.2            # efficiency loss under collective ownership
    T: int = 5                  # rounds between votes
    H: int = 20                 # voting horizon
    vote_noise: float = 0.05
    weighted: bool = False      # wealth-weighted votes
    decoll: str = "equal"       # leaving collective ownership: "equal" split / "restore" to former owners / "permanent"
    rounds: int = 300
    # Paper 1 relaxations (defaults reproduce the baseline exactly)
    ell: float = 0.0            # A1: workers needed per machine (0 = full automation); wage = current price
    owner_spend: bool = False   # A2: owners spend surplus money above a buffer on services bought from non-owners
    buffer_rounds: float = 10.0 # A2: buffer = buffer_rounds * p * c_max
    glut: str = "prorata"       # A3: "prorata" or "machine_first" (zero-marginal-cost output sells first)
    seed: int = 0


class World:
    def __init__(self, p: P):
        self.p = p
        rng = np.random.default_rng(p.seed)
        self.rng = rng
        n = p.N
        self.m = rng.uniform(5, 15, n)
        self.k = np.zeros(n)
        own = rng.choice(n, max(1, int(round(p.owner_frac * n))), replace=False)
        self.k[own] = p.K0 / len(own)
        self.owner = np.zeros(n, bool); self.owner[own] = True
        self.Kc = 0.0
        self.k_held = self.k.copy()
        self.alive = np.ones(n, bool)
        self.below = np.zeros(n, int)
        self.price = 1.0
        self.inst = 0
        self.t = 0
        self.fsell = 1.0                               # last round's sell-through

    def set_inst(self, new):
        if new == self.inst:
            return
        if self.inst == 2 and self.p.decoll == "permanent":
            return                                     # collective ownership cannot be undone
        if new == 2:                                   # pool all machines, remember who held them
            held = self.k.copy()
            if held.sum() > 0:
                self.k_held = held
            self.Kc += self.k.sum(); self.k[:] = 0
        elif self.inst == 2:                           # de-collectivise
            a = self.alive
            if self.p.decoll == "restore" and (self.k_held * a).sum() > 0:
                share = self.k_held * a
                self.k += self.Kc * share / share.sum()
            else:                                      # "equal": split among alive agents
                self.k[a] += self.Kc / a.sum()
            self.Kc = 0.0
        self.inst = new

    def step(self):
        p, a = self.p, self.alive
        n_alive = a.sum()
        if n_alive == 0:
            return {"c": np.zeros(p.N), "S": 0.0, "D": 0.0, "unsold": 0.0, "lab_rev": 0.0, "mach_rev": 0.0,
                    "employed": 0.0, "services": 0.0}
        price = self.price
        eff = (1 - p.eps) if self.inst == 2 else 1.0
        workers = a & (self.k <= 0)                              # agents without private machines
        n_w = workers.sum()
        # A1: machines need ell workers each, paid a wage equal to the current price of one unit
        need = p.ell * (self.k.sum() + self.Kc)
        run_ok = (p.alpha * self.fsell > p.ell) if p.ell > 0 else True     # operating a machine pays the wage
        hired = min(need, n_w) if (run_ok and need > 0) else 0.0
        op = (hired / need if need > 0 else 0.0) if p.ell > 0 else 1.0     # share of machines staffed
        if p.ell > 0 and not run_ok:
            op = 0.0
        e = hired / n_w if n_w > 0 else 0.0                                # employment share of each worker
        wage = price
        # production
        mach_out_i = p.alpha * self.k * a * op
        mach_out_c = p.alpha * self.Kc * eff * op
        margin = p.alpha * self.fsell - p.ell                              # net goods per machine per round
        s_eff = p.s if margin * p.payback >= p.kappa else 0.0
        inv_i, inv_c = s_eff * mach_out_i, s_eff * mach_out_c
        # demand for goods
        want = np.where(a, np.minimum(p.beta * self.m / price, p.c_max), 0.0)
        D = want.sum()
        # A2: owners buy services from workers with money above a buffer
        Z = 0.0
        u = 0.0
        if p.owner_spend and n_w > 0:
            buf = p.buffer_rounds * price * p.c_max
            spare = np.where(a & ~workers, np.maximum(0.0, self.m - want * price - buf), 0.0)
            Z_want = p.beta * spare
            u = min(1.0 - e, Z_want.sum() / (price * n_w)) if Z_want.sum() > 0 else 0.0   # labour units per worker
            Z = u * price * n_w
            scale = Z / Z_want.sum() if Z_want.sum() > 0 else 0.0
            self.m -= Z_want * scale
        # supply
        lab_goods = np.where(a, 1.0, 0.0) - np.where(workers, e + u, 0.0)
        mach_goods = mach_out_i - inv_i
        S_L, S_M = lab_goods.sum(), mach_goods.sum() + (mach_out_c - inv_c)
        S = S_L + S_M
        sold = min(S, D)
        if p.glut == "machine_first":
            sold_M = min(S_M, sold)
            phi_M = sold_M / S_M if S_M > 0 else 0.0
            phi_L = (sold - sold_M) / S_L if S_L > 0 else 0.0
        else:
            phi_M = phi_L = sold / S if S > 0 else 0.0
        c = want * (sold / D if D > 0 else 0.0)
        self.fsell = phi_M if S_M > 0 else (sold / S if S > 0 else 0.0)
        self.m -= c * price
        # incomes
        lab_rev_i = lab_goods * phi_L * price
        wage_i = np.where(workers, e * wage, 0.0)
        serv_i = np.where(workers, u * price, 0.0)
        mach_rev_i = mach_goods * phi_M * price
        wage_bill = hired * wage
        own_share = (self.k * a) / max((self.k * a).sum(), 1e-12) if self.k.sum() > 0 else np.zeros(p.N)
        mach_net_i = mach_rev_i - own_share * wage_bill * (self.k.sum() / max(self.k.sum() + self.Kc, 1e-12))
        rev_c = (mach_out_c - inv_c) * phi_M * price - wage_bill * (self.Kc / max(self.k.sum() + self.Kc, 1e-12))
        income = lab_rev_i + wage_i + serv_i + mach_net_i
        if self.inst == 1:
            tax = p.tau * np.maximum(mach_net_i, 0)
            income = income - tax + a * tax.sum() / n_alive
        if self.inst == 2:
            income = income + a * rev_c / n_alive
        self.m += income
        lab_inc = (lab_rev_i + wage_i + serv_i).sum()
        cap_inc = mach_net_i.sum() + rev_c
        # capital accumulation
        self.k = (self.k + inv_i / p.kappa) * (1 - p.delta)
        self.Kc = (self.Kc + inv_c / p.kappa) * (1 - p.delta)
        # survival
        self.below = np.where(a & (c < p.c_min), self.below + 1, 0)
        dead = a & (self.below >= p.fail_k)
        self.alive = a & ~dead
        self.k[dead] = 0; self.m[dead] = 0
        # sticky price
        self.price = float(price * (1 + p.lam * np.clip((D - S) / max(S, 1e-9), -1, 1)))
        # the model is homogeneous of degree zero in nominal units: rescale money instead of flooring the price
        if self.price < 1e-3 or self.price > 1e3:
            self.m /= self.price
            self.price = 1.0
        self.t += 1
        return {"c": c, "S": S, "D": D, "unsold": 1 - (sold / S if S else 0), "lab_rev": lab_inc,
                "mach_rev": cap_inc, "employed": hired, "services": u * n_w}

    def wealth(self):
        return self.m + (self.k * self.p.kappa * self.price)

    def counterfactual_utility(self, inst):
        w = copy.deepcopy(self)
        w.set_inst(inst)
        U = np.zeros(self.p.N)
        for _ in range(self.p.H):
            r = w.step()
            U += np.log(0.1 + r["c"])
        return U

    def counterfactual_consumption(self, inst):
        """Mean consumption per round of each agent over the next H rounds if `inst` is adopted now."""
        w = copy.deepcopy(self)
        w.set_inst(inst)
        C = np.zeros(self.p.N)
        for _ in range(self.p.H):
            C += w.step()["c"]
        return C / self.p.H

    def selfish_choice(self):
        """Each agent's utility-maximising institution (exact counterfactual), no noise."""
        U = np.stack([self.counterfactual_utility(j) for j in range(3)], axis=1)
        return U.argmax(1), U

    def vote(self):
        p, a = self.p, self.alive
        U = np.stack([self.counterfactual_utility(j) for j in range(3)], axis=1)
        choice = U.argmax(1)
        noise = self.rng.random(p.N) < p.vote_noise
        choice = np.where(noise, self.rng.integers(0, 3, p.N), choice)
        wts = np.where(a, self.wealth() if p.weighted else 1.0, 0.0)
        tally = np.array([wts[choice == j].sum() for j in range(3)])
        return int(tally.argmax()), tally / max(tally.sum(), 1e-12)


def gini(x):
    x = np.sort(np.asarray(x, float))
    if x.sum() <= 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def run(p: P, log_every=1, record=False):
    w = World(p)
    hist, votes = [], []
    for t in range(p.rounds):
        if p.T > 0 and t > 0 and t % p.T == 0:
            new, share = w.vote()
            votes.append({"t": t, "winner": INST[new], "share": share.round(3).tolist()})
            w.set_inst(new)
        r = w.step()
        a = w.alive
        non = a & ~w.owner
        if t % log_every == 0:
            hist.append({"t": t, "inst": w.inst, "price": w.price, "S": r["S"], "unsold": r["unsold"],
                         "labour_share": r["lab_rev"] / max(r["lab_rev"] + r["mach_rev"], 1e-12),
                         "K": float(w.k.sum() + w.Kc), "alive": int(a.sum()),
                         "gini_c": gini(r["c"][a]), "gini_wealth": gini(w.wealth()[a]),
                         "c_nonowner": float(r["c"][non].mean()) if non.any() else 0.0,
                         "c_owner": float(r["c"][a & w.owner].mean()) if (a & w.owner).any() else 0.0})
            if record:
                hist[-1]["c_vec"] = np.asarray(r["c"], float).copy()
                hist[-1]["m_real"] = (w.m / w.price).copy()
                hist[-1]["alive_vec"] = w.alive.copy()
                hist[-1]["owner_vec"] = w.owner.copy()
    return hist, votes


if __name__ == "__main__":
    kw = {}
    for arg in sys.argv[1:]:
        key, val = arg.split("=")
        kw[key] = type(getattr(P, key))(val) if not isinstance(getattr(P, key), bool) else val in ("1", "True", "true")
    p = P(**kw)
    hist, votes = run(p)
    for v in votes:
        print(v)
    for h in hist[::25] + [hist[-1]]:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in h.items()})
    with open(f"run_{'_'.join(sys.argv[1:]) or 'default'}.json", "w") as f:
        json.dump({"params": asdict(p), "hist": hist, "votes": votes}, f)
