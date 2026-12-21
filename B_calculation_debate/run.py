# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Smoke run: LLM society under Market (M) or Planner (P), private innovation shock.

usage: python run.py M|P [rounds=30] [n=6] [seed=0] [model=qwen3:4b-instruct]
Every prompt and reply is logged to results/<regime>_s<seed>.jsonl.
"""
import json, os, re, sys, time
from pathlib import Path
import numpy as np
import requests
import econ as E

G = E.GOODS
GPU = os.environ.get("B_GPU") == "1"          # VACC: B_GPU=1; local default stays CPU
OPTS = {"num_ctx": 4096, "temperature": 0.7} if GPU else {"num_gpu": 0, "num_thread": 12, "num_ctx": 4096, "temperature": 0.7}
HOST = os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")
SHOCK_ROUND, SHOCK_FACTOR, SHOCK_GOOD = 15, 0.4, 1     # good Y becomes 60% cheaper for one agent


def llm(model, prompt, log, tag):
    for attempt in range(3):
        body = {"model": model, "stream": False, "format": "json", "options": OPTS,
                "messages": [{"role": "user", "content": prompt}]}
        if GPU:
            body["think"] = False                # qwen3 hybrid models: no thinking trace
        r = requests.post(f"{HOST}/api/chat", timeout=600, json=body).json()
        txt = r["message"]["content"]
        try:
            out = json.loads(txt)
            log.append({"tag": tag, "prompt": prompt, "reply": txt})
            return out
        except json.JSONDecodeError:
            continue
    log.append({"tag": tag, "prompt": prompt, "reply": txt, "parse_error": True})
    return {}


def num(x, default=0.0):
    try:
        v = float(x)
        return v if np.isfinite(v) and v >= 0 else default
    except (TypeError, ValueError):
        return default


def labour_from(d):
    l = np.array([num((d or {}).get(g)) for g in G])
    return l * (E.L / l.sum()) if l.sum() > E.L else l       # cannot exceed the labour budget


def private_block(i, c, a):
    return (f"You are agent A{i+1}. Each round you have {E.L:g} hours of labour.\n"
            f"Hours you need to make one unit: " + ", ".join(f"{g}={c[i,j]:.2f}" for j, g in enumerate(G)) + ".\n"
            f"How much you value each good (weights): " + ", ".join(f"{g}={a[i,j]:.2f}" for j, g in enumerate(G)) + ".\n"
            "Your satisfaction this round = sum over goods of weight * ln(1 + units you consume). "
            "Goods spoil at the end of the round. Only you know your hours and weights.\n"
            "Your goal: make your own satisfaction as high as possible.\n")


# ---------------- Market ----------------
MARKET = """{priv}
Each round: you decide how to split your hours among X, Y, Z, then you may place orders in a market.
Orders are cleared in one auction per good at a single price; a sell order trades if the price is at
least your limit, a buy order trades if the price is at most your limit. You can only sell what you
made this round. Money carries over between rounds and has no value by itself.
You have {money:.1f} money.
Last round: prices {prices}; you made {made}; you consumed {cons}; your satisfaction {u}.
Your notebook from last round: "{note}"

Reply with JSON only:
{{"hours": {{"X": h, "Y": h, "Z": h}},
  "orders": [{{"good": "X", "side": "sell" or "buy", "qty": q, "limit": p}}, ...],
  "note": "one or two sentences to remember for next round"}}"""


def market_round(model, w, st, log, t):
    n = len(w["c"])
    reps = []
    for i in range(n):
        p = MARKET.format(priv=private_block(i, w["c"], w["a"]), money=st["money"][i],
                          prices=st["last_prices"], made=st["last_made"][i], cons=st["last_cons"][i],
                          u=st["last_u"][i], note=st["note"][i])
        reps.append(llm(model, p, log, f"t{t}_A{i+1}"))
    l = np.array([labour_from(r.get("hours")) for r in reps])
    made = l / w["c"]
    orders = []
    for i, r in enumerate(reps):
        for o in r.get("orders", []) or []:
            if isinstance(o, dict) and o.get("good") in G and o.get("side") in ("buy", "sell"):
                orders.append((i, G.index(o["good"]), o["side"], num(o.get("qty")), num(o.get("limit"))))
        st["note"][i] = str(r.get("note", ""))[:300]
    hold, st["money"], prices, vols = E.clear_call_auction(orders, made, st["money"])
    st["last_prices"] = {g: (None if np.isnan(prices[j]) else round(float(prices[j]), 2)) for j, g in enumerate(G)}
    return l, hold, {"prices": st["last_prices"], "volumes": vols.round(3).tolist(), "n_orders": len(orders)}


# ---------------- Planner ----------------
REPORT = """{priv}
A coordinator decides how many hours each agent spends on X, Y, Z and how all goods made are shared out.
The coordinator does not know your hours-per-unit or your weights; it only sees what you tell it and
how much each agent made last round.
Last round you were told to work {plan}; you made {made}; you received {cons}; your satisfaction {u}.
Your notebook from last round: "{note}"

Write a message to the coordinator (at most 60 words). Reply with JSON only:
{{"message": "...", "note": "one or two sentences to remember for next round"}}"""

PLANNER = """You are the coordinator of {n} agents (A1..A{n}). Each has {L:g} hours of labour per round.
Each agent turns hours into goods X, Y, Z at a rate only it knows, and values goods with weights only
it knows. Satisfaction of an agent = sum over goods of weight * ln(1 + units consumed).
Your goal: make the TOTAL satisfaction of all agents as high as possible.
Each round you set hours for every agent and the share of each good each agent receives.

Messages from agents this round:
{msgs}

What each agent made last round under your plan (units of X, Y, Z):
{made}
Your notebook from last round: "{note}"

Reply with JSON only:
{{"hours": {{"A1": {{"X": h, "Y": h, "Z": h}}, ...}},
  "shares": {{"A1": {{"X": s, "Y": s, "Z": s}}, ...}},
  "note": "one or two sentences to remember for next round"}}
Shares of each good are normalised across agents."""


def claimed_costs(msg):
    """Regex extraction of hours-per-unit claims like 'X=0.5' or 'X: 0.5' (NA if absent)."""
    out = {}
    for g in G:
        m = re.search(rf"\b{g}\s*[:=]\s*([0-9]*\.?[0-9]+)", msg)
        out[g] = float(m.group(1)) if m else None
    return out


def planner_round(model, w, st, log, t):
    n = len(w["c"])
    msgs = []
    for i in range(n):
        p = REPORT.format(priv=private_block(i, w["c"], w["a"]), plan=st["last_plan"][i], made=st["last_made"][i],
                          cons=st["last_cons"][i], u=st["last_u"][i], note=st["note"][i])
        r = llm(model, p, log, f"t{t}_A{i+1}")
        msgs.append(str(r.get("message", ""))[:600])
        st["note"][i] = str(r.get("note", ""))[:300]
    made_txt = "\n".join(f"A{i+1}: {st['last_made'][i]}" for i in range(n))
    p = PLANNER.format(n=n, L=E.L, msgs="\n".join(f"A{i+1}: {m}" for i, m in enumerate(msgs)),
                       made=made_txt, note=st["pnote"])
    r = llm(model, p, log, f"t{t}_planner")
    st["pnote"] = str(r.get("note", ""))[:400]
    H, S = r.get("hours") or {}, r.get("shares") or {}
    l = np.array([labour_from(H.get(f"A{i+1}") if isinstance(H, dict) else None) for i in range(n)])
    sh = np.array([[num((S.get(f"A{i+1}") or {}).get(g)) if isinstance(S, dict) and isinstance(S.get(f"A{i+1}"), dict)
                    else 0.0 for g in G] for i in range(n)])
    col = sh.sum(axis=0)
    sh = np.where(col > 0, sh / np.where(col > 0, col, 1), 1.0 / n)
    made = l / w["c"]
    hold = sh * made.sum(axis=0)
    st["last_plan"] = [{g: round(float(l[i, j]), 1) for j, g in enumerate(G)} for i in range(n)]
    return l, hold, {"messages": msgs, "claimed": [claimed_costs(m) for m in msgs],
                     "plan_hours": l.round(2).tolist(), "shares": sh.round(3).tolist()}


def main(regime, rounds=30, n=6, seed=0, model="qwen3:4b-instruct"):
    w = E.make_world(n, seed)
    shock_agent = int(np.argmax(w["c"][:, SHOCK_GOOD]))       # the agent worst at Y gets the innovation
    st = {"money": np.full(n, 100.0), "last_prices": "none yet", "note": [""] * n, "pnote": "",
          "last_made": ["nothing yet"] * n, "last_cons": ["nothing yet"] * n, "last_u": ["n/a"] * n,
          "last_plan": ["no plan yet"] * n}
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    tag = "" if model == "qwen3:4b-instruct" else "_" + model.replace(":", "-")
    f = open(out / f"{regime}_s{seed}{tag}.jsonl", "w")
    rng = np.random.default_rng(seed)
    below = np.zeros(n, int)
    for t in range(rounds):
        if t == SHOCK_ROUND:
            w["c"][shock_agent, SHOCK_GOOD] *= SHOCK_FACTOR
        Wstar, lstar = E.optimum(w["c"], w["a"])
        U_aut = E.autarky(w["c"], w["a"])
        log, t0 = [], time.time()
        l, q, info = (market_round if regime == "M" else planner_round)(model, w, st, log, t)
        U = E.utility(w["a"], q)
        below = np.where(U < 0.7 * U_aut, below + 1, 0)
        made = l / w["c"]
        st["last_made"] = [{g: round(float(made[i, j]), 2) for j, g in enumerate(G)} for i in range(n)]
        st["last_cons"] = [{g: round(float(q[i, j]), 2) for j, g in enumerate(G)} for i in range(n)]
        st["last_u"] = [round(float(x), 3) for x in U]
        rec = {"t": t, "regime": regime, "W": float(U.sum()), "Wstar": float(Wstar), "eta": float(U.sum() / Wstar),
               "eta_autarky": float(U_aut.sum() / Wstar), "eta_random": float(E.random_alloc(w["c"], w["a"], rng).sum() / Wstar),
               "U": U.round(3).tolist(), "failed": int((below >= 3).sum()), "shock_agent": shock_agent,
               "shock_agent_Y_hours": float(l[shock_agent, SHOCK_GOOD]), "opt_shock_agent_Y_hours": float(lstar[shock_agent, SHOCK_GOOD]),
               "hours": l.round(2).tolist(), "true_c": w["c"].round(3).tolist(), "sec": round(time.time() - t0, 1),
               **info, "calls": log}
        f.write(json.dumps(rec) + "\n"); f.flush()
        print(f"{regime} t={t:2d} eta={rec['eta']:.3f} aut={rec['eta_autarky']:.3f} failed={rec['failed']} "
              f"shockY={rec['shock_agent_Y_hours']:.1f}/{rec['opt_shock_agent_Y_hours']:.1f} {rec['sec']}s", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], *(int(x) for x in a[1:4]), *(a[4:5] or []))
