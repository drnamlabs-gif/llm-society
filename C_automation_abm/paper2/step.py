# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Paper 2, set 2: the same elections driven step by step, so that replies can come from external agents
(Claude Code subagents, one persistent agent per resident). State is pickled between calls.

  python step.py init <alpha> <info> <seed> <elections> <tag>   -> runs economy to first election, writes intent prompts
  python step.py submit <tag> <replies.json>                     -> ingests replies of the pending stage, writes next prompts
Pending prompts: results/set2_<tag>/pending.json  {"stage": ..., "prompts": {agent: text}}
Log (every prompt, reply, forum message, vote): results/set2_<tag>/log.jsonl
Forum: 2 rounds; within a round agents post in parallel and see all messages of earlier rounds.
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import llm_vote as L
abm = L.abm

ROOT = Path(__file__).parent / "results"


def d(tag):
    p = ROOT / f"set2_{tag}"; p.mkdir(parents=True, exist_ok=True); return p


def advance(S, rounds):
    w = S["w"]
    for _ in range(rounds):
        r = w.step(); w._last = r; S["hist_c"].append(r["c"])


def open_election(S):
    w = S["w"]
    S["alive"] = [int(i) for i in np.where(w.alive)[0]]
    selfish, _ = w.selfish_choice()
    fc = [w.counterfactual_consumption(j) for j in range(3)]
    hc = np.array(S["hist_c"])
    S["ctx"] = {i: L.describe(w, i, hc, "; ".join(S["history"][-6:]), S["info"], 0.2, "restore", fc) for i in S["alive"]}
    S["rec"] = {"t": w.t, "prev": L.LABEL[w.inst], "owner": {i: bool(w.k_held[i] > 0 or w.k[i] > 0) for i in S["alive"]},
                "selfish": {i: L.LABEL[selfish[i]] for i in S["alive"]},
                "forecast": {i: [round(float(fc[j][i]), 3) for j in range(3)] for i in S["alive"]},
                "context": S["ctx"], "intent": {}, "vote": {}, "reasons": {}, "forum": [], "calls": []}


def prompts(S):
    st = S["stage"]
    if st == "intent":
        ask = L.ASK_INTENT
    elif st.startswith("talk"):
        ask = L.ASK_TALK.format(forum="\n".join(S["rec"]["forum"]) or "(no messages yet)")
    else:
        ask = L.ASK_VOTE.format(forum="\n".join(S["rec"]["forum"]))
    S["ask"] = ask
    return {i: S["ctx"][i] + "\n" + ask for i in S["alive"]}


def write_pending(tag, S):
    if S.get("done"):
        (d(tag) / "pending.json").write_text(json.dumps({"stage": "done"}))
    else:
        pr = prompts(S)
        (d(tag) / "pending.json").write_text(json.dumps({"stage": S["stage"], "t": S["w"].t, "prompts": pr}))
        # one private file per resident (agents only read their own); replies go to out/R<k>.txt
        (d(tag) / "in").mkdir(exist_ok=True); (d(tag) / "out").mkdir(exist_ok=True)
        for f in (d(tag) / "out").glob("*.txt"):
            f.unlink()
        for f in (d(tag) / "in").glob("*.txt"):
            f.unlink()
        for i, txt in pr.items():
            (d(tag) / "in" / f"R{i + 1}.txt").write_text(f"[stage {S['stage']}, round {S['w'].t}]\n" + txt, encoding="utf8")
    pickle.dump(S, open(d(tag) / "state.pkl", "wb"))


def parse(txt):
    import re
    m = re.search(r"\{.*\}", txt or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except Exception:
        return {}


def init(alpha, info, seed, elections, tag, owner_models="haiku,sonnet,opus"):
    p = abm.P(N=20, K0=2.0, owner_frac=0.15, T=10, H=10, vote_noise=0.0, rounds=10 * (elections + 1), alpha=alpha,
              decoll="restore", eps=0.2, seed=seed)
    kinds = ["haiku", "sonnet", "opus"]
    w0 = abm.World(p)
    owners = [int(i) for i in np.where(w0.k > 0)[0]]                 # one owner of each model, rest in turn
    rest = [int(i) for i in np.random.default_rng(10_000 + seed).permutation(20) if int(i) not in owners]
    om = owner_models.split(",")                                       # model of each owner, in owner-index order
    models = {i: om[k] for k, i in enumerate(owners)}
    models.update({i: kinds[k % 3] for k, i in enumerate(rest)})
    S = {"w": w0, "hist_c": [], "history": [], "info": info, "elections": elections, "n": 0,
         "alpha": alpha, "seed": seed, "talk": 2, "models": models}
    (d(tag) / "models.json").write_text(json.dumps({f"R{i + 1}": m for i, m in models.items()}))
    advance(S, 10)
    open_election(S); S["stage"] = "intent"
    write_pending(tag, S)


def submit(tag, fn):
    S = pickle.load(open(d(tag) / "state.pkl", "rb"))
    if fn == "auto":
        raw = {}
        for i in S["alive"]:
            f = d(tag) / "out" / f"R{i + 1}.txt"
            raw[i] = f.read_text(encoding="utf8") if f.exists() else ""
        missing = [i + 1 for i in S["alive"] if not raw[i]]
        if missing:
            print("MISSING replies from R", missing); sys.exit(2)
    else:
        raw = {int(k): v for k, v in json.load(open(fn, encoding="utf8")).items()}
    rec, st = S["rec"], S["stage"]
    for i in S["alive"]:
        txt = raw.get(i, "")
        rec["calls"].append({"agent": i, "stage": st, "ask": S["ask"], "reply": txt})
        obj = parse(txt)
        if st == "intent":
            rec["intent"][i] = L.pick(obj, "intention")
        elif st.startswith("talk"):
            rec["forum"].append(f"R{i + 1}: " + str(obj.get("message", ""))[:600].replace("\n", " "))
        else:
            rec["vote"][i] = L.pick(obj, "vote"); rec["reasons"][i] = str(obj.get("reason", ""))[:400]
    nxt = {"intent": "talk0", "talk0": "talk1", "talk1": "vote"}.get(st)
    if nxt:
        S["stage"] = nxt
    else:
        w = S["w"]; tally = np.zeros(3)
        for v in rec["vote"].values():
            if v in L.LABEL:
                tally[L.LABEL.index(v)] += 1
        if tally.sum() < 0.5 * len(S["alive"]):
            raise RuntimeError(f"only {int(tally.sum())} valid votes")
        winner = int(tally.argmax()) if (tally == tally.max()).sum() == 1 else w.inst
        w.set_inst(winner)
        rec.update({"winner": L.LABEL[w.inst], "tally": tally.tolist()})
        S["history"].append(f"round {w.t}: A={int(tally[0])}, B={int(tally[1])}, C={int(tally[2])}, adopted {L.LABEL[w.inst]}")
        with open(d(tag) / "log.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps(rec) + "\n")
        agree = np.mean([rec["vote"][i] == rec["selfish"][i] for i in rec["vote"] if rec["vote"][i]])
        print(f"t={w.t} tally A/B/C={tally.astype(int).tolist()} -> {L.LABEL[w.inst]} selfish-agree={agree:.2f}")
        S["n"] += 1
        advance(S, 10)
        if S["n"] >= S["elections"]:
            S["done"] = True
            n_own = 3
            print(json.dumps({"nonowner_alive": max(int(w.alive.sum()) - n_own, 0) / 17}))
        else:
            open_election(S); S["stage"] = "intent"
    write_pending(tag, S)
    print("next:", "done" if S.get("done") else S["stage"])


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "init":
        init(float(a[1]), a[2], int(a[3]), int(a[4]), a[5], *(a[6:7]))
    else:
        submit(a[1], a[2])
