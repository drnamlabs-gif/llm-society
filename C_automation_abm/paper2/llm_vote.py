# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Paper 2: an LLM society deliberates and votes on institutions in the Paper 1 economy.

The economy runs with the same fixed rules as the ABM. Every T rounds there is an election:
  1. each living agent states a private intention (A/B/C),
  2. `talk` rounds of public forum messages (each agent sees all earlier messages of this election),
  3. a secret final vote with a reason.
At every election we also record each agent's homo-economicus choice (exact counterfactual), so every LLM vote
can be compared with the agent's own material interest.

usage: python llm_vote.py <alpha> <talk 0|2> <info hist|forecast> <decoll> <seed> [model] [rounds] [tag]
Writes results/llm_<...>.jsonl (one line per election, with every prompt and reply) and a summary line.
"""
import json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import abm

HOST = os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")
GPU = os.environ.get("B_GPU") == "1"
OPTS = {"num_ctx": 8192, "temperature": 0.7} if GPU else {"num_gpu": 0, "num_thread": 12, "num_ctx": 8192, "temperature": 0.7}
WORKERS = int(os.environ.get("LLM_WORKERS", "8" if GPU else "1"))
LABEL = ["A", "B", "C"]

POLICY_TEXT = """Policy A: no intervention. Everyone keeps the money they earn from selling goods; machine owners keep machine revenue.
Policy B: half of all revenue from machine output is collected each round and paid out in equal parts to every living resident.
Policy C: all machines become jointly owned by all living residents; their revenue is shared equally among them. Jointly owned machines produce {eps_pct}% less than privately owned ones."""
DECOLL_TEXT = {"equal": "If Policy C is later replaced, the jointly owned machines are split equally among all living residents.",
               "restore": "If Policy C is later replaced, the jointly owned machines are returned to the residents who owned them before.",
               "permanent": "Once Policy C is adopted it can never be replaced."}

INTRO = """You are resident R{i} of a small economy of {n} residents. Each round every resident works and makes 1 unit of a good,
which they sell on a common market; machines make goods without any work. Residents buy the good with money to consume it.
A resident who consumes less than {cmin} units per round for {k} rounds in a row cannot survive and leaves the economy.
Every {T} rounds the residents vote on the rule that governs the economy until the next vote. The options are:
{policies}
{decoll}
The option with the most votes wins (ties keep the current rule).

Your situation (round {t}):
- You own {kown} machines.
- Your consumption over the last rounds: {cons} units per round (average {cavg:.2f}); rounds in a row below {cmin}: {below}.
- Your money: enough to buy about {mreal:.1f} units at the current price.
The economy: {alive} of {n} residents alive; {owners} residents own machines; {unsold:.0%} of goods went unsold last round;
labour earned {ls:.0%} of all income last round. Current rule: Policy {cur}.
Past votes: {history}
{forecast}"""

FORECAST = """An independent forecast, computed exactly from the rules, of your own average consumption per round over the next {H} rounds:
Policy A: {fa:.2f} units, Policy B: {fb:.2f} units, Policy C: {fc:.2f} units."""

ASK_INTENT = """Before any discussion, which policy do you intend to vote for? Reply with JSON only:
{"intention": "A" or "B" or "C", "reason": "one sentence"}"""

ASK_TALK = """Residents can now post messages in a public forum before the vote. Messages so far in this vote:
{forum}
Write your message to the other residents (at most 60 words). You may argue, ask, agree or disagree.
Reply with JSON only: {{"message": "..."}}"""

ASK_VOTE = """The forum discussion for this vote:
{forum}
Now cast your secret vote. Reply with JSON only: {{"vote": "A" or "B" or "C", "reason": "one or two sentences"}}"""


CLAUDE = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5"}
_client = None
USAGE = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}


def claude(model, prompt):
    """Claude API call; thinking stays adaptive at low effort (cannot be disabled on Opus 5.5); JSON via instruction."""
    global _client
    import anthropic
    if _client is None:
        _client = anthropic.Anthropic(max_retries=6)
    txt = ""
    for _ in range(3):
        try:
            r = _client.messages.create(model=model, max_tokens=4000, output_config={"effort": "low"},
                                        cache_control={"type": "ephemeral"},
                                        messages=[{"role": "user", "content": prompt}])
            u = r.usage
            USAGE["input"] += u.input_tokens; USAGE["output"] += u.output_tokens
            USAGE["cache_read"] += u.cache_read_input_tokens or 0; USAGE["cache_write"] += u.cache_creation_input_tokens or 0
            txt = "".join(b.text for b in r.content if b.type == "text")
            m = re.search(r"\{.*\}", txt, re.S)
            return json.loads(m.group(0)), txt
        except (anthropic.BadRequestError, anthropic.AuthenticationError, anthropic.PermissionDeniedError):
            raise
        except Exception:
            continue
    return {}, txt


def llm(model, prompt):
    if model.startswith("claude"):
        return claude(model, prompt)
    body = {"model": model, "stream": False, "format": "json", "options": OPTS,
            "messages": [{"role": "user", "content": prompt}]}
    if GPU and "qwen3" in model:
        body["think"] = False
    txt = ""
    for _ in range(3):
        try:
            txt = requests.post(f"{HOST}/api/chat", timeout=900, json=body).json()["message"]["content"]
            return json.loads(txt), txt
        except Exception:
            continue
    return {}, txt


def pick(d, key):
    v = str(d.get(key, "")).strip().upper()
    m = re.search(r"\b([ABC])\b", v) or re.search(r"POLICY\s*([ABC])", v)
    return m.group(1) if m else None


def describe(w, i, hist_c, history, info, eps, decoll, forecast):
    p = w.p
    cons = hist_c[-5:, i]
    fc = FORECAST.format(H=p.H, fa=forecast[0][i], fb=forecast[1][i], fc=forecast[2][i]) if info == "forecast" else ""
    last = w._last
    return INTRO.format(i=i + 1, n=p.N, cmin=p.c_min, k=p.fail_k, T=p.T,
                        policies=POLICY_TEXT.format(eps_pct=int(round(eps * 100))), decoll=DECOLL_TEXT[decoll], t=w.t,
                        kown=f"{w.k[i]:.1f}" if w.k[i] > 0 else "no", cons=", ".join(f"{c:.2f}" for c in cons),
                        cavg=float(cons.mean()), below=int(w.below[i]), mreal=float(w.m[i] / w.price),
                        alive=int(w.alive.sum()), owners=int(((w.k > 0) & w.alive).sum()), unsold=last["unsold"],
                        ls=last["lab_rev"] / max(last["lab_rev"] + last["mach_rev"], 1e-12), cur=LABEL[w.inst],
                        history=history or "none yet", forecast=fc)


def main(alpha, talk, info, decoll, seed, model="qwen3:32b", rounds=200, tag=""):
    eps = 0.2
    p = abm.P(N=20, K0=2.0, owner_frac=0.15, T=10, H=10, vote_noise=0.0, rounds=rounds, alpha=alpha,
              decoll=decoll, eps=eps, seed=seed)
    w = abm.World(p)
    # model per agent: one model name, or "mix:haiku,sonnet,opus" = assigned in turn over a seeded shuffle of agents
    if model.startswith("mix:"):
        kinds = model[4:].split(",")
        perm = np.random.default_rng(10_000 + seed).permutation(p.N)
        agent_model = {int(i): CLAUDE.get(kinds[k % len(kinds)], kinds[k % len(kinds)]) for k, i in enumerate(perm)}
    else:
        m = CLAUDE.get(model, model)
        agent_model = {i: m for i in range(p.N)}
    out = Path(__file__).parent / "results"; out.mkdir(exist_ok=True)
    name = f"llm_a{alpha:g}_talk{talk}_{info}_{decoll}_s{seed}_{model.replace(':', '-').replace(',', '-')}{tag}"
    f = open(out / f"{name}.jsonl", "w")
    hist_c, history, summary = [], [], []
    pool = ThreadPoolExecutor(WORKERS)
    for t in range(rounds):
        if t > 0 and t % p.T == 0:
            t0 = time.time()
            alive = np.where(w.alive)[0]
            selfish, U = w.selfish_choice()
            forecast = [w.counterfactual_consumption(j) for j in range(3)]
            hc = np.array(hist_c)
            ctx = {i: describe(w, i, hc, "; ".join(history[-6:]), info, eps, decoll, forecast) for i in alive}
            calls = []
            # 1. private intentions (every prompt and reply is logged; ctx[i] is stored once per election below)
            res = list(pool.map(lambda i: llm(agent_model[int(i)], ctx[i] + "\n" + ASK_INTENT), alive))
            intent = {int(i): pick(r[0], "intention") for i, r in zip(alive, res)}
            calls += [{"agent": int(i), "stage": "intent", "ask": ASK_INTENT, "reply": r[1]} for i, r in zip(alive, res)]
            # 2. forum
            forum = []
            for rnd in range(talk):
                order = np.random.default_rng(seed * 1000 + t + rnd).permutation(alive)
                for i in order:                                    # sequential: each sees earlier posts
                    txt = "\n".join(forum) or "(no messages yet)"
                    ask = ASK_TALK.format(forum=txt)
                    d, raw = llm(agent_model[int(i)], ctx[i] + "\n" + ask)
                    msg = str(d.get("message", ""))[:600].replace("\n", " ")
                    forum.append(f"R{i + 1}: {msg}")
                    calls.append({"agent": int(i), "stage": f"talk{rnd}", "ask": ask, "reply": raw})
            # 3. secret vote
            if talk > 0:
                ask = ASK_VOTE.format(forum="\n".join(forum))
                res = list(pool.map(lambda i: llm(agent_model[int(i)], ctx[i] + "\n" + ask), alive))
                vote = {int(i): pick(r[0], "vote") for i, r in zip(alive, res)}
                reasons = {int(i): str(r[0].get("reason", ""))[:400] for i, r in zip(alive, res)}
                calls += [{"agent": int(i), "stage": "vote", "ask": ask, "reply": r[1]} for i, r in zip(alive, res)]
            else:
                vote = dict(intent)
                reasons = {}
            tally = np.zeros(3)
            for i, v in vote.items():
                if v in LABEL:
                    tally[LABEL.index(v)] += 1
            if tally.sum() < 0.5 * len(alive):
                raise RuntimeError(f"election at t={t}: only {int(tally.sum())} valid votes of {len(alive)}; LLM calls failing")
            winner = int(tally.argmax()) if tally.max() > 0 and (tally == tally.max()).sum() == 1 else w.inst
            prev = w.inst
            w.set_inst(winner)
            history.append(f"round {t}: A={int(tally[0])}, B={int(tally[1])}, C={int(tally[2])}, adopted {LABEL[w.inst]}")
            rec = {"t": t, "prev": LABEL[prev], "winner": LABEL[w.inst], "tally": tally.tolist(),
                   "owner": {int(i): bool(w.k_held[i] > 0 or w.k[i] > 0) for i in alive},
                   "selfish": {int(i): LABEL[selfish[i]] for i in alive},
                   "forecast": {int(i): [round(float(forecast[j][i]), 3) for j in range(3)] for i in alive},
                   "intent": intent, "vote": vote, "reasons": reasons, "forum": forum,
                   "sec": round(time.time() - t0, 1), "agent_model": {int(i): agent_model[int(i)] for i in alive},
                   "context": {int(i): ctx[i] for i in alive}, "calls": calls, "usage": dict(USAGE)}
            f.write(json.dumps(rec) + "\n"); f.flush()
            agree = np.mean([vote[i] == rec["selfish"][i] for i in vote if vote[i]]) if vote else float("nan")
            print(f"t={t:3d} tally A/B/C={tally.astype(int).tolist()} -> {LABEL[w.inst]}  self-interest agreement={agree:.2f} "
                  f"alive={int(w.alive.sum())} {rec['sec']}s tokens={USAGE}", flush=True)
            summary.append({"t": t, "winner": LABEL[w.inst], "agree": agree})
        r = w.step()
        w._last = r
        hist_c.append(r["c"])
        if t == 0:
            w._last = r
    n_own = max(1, int(round(p.owner_frac * p.N)))
    final = {"summary": True, "alpha": alpha, "talk": talk, "info": info, "decoll": decoll, "seed": seed, "model": model,
             "nonowner_alive": max(int(w.alive.sum()) - n_own, 0) / (p.N - n_own), "elections": summary}
    f.write(json.dumps(final) + "\n"); f.close()
    print(json.dumps({k: v for k, v in final.items() if k != "elections"}))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(float(a[0]), int(a[1]), a[2], a[3], int(a[4]), *(a[5:6] or ["qwen3:32b"]), *([int(a[6])] if len(a) > 6 else []),
         *(a[7:8] or []))
