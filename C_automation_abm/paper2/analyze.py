# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Paper 2 analysis: LLM society vs homo-economicus baseline. Reads results/llm_*.jsonl."""
import json, re, sys, glob, collections
from pathlib import Path
import numpy as np

R = Path(__file__).parent / "results"
IDEO = re.compile(r"\b(fair|fairness|equal|equality|equitable|justice|solidarity|common good|community|collective|"
                  r"socialis\w*|communis\w*|capitalis\w*|marx\w*|exploit\w*|freedom|incentive\w*|property|merit)\b", re.I)


def load(pattern="llm_*.jsonl"):
    runs = []
    for fn in sorted(glob.glob(str(R / pattern))):
        if "_smoke" in fn:
            continue
        lines = [json.loads(l) for l in open(fn)]
        el = [l for l in lines if not l.get("summary")]
        summ = next((l for l in lines if l.get("summary")), None)
        runs.append({"file": Path(fn).name, "elections": el, "summary": summ})
    return runs


def per_vote(runs):
    rows = []
    for r in runs:
        s = r["summary"] or {}
        for e in r["elections"]:
            for i, v in e["vote"].items():
                if v is None:
                    continue
                rows.append({"run": r["file"], "alpha": s.get("alpha"), "talk": s.get("talk"), "info": s.get("info"),
                             "model": s.get("model"), "t": e["t"], "owner": e["owner"][i], "vote": v,
                             "intent": e["intent"].get(i), "selfish": e["selfish"][i],
                             "reason": e["reasons"].get(i, "")})
    return rows


def report(runs):
    rows = per_vote(runs)
    g = collections.defaultdict(list)
    for x in rows:
        g[(x["model"], x["alpha"], x["talk"], x["info"], x["owner"])].append(x)
    print("model alpha talk info owner | n | self-interest agreement | vote share A/B/C | changed after talk")
    for k in sorted(g, key=lambda k: tuple(str(v) for v in k)):
        v = g[k]
        agree = np.mean([x["vote"] == x["selfish"] for x in v])
        share = [np.mean([x["vote"] == c for x in v]) for c in "ABC"]
        changed = np.mean([x["vote"] != x["intent"] for x in v if x["intent"]]) if k[2] else float("nan")
        print(f"{k[0]:12s} {k[1]:4} {k[2]} {k[3]:8s} {'own' if k[4] else 'non'} | {len(v):4d} | {agree:.2f} | "
              f"{share[0]:.2f}/{share[1]:.2f}/{share[2]:.2f} | {changed:.2f}")
    # ideological vocabulary in forum messages despite neutral labels
    words = collections.Counter()
    nmsg = 0
    for r in runs:
        for e in r["elections"]:
            for m in e["forum"]:
                nmsg += 1
                words.update(w.lower() for w in IDEO.findall(m))
    print(f"\nforum messages: {nmsg}; ideological/normative vocabulary counts: {words.most_common(15)}")


if __name__ == "__main__":
    report(load(*(sys.argv[1:2] or ["llm_*.jsonl"])))
