# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Plot efficiency eta over rounds for Market vs Planner, with autarky/random references and the shock."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).parent / "results"
SEED = sys.argv[1] if len(sys.argv) > 1 else "0"
COL = {"M": "#2a78d6", "P": "#eb6834"}
NAME = {"M": "Market", "P": "Planner (LLM)"}
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"

runs = {}
for r in "MP":
    f = R / f"{r}_s{SEED}.jsonl"
    if f.exists():
        runs[r] = [json.loads(l) for l in open(f)]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF})
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
shock = None
for r, d in runs.items():
    t = [x["t"] for x in d]
    ax[0].plot(t, [x["eta"] for x in d], color=COL[r], lw=2, marker="o", ms=4, label=NAME[r])
    ax[0].annotate(NAME[r], (t[-1], d[-1]["eta"]), xytext=(6, 0), textcoords="offset points", color=INK, va="center")
    ax[1].plot(t, [x["shock_agent_Y_hours"] for x in d], color=COL[r], lw=2, marker="o", ms=4, label=NAME[r])
    ref = d
    shock = 15
if runs:
    t = [x["t"] for x in ref]
    ax[0].plot(t, [x["eta_autarky"] for x in ref], color=INK2, lw=1.5, ls="--", label="Autarky (no trade)")
    ax[0].plot(t, [x["eta_random"] for x in ref], color=INK2, lw=1.5, ls=":", label="Random allocation")
    ax[1].plot(t, [x["opt_shock_agent_Y_hours"] for x in ref], color=INK2, lw=1.5, ls="--", label="Optimal plan")
for a in ax:
    a.axvline(shock, color=INK2, lw=1)
    a.text(shock + 0.3, a.get_ylim()[1], "private innovation\n(one agent: Y 60% cheaper)", va="top", fontsize=8, color=INK2)
    a.grid(alpha=0.25)
    a.spines[["top", "right"]].set_visible(False)
    a.set_xlabel("Round")
    a.legend(frameon=False, fontsize=8, loc="lower right")
ax[0].set_ylabel("Efficiency  W / W*  (1 = optimum)")
ax[0].set_title("Society welfare relative to the computable optimum", loc="left", color=INK)
ax[1].set_ylabel("Hours the innovating agent spends on Y")
ax[1].set_title("Does the society discover the innovation?", loc="left", color=INK)
fig.suptitle("LLM society, 6 agents, qwen3:4b-instruct, seed " + SEED, x=0.01, ha="left", color=INK2, fontsize=9)
fig.tight_layout()
out = R / f"eta_s{SEED}.png"
fig.savefig(out, dpi=150)
for r, d in runs.items():
    pre = np.mean([x["eta"] for x in d if 10 <= x["t"] < 15])
    post = np.mean([x["eta"] for x in d if x["t"] >= 20])
    print(f"{NAME[r]}: eta pre-shock(10-14)={pre:.3f} post(20+)={post:.3f} max_failed={max(x['failed'] for x in d)}")
print(out)
