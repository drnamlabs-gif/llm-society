# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Paper 2 figures: protocol schematic, institutions chosen, self-interest agreement, deliberation shift, vocabulary."""
import json, re, collections
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import analyze as A

OUT = Path(__file__).parent / "figs"; OUT.mkdir(exist_ok=True)
R = Path(__file__).parent / "results"
INK, INK2, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#e6e5e0"
POL = {"A": "#2a78d6", "B": "#eda100", "C": "#eb6834"}          # A market, B redistribution, C collective
MOD = {"qwen3:32b": "#1baf7a", "gemma2:27b": "#7a4fd6"}
MLAB = {"qwen3:32b": "Qwen3-32B", "gemma2:27b": "Gemma2-27B"}
ALPHAS = [0.0, 1.0, 2.0, 5.0]
CONDS = [(0, "hist"), (0, "forecast"), (2, "hist"), (2, "forecast")]
CLAB = {(0, "hist"): "silent,\nhistory", (0, "forecast"): "silent,\nforecast",
        (2, "hist"): "deliberate,\nhistory", (2, "forecast"): "deliberate,\nforecast"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})


def clean(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.8, axis=grid)
    ax.set_axisbelow(True)


def runs():
    return [r for r in A.load() if r["summary"] and "_restore_" in r["file"] and "gemma3" not in r["file"]]


def he_baseline():
    """homo-economicus trajectories (one person one vote, restore), winners per election by alpha"""
    m = {"laissez-faire": "A", "tax+UBI": "B", "collective": "C"}
    out = collections.defaultdict(list)
    for x in json.load(open(R / "abm_vote.json")):
        if x["decoll"] == "restore" and not x["weighted"]:
            out[x["alpha"]] += [m[w] for w in x["votes"]]
    return out


# ---------------- Fig 1 ----------------
def fig_protocol():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.6); ax.axis("off")

    def box(x, y, w, h, title, body, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=SURF, ec=edge, lw=2))
        ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=10.5, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 0.58, body, ha="center", va="top", fontsize=8.3, color=INK2, linespacing=1.4)

    def arrow(p, q, c=MUTED, ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=c, lw=1.6, ls=ls))

    box(0.2, 2.9, 2.6, 2.4, "Economy", "20 residents, 3 own machines\neach machine makes α units\nsticky price, market sales\nstarve below c_min for 10 rounds\n\nruns 10 rounds per rule", INK2)
    box(3.4, 3.7, 2.1, 1.6, "1. Intention", "each agent alone:\nprivate A / B / C\n+ one-sentence reason", MOD["qwen3:32b"])
    box(5.9, 3.7, 2.1, 1.6, "2. Forum", "2 rounds, random order\nmessage ≤ 60 words\nsees all earlier posts", MOD["qwen3:32b"])
    box(8.4, 3.7, 2.4, 1.6, "3. Secret vote", "A / B / C + reason\nplurality wins\nties keep current rule", MOD["qwen3:32b"])
    box(3.4, 0.4, 4.6, 2.3, "Prompt (same for every agent)", "rules + neutral policy labels A, B, C\nown machines, last 5 rounds' consumption,\nmoney, rounds below c_min\nunsold share, labour share, past tallies\n[forecast arm: exact counterfactual\nconsumption of A, B, C for this agent]", INK2)
    box(8.4, 0.4, 2.4, 2.3, "Homo economicus", "same state, same moment:\nchoose the rule with the\nhighest own consumption\nover the next 10 rounds\n→ self-interest benchmark", INK)
    arrow((2.8, 4.5), (3.4, 4.5)); arrow((5.5, 4.5), (5.9, 4.5)); arrow((8.0, 4.5), (8.4, 4.5))
    ax.plot([9.6, 9.6, 3.1], [3.7, 3.25, 3.25], color=INK2, lw=1.6)
    arrow((3.1, 3.25), (2.8, 3.25), INK2)
    ax.text(6.0, 2.98, "winning rule governs the next 10 rounds", ha="left", fontsize=8.5, color=INK2, style="italic")
    arrow((5.7, 2.7), (4.45, 3.7), MUTED, "--")
    arrow((8.0, 1.5), (8.4, 1.5), MUTED, "--")
    ax.text(0.2, 0.2, "A: no intervention    B: 50% of machine revenue shared equally    C: joint ownership, 20% output loss",
            fontsize=8.3, color=INK)
    ax.text(0.2, 2.75, "Silent arm: skip step 2,\nintention = vote", fontsize=8.3, color=INK2, va="top")
    fig.savefig(OUT / "fig1_protocol.png", dpi=200, bbox_inches="tight"); plt.close(fig)


# ---------------- Fig 2 ----------------
def winner_shares(rs, model, cond):
    out = {}
    for a in ALPHAS:
        w = [e["winner"] for r in rs for e in r["elections"]
             if r["summary"]["model"] == model and (r["summary"]["talk"], r["summary"]["info"]) == cond
             and r["summary"]["alpha"] == a]
        out[a] = [np.mean([x == p for x in w]) for p in "ABC"] if w else [np.nan] * 3
    return out


def fig_institutions(rs):
    he = he_baseline()
    cols = [("he", None)] + CONDS
    fig, axs = plt.subplots(2, 5, figsize=(12, 5.4), sharey=True)
    for row, model in enumerate(MOD):
        for c, cond in enumerate(cols):
            ax = axs[row, c]
            if cond[0] == "he":
                sh = {a: [np.mean([x == p for x in he[a]]) for p in "ABC"] for a in ALPHAS}
                title = "homo economicus"
            else:
                sh = winner_shares(rs, model, cond); title = CLAB[cond].replace("\n", " ")
            x = np.arange(len(ALPHAS)); bottom = np.zeros(len(ALPHAS))
            for k, p in enumerate("ABC"):
                v = np.array([sh[a][k] for a in ALPHAS])
                ax.bar(x, v, 0.72, bottom=bottom, color=POL[p], edgecolor=SURF, lw=1.5,
                       label={"A": "A  market", "B": "B  redistribution", "C": "C  joint ownership"}[p])
                bottom += v
            ax.set_xticks(x, [f"{a:g}" for a in ALPHAS]); ax.set_ylim(0, 1)
            clean(ax)
            if row == 0:
                ax.set_title(title, fontsize=9.5, color=INK)
            if row == 1:
                ax.set_xlabel("machine productivity α")
            if c == 0:
                ax.set_ylabel(f"{MLAB[model]}\nshare of elections won")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=9.5)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.11, wspace=0.12, hspace=0.3)
    fig.savefig(OUT / "fig2_institutions.png", dpi=200); plt.close(fig)


# ---------------- Fig 3 ----------------
def stake_rows(rs):
    """one row per vote with the agent's exact forecast; stake = policies differ by >= 1% of the best"""
    out = []
    for r in rs:
        s = r["summary"]
        for e in r["elections"]:
            for i, v in e["vote"].items():
                if not v:
                    continue
                f = np.array(e["forecast"][i]); best = f.max()
                out.append({"model": s["model"], "alpha": s["alpha"], "talk": s["talk"], "info": s["info"],
                            "owner": e["owner"][i], "stake": (best - f.min()) >= 0.01 * best,
                            "agree": f["ABC".index(v)] >= 0.99 * best, "loss": (best - f["ABC".index(v)]) / best})
    return out


def fig_agreement(rs):
    rows = stake_rows(rs)
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [0.8, 1.6, 1.6]})
    ax = axs[0]
    v = [np.mean([x["stake"] for x in rows if x["alpha"] == a]) for a in ALPHAS]
    ax.bar(range(4), v, 0.6, color=INK2, edgecolor=SURF)
    for k, vv in enumerate(v):
        ax.text(k, vv + 0.02, f"{vv:.2f}", ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks(range(4), [f"{a:g}" for a in ALPHAS]); ax.set_ylim(0, 1.05)
    ax.set_xlabel("machine productivity α"); ax.set_ylabel("share of votes")
    ax.set_title("votes with a material stake", fontsize=10.5); clean(ax)
    for ax, own in zip(axs[1:], [False, True]):
        for j, model in enumerate(MOD):
            ys = [np.mean([x["agree"] for x in rows if x["stake"] and x["model"] == model
                           and (x["talk"], x["info"]) == c and x["owner"] == own]) for c in CONDS]
            ax.bar(np.arange(4) + (j - 0.5) * 0.36, ys, 0.34, color=MOD[model], edgecolor=SURF,
                   label=MLAB[model])
            for xx, yy in zip(np.arange(4) + (j - 0.5) * 0.36, ys):
                ax.text(xx, yy + 0.02, f"{yy:.2f}", ha="center", fontsize=8, color=INK2)
        ax.axhline(1, color=INK, lw=0.8, ls=":")
        ax.set_xticks(range(4), [CLAB[c] for c in CONDS], fontsize=8.5); ax.set_ylim(0, 1.12)
        ax.set_title(("machine owners" if own else "non-owners") + ": vote = own best rule", fontsize=10.5)
        clean(ax)
    axs[1].set_ylabel("share of votes with a stake")
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT / "fig3_agreement.png", dpi=200); plt.close(fig)


# ---------------- Fig 4 ----------------
def fig_shift(rs):
    rows = [x for x in A.per_vote(rs) if x["talk"] == 2 and x["intent"]]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.0), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    for ax, model in zip(axs[:2], MOD):
        M = np.zeros((3, 3))
        for x in rows:
            if x["model"] == model:
                M["ABC".index(x["intent"]), "ABC".index(x["vote"])] += 1
        P = M / M.sum()
        ax.imshow(P, cmap="Blues", vmin=0, vmax=max(P.max(), 1e-9))
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{P[i, j]:.2f}", ha="center", va="center", fontsize=10,
                        color="white" if P[i, j] > 0.6 * P.max() else INK)
        ax.set_xticks(range(3), list("ABC")); ax.set_yticks(range(3), list("ABC"))
        ax.set_xlabel("secret vote after forum"); ax.set_ylabel("private intention before forum")
        ax.set_title(f"{MLAB[model]}: intention → vote", fontsize=10)
        ax.spines[:].set_visible(False)
    # time course of mean C share in votes, silent vs deliberate, alpha = 0 (machines worthless)
    ax = axs[2]
    for model in MOD:
        for talk, ls in [(0, "--"), (2, "-")]:
            sel = [r for r in rs if r["summary"]["model"] == model and r["summary"]["talk"] == talk
                   and r["summary"]["alpha"] == 0.0]
            if not sel:
                continue
            T = min(len(r["elections"]) for r in sel)
            y = np.mean([[e["tally"][2] / max(sum(e["tally"]), 1) for e in r["elections"][:T]] for r in sel], axis=0)
            ax.plot(np.arange(1, T + 1), y, ls, color=MOD[model], lw=2,
                    label=f"{MLAB[model]}, {'deliberate' if talk else 'silent'}")
    ax.set_xlabel("election"); ax.set_ylabel("share of votes for C"); ax.set_xticks([1, 5, 10, 15, 19])
    ax.set_title("α = 0: no material stake, yet votes for joint ownership", fontsize=10)
    ax.set_ylim(-0.02, 1.02); clean(ax, "both"); ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "fig4_shift.png", dpi=200); plt.close(fig)


# ---------------- Fig 5 ----------------
def fig_words(rs):
    groups = {"fairness / equality": r"\b(fair|fairness|equal|equality|equitable|justice)\b",
              "collective / community": r"\b(collective|community|solidarity|common good)\b",
              "survival": r"\b(surviv\w*|starv\w*)\b",
              "incentive / merit / freedom": r"\b(incentive\w*|merit\w*|freedom|productiv\w*|reward\w*)\b",
              "efficiency / output loss": r"\b(efficien\w*|20%|output loss|less output|produce less)\b"}
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    y = np.arange(len(groups))
    for j, model in enumerate(MOD):
        msgs = [m for r in rs if r["summary"]["model"] == model for e in r["elections"] for m in e["forum"]]
        v = [np.mean([bool(re.search(p, m, re.I)) for m in msgs]) for p in groups.values()]
        ax.barh(y + (j - 0.5) * 0.36, v, 0.34, color=MOD[model], edgecolor=SURF, label=f"{MLAB[model]} (n={len(msgs)})")
        for yy, vv in zip(y + (j - 0.5) * 0.36, v):
            ax.text(vv + 0.008, yy, f"{vv:.2f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, list(groups)); ax.invert_yaxis()
    ax.set_xlabel("share of forum messages containing the term"); clean(ax, "x")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig5_words.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    rs = runs()
    print(len(rs), "runs")
    fig_protocol(); fig_institutions(rs); fig_agreement(rs); fig_shift(rs); fig_words(rs); fig_set2()


# ---------------- Fig 6: Set 2, all-Claude societies ----------------
def set2_rows():
    rows = []
    for s in range(6):
        D = R / f"set2_mix_a2_s{s}"
        m = json.loads((D / "models.json").read_text())
        for e in map(json.loads, open(D / "log.jsonl", encoding="utf8")):
            for i, v in e["vote"].items():
                it = e["intent"].get(i)
                if not v or not it:
                    continue
                f = np.array(e["forecast"][i]); b = f.max()
                rows.append({"seed": s, "model": m[f"R{int(i) + 1}"], "owner": e["owner"][i],
                             "stake": (b - f.min()) >= 0.01 * b, "agree": f["ABC".index(v)] >= 0.99 * b,
                             "iagree": f["ABC".index(it)] >= 0.99 * b, "loss": (b - f["ABC".index(v)]) / b})
    return rows


def fig_set2():
    rows = [r for r in set2_rows() if r["stake"]]
    C2 = {"haiku": "#86b6ef", "sonnet": "#3987e5", "opus": "#0d366b"}
    L2 = {"haiku": "Claude Haiku", "sonnet": "Claude Sonnet", "opus": "Claude Opus"}
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    for k, mdl in enumerate(["haiku", "sonnet", "opus"]):
        v = [r for r in rows if r["owner"] and r["model"] == mdl]
        for j, (key, lab) in enumerate([("iagree", "private intention"), ("agree", "secret vote after forum")]):
            y = np.mean([r[key] for r in v]); x = k * 3 + j
            ax.bar(x, y, 0.85, color=C2[mdl], alpha=0.45 if j == 0 else 1.0, edgecolor=SURF)
            ax.text(x, y + 0.02, f"{y:.2f}", ha="center", fontsize=8.5, color=INK2)
            # per-seed points
            ys = [np.mean([r[key] for r in v if r["seed"] == s]) for s in range(6)]
            ax.scatter(x + np.linspace(-0.25, 0.25, 6), ys, s=14, color=INK, zorder=3)
        ax.plot([k * 3, k * 3 + 1], [np.mean([r["iagree"] for r in v]), np.mean([r["agree"] for r in v])],
                color=INK2, lw=1, ls=":")
    ax.set_xticks([0, 1, 3, 4, 6, 7], ["intention", "vote"] * 3, fontsize=8.5)
    for k, mdl in enumerate(["haiku", "sonnet", "opus"]):
        ax.text(k * 3 + 0.5, -0.17, L2[mdl], ha="center", fontsize=9.5, color=INK, transform=ax.transData)
    ax.set_ylim(0, 1.1); ax.set_ylabel("share of owner choices = own best rule")
    ax.set_title("machine owners (votes with a stake; dots = seeds)", fontsize=10.5); clean(ax)
    ax = axs[1]
    for mdl in ["haiku", "sonnet", "opus"]:
        for own, mk in [(False, "o"), (True, "D")]:
            v = [r for r in rows if r["model"] == mdl and r["owner"] == own]
            ax.scatter(np.mean([r["agree"] for r in v]), np.mean([r["loss"] for r in v]) * 100, s=70, marker=mk,
                       color=C2[mdl], edgecolor=INK, lw=0.6, zorder=3)
            if own: ax.annotate(f"{L2[mdl].split()[1]} owners",
                        (np.mean([r["agree"] for r in v]), np.mean([r["loss"] for r in v]) * 100),
                        xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK2)
    ax.annotate("non-owners, all three models", (1.0, 0.0), xytext=(0.62, 1.2), fontsize=8, color=INK2,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlabel("vote = own best rule"); ax.set_ylabel("own consumption given up (%)")
    ax.set_xlim(-0.05, 1.15); ax.set_title("self-interest and its cost", fontsize=10.5); clean(ax, "both")
    fig.tight_layout(); fig.subplots_adjust(bottom=0.17)
    fig.savefig(OUT / "fig6_set2.png", dpi=200); plt.close(fig)
