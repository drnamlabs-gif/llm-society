# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Paper 1 figures: model schematic, laissez-faire dynamics, phase diagrams (no voting, T=0)."""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import abm

OUT = Path(__file__).parent / "figs"
OUT.mkdir(exist_ok=True)
INK, INK2, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#e6e5e0"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---------------- Fig 1: schematic ----------------
def fig_schematic():
    fig, ax = plt.subplots(figsize=(11, 6.4))
    ax.set_xlim(0, 11); ax.set_ylim(0, 7); ax.axis("off")

    def box(x, y, w, h, title, body, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=SURF, ec=edge, lw=2))
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=11, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=8.5, color=INK2, linespacing=1.45)

    def arrow(p, q, label="", at=0.5, dy=0.0, dx=0.0, ls="-", both=False):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=14, lw=1.6,
                                     color=INK2, ls=ls))
        if label:
            mx, my = p[0] + (q[0] - p[0]) * at + dx, p[1] + (q[1] - p[1]) * at + dy
            ax.text(mx, my, label, ha="center", va="center", fontsize=8.5, color=INK,
                    bbox=dict(fc=SURF, ec="none", pad=1.5), linespacing=1.3)

    ax.text(0.1, 6.75, "One round of the model", fontsize=13, color=INK, weight="bold")
    ax.text(0.1, 6.38, "produce -> post supply -> spend -> clear (pro-rata if glut) -> pay sellers -> invest -> update price -> survival check",
            fontsize=8.5, color=INK2)
    box(0.2, 3.5, 2.9, 2.4, "Non-owners (90%)", "1 unit labour -> 1 good\nmoney m_i\nfail if c_i < c_min\nfor k rounds in a row", SERIES[1])
    box(0.2, 0.3, 2.9, 2.4, "Owners (10%)", "1 unit labour -> 1 good\nown machines k_i, money m_i\nconsume at most c_max\n(satiation)", SERIES[0])
    box(4.3, 2.0, 2.6, 2.4, "Market", "one good, sticky price p\nbuyers spend beta * m_i,\ncapped at c_max units\nglut: unsold, pro-rata", SERIES[3])
    box(8.0, 0.3, 2.8, 2.4, "Machines  K", "each makes alpha goods\nwith no labour\nnew machine = kappa goods\ndepreciation delta", SERIES[2])
    arrow((3.1, 4.7), (4.3, 3.9), "goods  /  money", both=True, dy=0.3, dx=0.45)
    arrow((3.1, 1.5), (4.3, 2.5), "goods  /  money", both=True, dy=-0.3, dx=0.5)
    arrow((8.0, 2.1), (6.9, 2.9), "(1 - s) alpha K\ngoods for sale", dy=0.3, dx=0.35)
    arrow((3.1, 0.75), (8.0, 0.75), "owners own machines; machine revenue goes to owners", ls="--", dy=0.22)
    ax.text(9.4, 3.55, "reinvest s * alpha K into new machines\nonly if one repays kappa\nwithin payback rounds", ha="center",
            fontsize=8.5, color=INK, linespacing=1.3, bbox=dict(fc=SURF, ec=MUTED, lw=0.8, pad=4))
    arrow((9.4, 3.05), (9.4, 2.72))
    fig.savefig(OUT / "fig1_schematic.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------------- Fig 2: dynamics ----------------
def fig_dynamics(alphas=(0.0, 0.5, 1.0, 2.0), rounds=120, seed=0):
    runs = {a: abm.run(abm.P(alpha=a, T=0, rounds=rounds, seed=seed))[0] for a in alphas}
    panels = [("labour_share", "Labour share of revenue", None),
              ("c_nonowner", "Mean consumption, non-owners", "c_min"),
              ("unsold", "Unsold share of output", None),
              ("alive", "Agents alive (of 100)", None)]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, (key, title, ref) in zip(axs.ravel(), panels):
        for i, a in enumerate(alphas):
            h = runs[a]
            ax.plot([x["t"] for x in h], [x[key] for x in h], color=SERIES[i], lw=2, label=f"alpha = {a:g}")
        if ref == "c_min":
            ax.axhline(abm.P().c_min, color=INK2, lw=1, ls="--")
            ax.text(rounds * 0.98, abm.P().c_min + 0.08, "subsistence c_min", ha="right", fontsize=8, color=INK2)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        clean(ax)
    for ax in axs[1]:
        ax.set_xlabel("Round")
    axs[0, 0].legend(frameon=False, fontsize=9, title="machine productivity", title_fontsize=8.5)
    fig.suptitle("Laissez-faire, full automation, 10% owners (seed 0, first 120 rounds; alpha = 0.5 also collapses, at round 348)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_dynamics.png", dpi=170)
    plt.close(fig)


# ---------------- Fig 3: phase diagrams ----------------
def _cell(args):
    key, val, a, s = args
    h, _ = abm.run(abm.P(alpha=a, T=0, rounds=600, seed=s, **{key: val}))
    alive_non = (h[-1]["alive"] - round(abm.P(**{key: val}).owner_frac * 100 if key == "owner_frac" else 10))
    n_non = 100 - (round(val * 100) if key == "owner_frac" else 10)
    return max(alive_non, 0) / n_non


def fig_phase(seeds=10):
    alphas = [0.1, 0.25, 0.4, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10]
    specs = [("c_max", [1.2, 1.5, 2, 3, 5, 10, 30], "Satiation c_max (units an agent can use)"),
             ("owner_frac", [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.9], "Share of agents owning machines at start")]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    with Pool(12) as pool:
        for ax, (key, vals, ylabel) in zip(axs, specs):
            jobs = [(key, v, a, s) for v in vals for a in alphas for s in range(seeds)]
            res = np.array(pool.map(_cell, jobs)).reshape(len(vals), len(alphas), seeds).mean(-1)
            im = ax.imshow(res, origin="lower", aspect="auto", cmap=BLUES, vmin=0, vmax=1)
            ax.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas])
            ax.set_yticks(range(len(vals)), [f"{v:g}" for v in vals])
            for i in range(len(vals)):
                for j in range(len(alphas)):
                    ax.text(j, i, f"{res[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                            color="#ffffff" if res[i, j] > 0.6 else INK)
            ax.set_xlabel("Machine productivity alpha")
            ax.set_ylabel(ylabel)
            ax.set_title(f"Non-owners alive at round 600 (mean of {seeds} seeds)", loc="left", fontsize=10.5, color=INK)
            pp = abm.P(); a_star = max(pp.delta * pp.kappa / (pp.s * (1 - pp.delta)), pp.kappa / pp.payback)
            xs = np.interp(a_star, alphas, range(len(alphas)))
            ax.axvline(xs, color="#eb6834", lw=2, ls="--")
            pass
    fig.text(0.01, -0.03, "Dashed line: alpha* = delta kappa / (s (1 - delta)) = 0.34, where the machine stock stops decaying. To its right, machines grow until demand saturates.", fontsize=9, color=INK2)
    cb = fig.colorbar(im, ax=axs, shrink=0.85)
    cb.set_label("fraction of non-owners alive")
    fig.savefig(OUT / "fig3_phase.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_schematic()
    fig_dynamics()
    fig_phase()
    print("saved to", OUT)


# ---------------- Fig 4: agent-level view ----------------
def fig_agents(alpha=2.0, rounds=80, seed=0):
    from matplotlib.colors import ListedColormap
    cases = [("Baseline: owners keep surplus revenue", {}),
             ("Owners spend surplus on services from non-owners (A2)", {"owner_spend": True})]
    fig = plt.figure(figsize=(12, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.38, wspace=0.18)
    cmap = BLUES.copy()
    cmap.set_bad("#e6e5e0")
    for j, (title, kw) in enumerate(cases):
        h, _ = abm.run(abm.P(alpha=alpha, T=0, rounds=rounds, seed=seed, **kw), record=True)
        own = h[0]["owner_vec"]
        order = np.r_[np.where(own)[0], np.where(~own)[0]]
        C = np.array([x["c_vec"] for x in h]).T[order]
        A = np.array([x["alive_vec"] for x in h]).T[order]
        C = np.ma.masked_where(~A, C)
        ax = fig.add_subplot(gs[0, j])
        im = ax.imshow(C, aspect="auto", cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
        n_own = own.sum()
        ax.axhline(n_own - 0.5, color=SERIES[1], lw=1.5)
        ax.text(rounds - 1, n_own / 2, "owners", color="#ffffff", ha="right", va="center", fontsize=8.5)
        ax.text(rounds - 1, n_own + 4, "non-owners", color=INK, ha="right", va="top", fontsize=8.5,
                bbox=dict(fc=SURF, ec="none", pad=1))
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("Round"); ax.set_ylabel("Agent (owners first)")
        ax.set_yticks([])
        # money panel
        ax2 = fig.add_subplot(gs[1, j])
        M = np.array([x["m_real"] for x in h])
        Al = np.array([x["alive_vec"] for x in h])
        t = np.arange(len(h))
        for grp, col, lab in [(own, SERIES[0], "owners"), (~own, SERIES[1], "non-owners")]:
            mm = np.array([M[i][grp & Al[i]].mean() if (grp & Al[i]).any() else np.nan for i in t])
            ax2.plot(t, mm, color=col, lw=2, label=lab)
        ax2.set_yscale("log")
        ax2.set_title("Mean real money balance (money / price)", loc="left", fontsize=10.5, color=INK)
        ax2.set_xlabel("Round")
        clean(ax2)
        ax2.legend(frameon=False, fontsize=9)
    raster_axes = [ax for ax in fig.axes if ax.get_ylabel() == "Agent (owners first)"]
    cb = fig.colorbar(im, ax=raster_axes, shrink=0.95, pad=0.015, aspect=25)
    cb.set_label("units consumed per round (grey: failed)")
    fig.suptitle(f"Agent-level view, alpha = {alpha:g}, 10% owners (seed {seed})", x=0.01, ha="left",
                 color=INK, fontsize=12, y=0.95)
    fig.savefig(OUT / "fig4_agents.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------------- Fig: three regimes (E0) ----------------
def fig_regimes():
    import json, collections
    r = json.load(open(Path(__file__).parent / "results" / "E0_window.json"))
    g = collections.defaultdict(list)
    for x in r:
        g[x["alpha"]].append(x)
    al = np.array(sorted(g))
    def stat(key):
        return np.array([np.mean([x[key] for x in g[a]]) for a in al])
    pp = abm.P()
    a_star = pp.delta * pp.kappa / (pp.s * (1 - pp.delta))
    a_abs = 0.49
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axvspan(al.min() - 0.01, a_star, color="#cde2fb", alpha=0.5, lw=0)
    ax.axvspan(a_star, a_abs, color="#fbe3cf", alpha=0.6, lw=0)
    ax.axvspan(a_abs, al.max() + 0.01, color="#e6e5e0", alpha=0.7, lw=0)
    ax.plot(al, stat("labour_share"), color=SERIES[0], lw=2, marker="o", ms=5, label="labour share of income")
    ax.plot(al, stat("c_nonowner"), color=SERIES[1], lw=2, marker="o", ms=5, label="non-owner consumption (units)")
    ax.plot(al, stat("nonowner_alive"), color=SERIES[2], lw=2, marker="s", ms=5, label="share of non-owners alive")
    ax.axhline(pp.c_min, color=INK2, lw=1, ls="--")
    ax.text(al.min(), pp.c_min + 0.02, "subsistence c_min", fontsize=8, color=INK2)
    for x0, x1, lab in [(al.min(), a_star, "machines decay:\nno immiseration"),
                        (a_star, a_abs, "relative\nimmiseration only"),
                        (a_abs, al.max(), "absolute\nimmiseration")]:
        ax.text((x0 + x1) / 2, 1.13, lab, ha="center", va="center", fontsize=9, color=INK)
    ax.set_ylim(-0.03, 1.25)
    ax.set_xlim(al.min() - 0.01, al.max() + 0.01)
    ax.set_xlabel("Machine productivity alpha")
    ax.set_ylabel("Value after 2000 rounds (mean of 10 seeds)")
    clean(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0.06, 0.05))
    fig.savefig(OUT / "fig5_regimes.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------------- Fig: relaxations (E2) ----------------
def fig_relax():
    import json, collections
    r = json.load(open(Path(__file__).parent / "results" / "E2_relax.json"))
    g = collections.defaultdict(list)
    for x in r:
        g[(x["ell"], x["owner_spend"], x["glut"], x["alpha"])].append(x["c_nonowner"] if x["nonowner_alive"] > 0 else 0.0)
    al = sorted({x["alpha"] for x in r})
    combos = [(False, "prorata", "owners hoard, pro-rata glut (baseline)"),
              (False, "machine_first", "owners hoard, machine output sells first"),
              (True, "prorata", "owners spend surplus, pro-rata glut"),
              (True, "machine_first", "owners spend surplus, machine output sells first")]
    fig, axs = plt.subplots(1, 4, figsize=(14, 4.2), sharey=True)
    for ax, l in zip(axs, [0.0, 0.1, 0.3, 1.0]):
        for i, (o, gl, lab) in enumerate(combos):
            y = [np.mean(g[(l, o, gl, a)]) for a in al]
            ax.plot(al, y, color=SERIES[i], lw=2, marker="o", ms=5 + (1 if i == 0 else 0), label=lab,
                    ls="-" if gl == "prorata" else "--")
        ax.axhline(abm.P().c_min, color=INK2, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(al, [f"{a:g}" for a in al])
        ax.set_title("full automation (ell = 0)" if l == 0 else f"ell = {l:g} workers per machine", loc="left",
                     fontsize=10.5, color=INK)
        ax.set_xlabel("Machine productivity alpha")
        clean(ax)
    axs[0].set_ylabel("Non-owner consumption, last 50 rounds\n(0 = all non-owners failed)")
    axs[0].text(0.27, abm.P().c_min + 0.05, "subsistence", fontsize=8, color=INK2)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Relaxing the baseline assumptions (600 rounds, mean of 20 seeds)", x=0.01, ha="left", color=INK,
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_relax.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
