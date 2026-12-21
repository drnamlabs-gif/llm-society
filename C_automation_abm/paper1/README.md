# Paper 1. Does automation impoverish those who do not own the machines?

Nam H. Le. drnamlabs.com, bunnyquant.com

Status: DRAFT design and first look (2026-12-20). Series plan in ../README.md (to write).
Code: ../abm.py (model), figs.py (figures). Novelty check: novelty_check.md.

## 1. Question

Marx predicted that mechanisation lowers labour's share of income and, under private ownership
of machines, impoverishes those who own only their labour. Musk predicts the opposite for AI:
abundance for all, with work optional. Paper 1 asks one narrow question:

**Under which conditions does automation, with no political response, push non-owners below
subsistence, and which model assumptions are necessary for that outcome?**

Politics (votes on tax, UBI or collective ownership) is excluded on purpose; it is Paper 4.
Paper 1 is the economic baseline every later paper builds on.

## 2. Model description (ODD protocol)

**Purpose.** Find the conditions under which automation lowers the labour share and drives
non-owners below subsistence, in a minimal monetary economy with self-interested agents.

**Entities and state variables.**
- Agents i = 1..N (N = 100): money m_i, machines k_i, alive flag, rounds-below-subsistence counter.
  A share `owner_frac` (default 0.1) owns all initial machines K0 = 10, split equally.
- Machines: each produces alpha units of the good per round with no labour; depreciation delta.
- Market: one good, one price p (sticky).

**Process overview and scheduling (one round).**
1. Production: every alive agent makes 1 unit by labour; each machine makes alpha units.
2. Investment: owners divert a share s of machine output into new machines (kappa goods each),
   but only if a machine would repay kappa within `payback` rounds at last round's sell-through.
3. Supply: labour output plus the non-invested machine output go to market.
4. Demand: each agent wants min(beta * m_i / p, c_max) units (spends a share beta of money,
   capped by satiation c_max).
5. Clearing: if demand < supply, every seller sells the same fraction (pro-rata) and the rest is
   unsold; if demand > supply, buyers are rationed pro-rata.
6. Payment: sellers receive p times units sold; buyers pay.
7. Price update: p <- p * (1 + lam * (D - S) / S), clipped.
8. Survival: an agent consuming below c_min for fail_k rounds in a row fails (exits; its money
   and machines disappear).

**Design concepts.** Emergence: labour share, wealth inequality, gluts and failures are not
programmed, they follow from the money circuit. Adaptation: owners' investment responds to sales.
Stochasticity: initial money U(5, 15) and which agents own machines.

**Initialisation and parameters.** N = 100, alpha in [0, 10], K0 = 10, owner_frac = 0.1,
s = 0.3, kappa = 5, delta = 0.02, payback = 20, beta = 0.6, c_min = 0.6, c_max = 3,
fail_k = 10, lam = 0.3, p0 = 1. Every one of these is a modelling choice to be justified or swept.

## 3. First look (figs/)

![schematic](figs/fig1_schematic.png)

![dynamics](figs/fig2_dynamics.png)

![phase](figs/fig3_phase.png)

What the base model does:
1. **One threshold, set by machine growth.** Non-owners fail if and only if machines have positive
   net growth, s * alpha / kappa > delta (alpha > 0.33 at default values). Below it the machine
   stock decays and everyone survives; above it, collapse is only a matter of time
   (alpha = 0.5 collapses at round 348, alpha = 2 at round 33).
2. **Ownership concentration does not matter.** With 50% or even 90% owners, every non-owner still
   fails (Fig 3, right). So the result is not about concentration.
3. **The real mechanism is the money circuit.** Owners are satiated at c_max and hoard the rest of
   their revenue; money drains from non-owners and never returns. Non-owners keep producing, but
   their goods are unsold (glut) and their income goes to zero.
4. **Low satiation plus high alpha partly rescues non-owners** (Fig 3, left, bottom right). Not yet
   understood; to diagnose before any claim.

## 4. Discussion: this is not yet evidence for Marx

The immiseration above follows from three assumptions built into the base model:
- A1 full automation: machines need no labour, so owners never hire.
- A2 hoarding: satiated owners save all surplus money; nothing returns to non-owners.
- A3 pro-rata glut: labour output and machine output are unsold in equal proportion.

A result that follows directly from its assumptions is a confirmation, not a discovery. Paper 1
becomes informative only by removing these assumptions one at a time and seeing which version of
"immiseration" survives. That is the paper.

## 5. Planned experiments (to agree before coding)

| Factor | Levels | Removes |
|---|---|---|
| Labour needed per machine (partial automation) | 0, 0.1, 0.3, 1 worker per machine, paid a wage | A1 |
| Owners' use of surplus | hoard / spend on a second good or service made by non-owners / lend | A2 |
| Glut rule | pro-rata / price competition (lowest cost sells first) | A3 |
| Satiation c_max | 1.2 to 30 | demand side |
| alpha | 0 to 10 | automation level |

Outcomes: labour share, non-owner consumption and survival, wealth Gini, unsold share, time to
first failure. Seeds: 20 per cell (cheap; one run takes well under a second).

Prediction to beat: if immiseration survives with partial automation, owner spending and price
competition, it is a robust Marxian result. If it vanishes once owners spend (A2), the finding is
Kaleckian ("workers spend what they get, capitalists get what they spend"), not Marxian, and that
distinction is itself the headline.
