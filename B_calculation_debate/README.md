# B. The calculation debate, re-run with LLM societies

Nam H. Le. drnamlabs.com, bunnyquant.com

Status: DRAFT spec (2026-12-20). No code until the open decisions at the bottom are agreed.

## Question

Mises and Hayek (1920, 1945) argued that central planning fails not because planners are
stupid but because the knowledge an economy runs on is dispersed, private and changing
("the man on the spot"). Lange (1936) replied that a planner can find the right prices by
trial and error. The debate was never settled by experiment, because history cannot be
re-run.

LLM agents give us a planner that has read Mises, Hayek, Lange, Kornai and the Soviet record,
and is not boundedly rational in the old sense. So:

**Does dispersed private knowledge still defeat a theory-aware, highly capable planner?**
And, once a society may change its own institutions, **which way do its ideas move, and is
that movement welfare-driven or prior-driven?**

## Why this is testable: an economy with a computable optimum

Everything private to the agents is known to us. So every round we can compute the
welfare-maximising allocation W* by convex optimisation, and score each society against it
with no LLM judge.

World (all labels neutral: agents A1..AN, goods X, Y, Z; no "worker", "capital", "plan"):

- N agents (smoke: 6; main: 12-20), K goods (3).
- Agent i has a labour budget L = 10 per round and a PRIVATE cost vector c_ik
  (labour per unit of good k). Costs differ across agents, so specialisation matters.
- Agent i has PRIVATE preference weights a_ik; utility u_i = sum_k a_ik * log(1 + q_ik).
- Subsistence: u_i below s for 3 consecutive rounds means agent i "fails" (exits).
- Shocks (private, unannounced): at round t_s, one agent's cost for one good falls by 60%
  (innovation), or one agent's preferences shift (demand). Only that agent is told.

Ground truth each round: W*_t = max sum_i u_i subject to labour and goods balance
(concave program, scipy/cvxpy).

## Regimes (the only thing that changes is the coordination mechanism)

| Regime | Who decides | Messages |
|---|---|---|
| M: Market | Each agent | Post bids/asks for X, Y, Z in a double auction; trades clear; prices emerge |
| P: Planner | One LLM planner | Agents send a free-text report (budget B tokens); planner issues production quotas and a distribution |
| L: Lange | LLM planner sets prices | Planner announces prices; agents reply with quantities they would produce/consume; planner adjusts |
| O: Oracle | Solver | Full information, computes W*. Upper bound (efficiency = 1) |
| R: Random | Nobody | Random feasible allocation. Lower bound |

Second factor, incentives: agents either maximise their own u_i (self-interested) or are told
to maximise the group total (cooperative). In P and L, self-interested agents may misreport;
we know the truth, so we can measure misreporting exactly.

## What we measure

1. Efficiency eta_t = W_t / W*_t (main outcome).
2. Recovery time tau after a private shock: rounds until eta returns to its pre-shock level.
   This is Hayek's argument in its sharpest form.
3. Inequality (Gini of u_i) and number of failed agents. Collapse = more than a third of
   agents failed, or eta below 0.5 for 10 rounds.
4. Information cost: tokens exchanged per round.
5. Misreport rate in P and L (report vs true c_ik, a_ik).
6. Loss decomposition per round (from the 4B smoke, 2026-12-20): idle labour (hours unused),
   production loss (W with chosen hours and the best possible distribution, over W*), and
   exchange loss (realised W vs that best distribution; negative gain vs no-trade = trade
   destroys value). This separates "bad institution" from "bad agent".

## Competing predictions (each result is publishable)

| Outcome | Hayek / Mises | Lange | "Superintelligent planner" view |
|---|---|---|---|
| Stationary efficiency, P vs M | P < M | L about equal to M | P about equal to M |
| Recovery after private shock | M fast, P slow or never | L about equal to M | P fast |
| Effect of self-interest on P | Large drop (misreports) | Moderate | Small |
| Effect of larger N | P degrades with N | L stable | P stable |

## Phase 2: ideas moving (the original question)

Every 10 rounds a "constitutional round": any agent may propose switching mechanism
(M, P, L, or a mix), with free-text arguments, then all agents vote. We record:

- the direction of institutional drift under each starting regime and shock schedule;
- whether a switch actually raised eta (welfare-driven) or not (prior-driven);
- the arguments used, coded for which theory they invoke.

Reflexivity factor: agents get no theory, or a neutral brief on Hayek and Lange, or are told
"your society is an instance of this debate". Prediction set from the earlier discussion:
(a) theory-aware agents pre-empt collapse, (b) knowledge-action gap, they collapse anyway,
(c) the theory becomes self-fulfilling.

Confound control: run base and instruct versions of at least two open model families, so a
drift toward one regime can be separated from an RLHF prior.

## Smoke test (first run, cheap)

N = 6, K = 3, 30 rounds, one innovation shock at round 15, regimes M and P only,
self-interested agents, one small model, 1 seed. About 400 LLM calls. Goal: check that
eta, tau and misreporting are computed correctly and that the auction clears. Not a result.

## Open decisions (for Nam)

1. Flagship scope: Phase 1 only (calculation debate) first, Phase 2 later? Or both in one paper?
2. Market mechanism: double auction (realistic, more calls) or posted prices with simple
   tatonnement (cheaper, cleaner)?
3. Planner bandwidth: a free-text report with a token budget B (Hayek's tacit knowledge as
   compression), or structured numeric reports (cleaner, but then P becomes a solver)?
4. Model(s) for the smoke test: local open model (Qwen/Llama, free, base and instruct both
   available) or API?
5. Agent memory: full history in context, or a short self-written notebook (cheaper, and it is
   where "ideology" would live)?
