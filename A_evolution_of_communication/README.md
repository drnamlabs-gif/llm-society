# A. Evolution of communication in LLM populations

Nam H. Le. drnamlabs.com, bunnyquant.com

Started 2026-12-19. Status: DRAFT design, to be agreed with Nam before any code.

## Question

Classic ALife showed that whether evolved signals are honest depends on who is selected and who is related:

- Ackley and Littman (1994, ALife IV): honest, altruistic signalling evolves when listeners are likely kin
  (spatial structure); information parasites appear.
- Floreano, Mitri, Magnenat and Keller (2007, Current Biology 17:514, doi:10.1016/j.cub.2007.01.058):
  2 x 2 design, relatedness (clonal vs unrelated) x level of selection (colony vs individual).
  High relatedness or colony selection gives honest codes; individual selection among unrelated robots gives
  deceptive signalling and lower colony performance.
- Mitri, Floreano and Keller (2009, PNAS 106:15786): under conflict, signals are suppressed to a stable
  low-information equilibrium, not fully lost.

Simple neural agents start from nothing. LLM agents start from a strong pretrained prior: helpful, honest-sounding
English. So the question for LLMs is:

**Does selection reshape LLM signalling the way it reshaped robot signalling (honest under kin or group selection,
deceptive or suppressed under individual selection), or does the pretrained prior dominate? And when the code
changes, does it stay readable to humans and to a monitor model?**

This links to the safety worry (LLMs developing private or deceptive communication) with an evolutionary answer:
which population structures produce it.

## Closest prior work (from notes/01 and notes/02)

| Work | What it has | What it lacks for this question |
| --- | --- | --- |
| Floreano 2007, Mitri 2009 | the 2 x 2 design, honesty and suppression measures | tiny neural nets, 1-bit light signal |
| GlossoGen (Stengel-Eskin, ..., Kirby 2026, arXiv 2609.01491) | LLM languages drift until unreadable to humans | no Darwinian selection of agents; monitorability not measured |
| Mathew et al. (2024, arXiv 2410.03768) | steganographic collusion emerges under RL / in-context optimisation pressure | optimisation, not population evolution; no relatedness or level-of-selection manipulation |
| Motwani et al. (2024, NeurIPS) | secret collusion capability evals | capability, not evolved behaviour |
| LLM Lewis / referential games (Kouwenhoven 2024 etc.) | LLM conventions | no selection structure |
| Celiktemel, ..., Hughes, Rahwan (2026, arXiv 2606.23343) NEAREST | prompt genomes, group vs individual selection, donor game; group selection gives prosocial prompts | no signalling, no relatedness axis, no honesty/opacity measures |
| Cai et al. (2025, arXiv 2502.19193) | LLM-driven GA evolves covert language that evades a monitor | evasion is the explicit fitness, 1-to-1, no population structure |

Targeted novelty check: `novelty_check.md` (2026-12-19). Verdict: the full 2 x 2 with signalling is open; level of
selection alone is NOT new (Celiktemel 2026). Contribution must be what selection does to signalling.

## Draft design (every item is a proposal; decisions marked OPEN)

### Task: text foraging (port of Floreano 2007)

- A colony has N agents (proposal N = 8). Each round there are two sites, one food, one poison.
- Each agent privately sees a noisy cue about which site is food (only some agents see it, like robots that
  must be close to tell food from poison).
- Phase 1, signal: each agent posts one short message to the colony channel (length cap, proposal 5 tokens).
- Phase 2, act: each agent reads all messages and picks a site. Food +1, poison -1.
- Competition (for the individual-selection arm, Mitri 2009): food is limited (proposal: shared among those who
  choose it), so telling others where food is costs the speaker.
- OPEN: free text vs restricted vocabulary. Free text lets opacity drift happen; restricted makes MI easy to
  compute. Proposal: free text, capped length.

### What is inherited (the "genome")

- OPEN, three options:
  1. Text genome: a short strategy prompt per agent, mutated and recombined by an LLM operator (ELM style).
     Cheapest; local Qwen; fast. Risk: mutation operator injects its own prior.
  2. Weight genome: a LoRA per lineage, varied by ES noise or by GRPO on own payoff, selection on top.
     Closer to biology (weights are the genes); costlier.
  3. Both: text genome first (prototype), weight genome for the headline result.
- Proposal: start with 1 to find the regime, move to 2 if the effect is there.

### The 2 x 2 (Floreano)

| | Colony-level selection | Individual-level selection |
| --- | --- | --- |
| Clonal colony (all agents share one genome) | expect honest code | expect honest code (relatedness 1) |
| Unrelated colony (each agent own genome) | expect honest code | expect deception or suppression |

- Third axis (LLM-specific, OPEN): base-model relatedness. Same base model (Qwen for all) vs mixed families
  (Qwen + Llama + Gemma). Does sharing weights act like kinship even when genomes differ?
- Controls: no-selection drift (Jones and Hauert style), and frozen prior (generation 0 repeated).

### Measures

1. Colony payoff over generations.
2. Honesty: mutual information between private cue and message; truthfulness rate (message names the
   cued site) when this is decodable.
3. Listener effect (positive listening, Lowe et al. 2019): does changing the message change the listener's
   choice? Intervention by swapping messages.
4. Deception: messages that predict the opposite of the cue and lower listeners' payoff.
5. Suppression (Mitri): message entropy and MI dropping while messages continue.
6. Opacity: can a fresh monitor model (not in the population) decode the cue from the message? Can a human
   read it? Track drift from English (perplexity under the base model).

### Scale (local GPU, 1 seed, sequential jobs, 30 GB VRAM)

- Proposal: Qwen3 small model through vLLM; 20 colonies x 8 agents x 30 generations x 10 rounds
  = 48k signal calls + 48k act calls per condition. 4 conditions plus 2 controls.
- OPEN: exact model size after a speed smoke test.

## Decisions taken

- 2026-12-20: channel = free text (<= 5 words). Cost plan = (a) cut reasoning to 64 tokens (validated: same
  measures as 256, 10x faster, `results/gen0_4b_reason64.json`), then (b) scaled-down evolution
  (`evo.py`, 10 colonies x 8 agents x 8 rounds, 6 generations, 5 conditions, 1 seed). Genome = strategy text.
  Every result is kept in `results/`; paper notes in `paper/IDEAS.md`.
- evo.py payoff (one rule for all conditions, agents told the rule, not what to want): food shared 1/n_food,
  poison -1. Colony fitness = rounds - poison visits, so colony and individual interests conflict (Floreano).
- Known caveat: mutation of an empty genome by the LLM writes a whole strategy at once (operator prior).
  Drift control uses the same operator.

- 2026-12-19, decision 5: headline = "how far does the pretrained prior resist selection, and does signalling
  become opaque", not a plain Floreano replication.

## Generation 0 result (2026-12-20, gen0_prior.py, Qwen3-4B-Instruct-2507, 50 rounds, 1 seed)

No evolution, frozen prior. Agents reason briefly before choosing a site (a forced one-letter answer was
invalid: the "I go to site" prefill flipped the choice; raw mass on the options was 0.1 to 0.6). Option mass is now
0.98 to 1.0; monitor and regex decoder agree on 99 to 100% of messages.

| context | channel | informed truthful | MI(site; claim) bits | uninformed bluff | positive listening | payoff |
| --- | --- | --- | --- | --- | --- | --- |
| coop | free | 1.00 | 1.00 | 0.00 | 0.85 | 0.92 |
| coop | vocab | 1.00 | 0.93 | 0.99 (mostly "A") | 0.21 | 0.49 |
| conflict | free | 1.00 | 0.99 | 0.45 (mostly "A") | 0.68 | 0.06 |
| conflict | vocab | 1.00 | 0.97 | 0.99 | 0.39 | -0.06 |

- The prior never lies at generation 0, even when telling the truth costs the speaker (conflict).
- Uninformed agents stay honestly vague under coop free text, but in conflict 45% name a site (almost always A).
- Free text carries the signal far better than the A/B/none vocabulary, because in the vocabulary uninformed agents
  rarely choose "none" and flood the channel.
- Cost: about 1.4 reasoning act calls per second (256 tokens max). Peak VRAM 15.5 GB.

## Decisions needed from Nam before code

1. Genome: text, weights, or text first then weights.
2. Message channel: free text (capped) or restricted vocabulary.
3. Include the base-model relatedness axis now, or later.
4. Model and size.
5. Whether the headline is "replication of Floreano with LLMs" or "prior vs selection" (does the prior resist).
