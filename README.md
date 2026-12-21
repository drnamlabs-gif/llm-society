# LLM societies: evolution, cooperation, cultural evolution, cumulative culture, emergence

Nam H. Le. drnamlabs.com, bunnyquant.com

Started 2026-12-19.

## Why this folder exists

ALife has studied societies of simple agents for decades: evolving neural-net agents that
learn to communicate, cooperate, copy each other and accumulate culture. The agents were
tiny, so the "culture" was a few bits. LLM agents now make it possible to run the same
questions with agents that carry real language and real ideas.

The research line is the old ALife programme, re-run with LLM agents:

- evolution in populations of LLM agents (selection, inheritance, variation);
- cooperation (social dilemmas, commons, reciprocity);
- cultural evolution (transmission, drift, biases, conventions);
- cumulative culture (the ratchet: do later generations build on earlier ones?);
- emergence (norms, roles, institutions, languages that nobody wrote in).

## Connection to my own prior work

- Rogers paper (arXiv 2611.06022, TMLR revision): model collapse as lossy transmission and
  Rogers' paradox. Cultural evolution theory applied to LLM lineages.
- Two loops (projects/two-loops-baldwin): Rogers vs Henrich regimes, critical social learning,
  cumulative ratchet on hard tasks (chainlock).
- llms-as-evolution/IDEAS.md C1: reconstruction operator (imitation through language
  descriptions, Heyes-faithful), the ratchet experiment.
- open-endedness folder (projects/open-endedness): field notes on OE.

## Starting point (2026-12-19 discussion)

- E.O. Wilson, The Origins of Creativity (2017): creativity began around the Paleolithic
  campfire (storytelling, bonding); aesthetic preference is evolved (optimum complexity);
  humans live in an audiovisual umwelt bubble.
- Jones and Hauert, Emergent Culture in Minimal LLM Systems (arXiv 2606.30668, ALife 2026):
  3 LLM agents, a shared decaying text store, "Explore and play!", 100 cycles. Roles, shared
  vocabulary and long-range coherence emerge. No selection, no fitness, no audience.
- Gap noted: transmission exists in the LLM-society papers seen so far; selection by an
  audience with evolved taste, and a non-human umwelt, do not.

## Files

| File | What it holds |
| --- | --- |
| `notes/01_classic_alife.md` | Before LLMs: evolution/emergence of communication (Ackley & Littman, Werner & Dyer, Steels, Kirby, Floreano/Mitri, deep MARL), cooperation, cultural evolution, cumulative culture, artificial worlds |
| `notes/02_llm_societies.md` | LLM-agent societies 2023 to now, incl. LLM-LLM communication and collusion worries |
| `notes/03_social_creativity.md` | Wilson, Boden, Martindale; coevolving creators and critics; homogenization; umwelt |
| `notes/04_social_origins_of_self.md` | Social origins of self-models and theory of mind; LLM introspection and ToM |
| `notes/05_gaps.md` | Open questions and where I am placed to contribute (after 01 to 04) |
| `A_evolution_of_communication/` | Direction A (chosen 2026-12-19): Floreano 2007 / Ackley and Littman port to LLM populations; honesty, deception, opacity under relatedness x level of selection |

## Standing rules

- Every claim carries author, year, venue and DOI/arXiv. Unverified items are marked.
- What a paper asserts and what it showed are recorded separately.
- Novelty check before any experiment (no salami). Define the problem together before code.
- 1 seed to prototype; local GPU for smoke, sequential jobs, 30 GB VRAM cap.
