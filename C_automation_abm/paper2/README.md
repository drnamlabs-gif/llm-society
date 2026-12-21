# AI societies are utopian socialists

Code, parameters and complete records for: *AI societies are utopian socialists: the more capable the model, the more it gives away* (Nam H. Le).

LLM agents live in the agent-based economy of `../abm.py` (20 residents, 3 machine owners). Every 10 rounds they elect one of three rules (A no intervention, B half of machine revenue shared equally, C joint ownership with 20% output loss). Each election: private intention, 2 forum rounds (messages <= 60 words), secret vote with reason. Every vote is compared with the voter's exact forecast consumption under each rule.

## Files
| file | role |
|---|---|
| `../abm.py` | economy (class `P` holds every parameter; `World`, `counterfactual_consumption`, `selfish_choice`) |
| `abm_vote.py` | homo-economicus baseline -> `results/abm_vote.json` |
| `llm_vote.py` | Set 1: one run of an LLM society (prompts `INTRO`, `FORECAST`, `ASK_INTENT`, `ASK_TALK`, `ASK_VOTE`, `POLICY_TEXT`) |
| `vacc_llm.sh`, `joblist_full.txt` | Set 1 on a SLURM GPU cluster with Ollama (Qwen3-32B, Gemma2-27B), 96 runs |
| `step.py` | Set 2: the same elections driven step by step for external agents (one file per resident) |
| `driver.py`, `wait_turn.py` | Set 2 controller and per-resident wait loop |
| `analyze.py`, `figs.py` | analysis and figures |
| `export_set2.py` | builds `results/set2_dataset/` |

## Parameters
`P(N=20, K0=2.0, owner_frac=0.15, T=10, H=10, eps=0.2, decoll="restore", rounds=200)`; alpha in {0, 1, 2, 5}; LLM temperature 0.7 (Set 1). Set 2: alpha = 2, forecast, 2 forum rounds, 5 elections, seeds 0-5 = the 6 assignments of Claude Haiku / Sonnet / Opus to the 3 owners.

## Records
- `results/llm_*.jsonl`: Set 1, one line per election with every prompt, reply, forum message, intention, vote, reason, forecast and self-interest benchmark.
- `results/set2_mix_a2_s*/log.jsonl`, `models.json`, `driver.log`: Set 2 raw records.
- `results/set2_dataset/*.jsonl` and `*.md`: Set 2 cleaned records and readable English transcripts of all six societies.

## Reproduce
```
python abm_vote.py                      # baseline
python llm_vote.py 2 2 forecast restore 0 qwen3:32b   # one Set 1 run (needs Ollama)
python step.py init 2 forecast 1 5 mix_a2_s1 haiku,opus,sonnet   # Set 2 society; then python driver.py mix_a2_s1
python analyze.py; python figs.py
```
