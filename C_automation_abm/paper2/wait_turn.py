# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Blocks until resident R<k> has a new question (prints NEW) or the run is over (prints DONE)."""
import json, sys, time
from pathlib import Path
k, tag = sys.argv[1], sys.argv[2]
D = Path(__file__).parent / "results" / f"set2_{tag}"
t0 = time.time()
while time.time() - t0 < 540:
    p = json.loads((D / "pending.json").read_text())
    if p["stage"] == "done" or str(int(k[1:]) - 1) not in p["prompts"]:
        print("DONE"); sys.exit()
    if not (D / "out" / f"{k}.txt").exists() and (D / "in" / f"{k}.txt").exists():
        print("NEW"); sys.exit()
    time.sleep(2)
print("WAIT")
