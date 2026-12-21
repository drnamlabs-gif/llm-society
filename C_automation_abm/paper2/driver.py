# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Set 2 driver: whenever every living resident has replied to the pending stage, submit and open the next stage."""
import json, subprocess, sys, time
from pathlib import Path
tag = sys.argv[1]
D = Path(__file__).parent / "results" / f"set2_{tag}"
while True:
    p = json.loads((D / "pending.json").read_text())
    if p["stage"] == "done":
        print("RUN DONE", flush=True); break
    need = [f"R{int(i) + 1}.txt" for i in p["prompts"]]
    if all((D / "out" / f).exists() and (D / "out" / f).stat().st_size > 0 for f in need):
        time.sleep(1)
        r = subprocess.run([sys.executable, "step.py", "submit", tag, "auto"], capture_output=True, text=True,
                           cwd=Path(__file__).parent)
        print(r.stdout.strip(), r.stderr.strip()[-300:], flush=True)
        if r.returncode:
            print("SUBMIT FAILED", flush=True); break
    time.sleep(2)
