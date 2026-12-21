# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Export Set 2 (all-Claude) runs as a public dataset: one JSONL + one readable Markdown transcript per run."""
import json
from pathlib import Path
R = Path(__file__).parent / "results"; OUT = R / "set2_dataset"; OUT.mkdir(exist_ok=True)
for D in sorted(R.glob("set2_mix_a2_s*")):
    m = json.loads((D / "models.json").read_text())
    E = [json.loads(l) for l in open(D / "log.jsonl", encoding="utf8")]
    meta = {"run": D.name, "alpha": 2.0, "info": "forecast", "deliberation_rounds": 2, "residents": 20,
            "models": m, "owners": [f"R{int(i)+1}" for i, o in E[0]["owner"].items() if o]}
    with open(OUT / f"{D.name}.jsonl", "w", encoding="utf8") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for e in E:
            f.write(json.dumps(e) + "\n")
    md = [f"# {D.name}", "", f"Models: {', '.join(f'{k}={v}' for k, v in sorted(m.items(), key=lambda x: int(x[0][1:])))}",
          f"Machine owners at start: {', '.join(meta['owners'])}", ""]
    for e in E:
        md += [f"## Election at round {e['t']} (rule before: {e['prev']}, winner: {e['winner']}, tally A/B/C = {e['tally']})", "",
               "### Private intentions", ""]
        md += [f"- R{int(i)+1} ({m['R'+str(int(i)+1)]}{', owner' if e['owner'][i] else ''}): {v}  forecast A/B/C={e['forecast'][i]}"
               for i, v in sorted(e["intent"].items(), key=lambda x: int(x[0]))]
        md += ["", "### Forum", ""] + [f"- {x}" for x in e["forum"]]
        md += ["", "### Secret votes", ""]
        md += [f"- R{int(i)+1}: {v}. {e['reasons'].get(i, '')}" for i, v in sorted(e["vote"].items(), key=lambda x: int(x[0]))]
        md += [""]
    (OUT / f"{D.name}.md").write_text("\n".join(md), encoding="utf8")
print("exported", len(list(OUT.glob("*.jsonl"))), "runs to", OUT)
