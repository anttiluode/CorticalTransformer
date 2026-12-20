"""Aggregate completed experiment receipts equally over seeds, not over tokens."""
import argparse
import collections
import json
from pathlib import Path
import numpy as np

def collect(directories):
    rows=collections.defaultdict(list)
    for folder in directories:
        for path in sorted(Path(folder).rglob("report.json")):
            r=json.loads(path.read_text())
            task=r["task"].get("name","lookup")
            rows[(task,r["variant"])].append(r)
    for k,rs in rows.items():
        seeds=[r["seed"] for r in rs]
        if len(set(seeds))!=len(seeds):
            raise ValueError(f"duplicate seeds for {k}: {seeds}")
        config={json.dumps(r["config"],sort_keys=True) for r in rs}
        budgets={(r["train_steps"],r["batch"],r["eval_size"],r["lr"]) for r in rs}
        if len(config)>1 or len(budgets)>1:
            raise ValueError(f"mixed configuration/training budgets for {k}")
    return rows

def markdown(rows):
    out=["| Task | Variant | Seeds | IID accuracy | Absent accuracy | OOD accuracy | Max incoming gain |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for (task,variant),rs in sorted(rows.items()):
        def mean_metric(metric,split="iid"):
            vals=[r["scores"][split][metric] for r in rs if r["scores"][split][metric] is not None]
            return f"{100*np.mean(vals):.1f}%" if vals else "n/a"
        maxg=max(r["scores"]["iid"]["max_gain_sum"] for r in rs)
        out.append(f"| {task} | {variant} | {len(rs)} | {mean_metric('accuracy')} | "
                   f"{mean_metric('absent_accuracy')} | {mean_metric('accuracy','ood_held_key_value_pair')} | {maxg:.3f} |")
    return "\n".join(out)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories",nargs="+",type=Path)
    args=parser.parse_args()
    print(markdown(collect(args.directories)))
if __name__=="__main__":
    main()
