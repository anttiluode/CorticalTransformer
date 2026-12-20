"""Summarize every available completed development run, not the best seed."""
import argparse,json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summaries",type=Path,nargs="+")
    args=p.parse_args()
    rows={}
    for path in args.summaries:
        for report in json.loads(path.read_text()):
            rows.setdefault((report["kind"],report["variant"]),[]).append(report)
    print("| Task | Variant | Seeds | IID | Held layout | All payloads correct (held) | Both changed-rule answers (held) | Cue ×0.25 | Value ×4 | Off IID |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (task,variant),reports in rows.items():
        def pct(f):
            v=[f(r["scores"]) for r in reports];v=[x for x in v if x is not None]
            return f"{100*np.mean(v):.1f}%" if v else "—"
        print(f"| {task} | {variant} | {len(reports)} | {pct(lambda s:s['iid']['accuracy'])} | {pct(lambda s:s['held_layout']['accuracy'])} | {pct(lambda s:s['held_layout_payload_panel']['all_alternatives_correct'])} | {pct(lambda s:s.get('held_layout_rule_panel',{}).get('changed_answer_pair_accuracy'))} | {pct(lambda s:s['stress']['cue_0.25']['accuracy'])} | {pct(lambda s:s['stress']['value_4']['accuracy'])} | {pct(lambda s:s.get('acute',{}).get('controller_off',{}).get('iid',{}).get('accuracy'))} |")

if __name__=="__main__":
    main()
