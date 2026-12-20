"""Read the actual CorticalTransformer receipts; no fabricated chart data."""
from pathlib import Path
import json
from statistics import mean
import math

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def load():
    a = read("results/phase3/frozen_audit.json")
    isolated = [v for v in a if v["variant"] == "isolated" and v["kind"] == "switch"]
    assert len(isolated) == 3
    cue = {}
    for kind in ("uniform", "direction_only"):
        cue[kind] = 100 * mean(next(p["accuracy"] for p in v["cue_sweep"]["held_layout"]["sweep"]
                                    if p["kind"] == kind and p["scale"] == .25)
                               for v in isolated)
    m = read("results/phase3/memory_transfer.json")
    transfer = {}
    for arm in ("fast", "slow"):
        runs = [v for v in m if v["memory"] == arm]
        assert len(runs) == 3
        transfer[arm] = [100 * mean(next(p["opposite_rule_donor_follows_donor"]
                                       for p in v["results"] if p["delay"] == t)
                                   for v in runs) for t in (1, 3, 5, 15)]
    h = read("results/phase3/memory_horizon.json")
    horizon = {arm: 100 * mean(v["held_layout"]["mean_silent"]
                              for v in h if v["memory"] == arm)
               for arm in ("fast", "slow")}
    result = read("results/phase4a/summary.json")
    runs = result["runs"]
    assert len(runs) == 3
    arms = ("untrained", "fixed", "adaptive", "bayes", "ablated", "shuffled")
    tables = {}
    for env in ("matched", "clean"):
        tables[env] = {}
        for arm in arms:
            rows = [v["evaluations"][env][arm] for v in runs]
            tables[env][arm] = {
                k: 100 * mean(v[k] for v in rows)
                for k in ("rule_accuracy", "payload_accuracy", "false_switch", "reversal_next")
                if all(v[k] is not None for v in rows)
            }
            tables[env][arm]["curve"] = [
                100 * mean(v["reversal_curve"][i] for v in rows)
                for i in range(5)
            ]
    return dict(cue=cue, transfer=transfer, horizon=horizon, tables=tables,
                settings=result["settings"], weights=runs[0]["weights"]["adaptive"])


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def replay(weights, contradiction):
    """Controlled replay, not an observed behavioral trajectory.

    Same trained seed-0 controller, same fixed action=1 and 16 good outcomes.
    One path receives one false alarm; the other repeated bad outcomes.
    s is the exact scalar recurrence in reversal.ErrorController, evaluated
    with Python floats (minor differences from float32).
    """
    s = 0.
    states = []
    feedback = [1] * 16 + ([0] * 5 if contradiction else [0] + [1] * 4)
    for r in feedback:
        error = r - sigmoid(s)
        confidence, surprise = math.sqrt(s*s+1e-6), math.sqrt(error*error+1e-6)
        b = weights["retain"] + weights["retain_conf"] * confidence + weights["retain_error"] * surprise
        c = weights["gain"] + weights["gain_conf"] * confidence + weights["gain_error"] * surprise
        s = sigmoid(b) * s + 8 * sigmoid(c) * error
        states.append(s)
    return states[15:]


if __name__ == "__main__":
    d = load()
    print(json.dumps(d, indent=2))
    print("Controlled replay:", replay(d["weights"], False), replay(d["weights"], True))
