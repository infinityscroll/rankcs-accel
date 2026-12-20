from pathlib import Path
import csv
from collections import defaultdict
from statistics import mean


def load(path):
    with Path(path).open() as f:
        data = {}
        for r in csv.DictReader(f):
            key = (r["panel"], int(r["seed"]), r["grid"], r["solver"])
            if key in data:
                raise ValueError("duplicate")
            data[key] = r
        return data


def spread(root):
    rows = {}
    with (root / "spread.csv").open() as f:
        for d in csv.DictReader(f):
            k = d["panel"], int(d["seed"]), d["grid"]
            if (
                k in rows
                or d["returned"] != "1"
                or d["correct"] != "1"
                or any(int(d[x]) for x in ("wrong_pair", "failed", "unresolved"))
            ):
                raise ValueError(f"inspect spread panel {k}")
            rows[k] = int(d["capped"])
    panels = ("arc", "gsm8k", "hellaswag", "mmlu", "winogrande")
    if len(rows) != 1000:
        raise ValueError("wrong number of spread replays")
    for p in panels:
        totals = [
            sum(rows[p, i, g] for i in range(2, 102)) for g in ("default", "extended")
        ]
        print(p, "spread", totals[0] / 100, totals[1] / 100)


def audit(root):
    all_runs = load(root / "recorded.csv")
    tested = load(root / "audit-first5.csv")
    for source, keys, num in [
        (all_runs, ["fast", "shortcut"], 100),
        (tested, ["fast", "ilp"], 5),
    ]:
        if set(source) != {
            (p, i, g, k)
            for k in keys
            for g in ["default", "extended"]
            for i in range(2, 2 + num)
            for p in ["mmlu", "hellaswag"]
        }:
            raise ValueError("incomplete replay")
        for row in source.values():
            if (
                any(int(row[x]) for x in ["failed", "wrong_pair", "unresolved"])
                or row["returned"] != row["correct"]
                or (int(row["returned"]) == 0 and int(row["capped"]) != 10**7)
            ):
                raise ValueError(row)
    for (p, i, g, _), row in tested.items():
        baseline = all_runs[p, i, g, "fast"]
        if any(
            row[x] != baseline[x]
            for x in ["reports", "capped", "returned", "correct", "history"]
        ):
            raise ValueError(f"disagreement on {p} {i} {g}")
    aggs = defaultdict(list)
    for (p, i, g, k), row in all_runs.items():
        aggs[p, g, k].append(row)
    for key, rows in sorted(aggs.items()):
        print(
            *key,
            sum(int(v["returned"]) for v in rows),
            mean(int(v["capped"]) for v in rows),
        )
    mask = sum(int(v["reports"]) for k, v in tested.items() if k[-1] == "fast")
    print("matching reports and decisions", mask, mask * 380)
    for k in ["ilp", "fast"]:
        rows = [v for key, v in tested.items() if key[-1] == k]
        print(
            k,
            "integer solves",
            sum(int(v["integer_solves"]) for v in rows),
            "solver seconds",
            sum(float(v["solver_seconds"]) for v in rows),
        )


if __name__ == "__main__":
    audit(Path(__file__).parent)
    spread(Path(__file__).parent)
