"""Check and summarize a complete 100-order MU-Bench replay, offline."""

import argparse
import csv
from pathlib import Path
from statistics import mean


def audit(path):
    keys = {(k, 1, m) for k in (1, 3, 5) for m in ("fast", "shortcut")}
    keys.update(
        {
            (3, 0, "fast"),
            (3, 0, "shortcut"),
            (3, 1, "ilp"),
            (3, 1, "bonf"),
            (3, 1, "deterministic"),
        }
    )
    runs = {key: {} for key in keys}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            name = row.pop("method")
            vals = {s: int(v) for s, v in row.items()}
            key = vals.pop("k"), vals.pop("retire"), name
            seed = vals.pop("seed")
            if key not in keys or seed in runs[key]:
                raise ValueError("unexpected or duplicate run")
            if any(vals[x] for x in ("wrong", "failed", "full_fallback", "unresolved")):
                raise ValueError(f"inspect {name}, seed {seed}")
            if (
                not 1 <= vals["looks"] <= 100
                or vals["last"] != (4270 * vals["looks"] + 99) // 100
                or not 0 <= vals["judgments"] <= min(vals["cells"], 19276)
                or not vals["last"] <= vals["cells"] <= vals["last"] * 12
                or vals["ilps"] < 0
            ):
                raise ValueError(f"invalid counts in {name}, seed {seed}")
            runs[key][seed] = vals
    if any(set(d) != set(range(2, 102)) for d in runs.values()):
        raise ValueError("expected seeds 2 through 101 for every method")
    for seed, record in runs[3, 1, "ilp"].items():
        fast = runs[3, 1, "fast"][seed]
        if any(record[x] != fast[x] for x in record if x != "ilps"):
            raise ValueError(f"exact runs disagree on seed {seed}")
    return runs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "path", type=Path, nargs="?", default=Path(__file__).with_name("records.csv")
    )
    data = audit(p.parse_args().path)
    print("   k retire method         mean   min   max    reports   ILPs")
    for (k, retire, method), runs in sorted(data.items()):
        counts = [v["judgments"] for v in runs.values()]
        reports = sum(v["looks"] for v in runs.values())
        solves = sum(v["ilps"] for v in runs.values())
        print(
            f"{k:4} {retire:6} {method:13} {mean(counts):8.2f} {min(counts):5} "
            f"{max(counts):5} {reports:6} {solves:6}"
        )
    a, b = data[3, 1, "fast"], data[3, 1, "shortcut"]
    differences = [b[i]["judgments"] - a[i]["judgments"] for i in a]
    saving = sum(differences) / sum(v["judgments"] for v in b.values())
    print(
        f"Top three vs shortcut   {sum(d > 0 for d in differences)} fewer, "
        f"{differences.count(0)} tied, {sum(d < 0 for d in differences)} more"
    )
    print(f"Mean reduction   {mean(differences):.2f} judgments ({saving:.3%})")
    print(
        f"Comparisons per exact solver   {132 * sum(v['looks'] for v in a.values()):,}"
    )
