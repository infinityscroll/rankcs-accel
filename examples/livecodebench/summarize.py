"""Audit two LiveCodeBench paired replays. Running this command needs no network."""

import argparse
import json
import math
from pathlib import Path

from lcb import URL, PIN, SHA


def summarize(folder, looks, seeds):
    ratios = []
    timings = {"ilp": 0.0, "fast-ilp": 0.0}
    solves = dict.fromkeys(timings, 0)
    versions = set()
    for seed in seeds:
        path = folder / f"look{looks}_seed{seed:03d}.json"
        d = json.loads(path.read_text())
        expected = dict(
            seed=seed,
            items=1055,
            models=28,
            looks=looks,
            alpha=0.05,
            protocol="fixed, mixture, no retirement",
            decisions_per_run=28 * 27 * looks,
            status="match",
            source=URL,
            source_sha256=SHA,
            source_revision=PIN,
        )
        if any(d[k] != v for k, v in expected.items()) or len(d["runs"]) != 2:
            raise ValueError(f"{path.name} has a failed check or a different design")
        versions.add(tuple(sorted(d["versions"].items())))
        updates = d["shared_update_seconds"]
        if not math.isfinite(updates) or updates <= 0:
            raise ValueError(f"Invalid shared cost in {path.name}")
        for number, r in enumerate(d["runs"]):
            if r["mismatches"] or r["first_different_item_count"] is not None:
                raise ValueError(f"Different decisions in {path.name}")
            elapsed = {}
            for name in timings:
                entry = r[name]
                t = entry["solver_seconds"]
                count = entry["ilp_solves"]
                if (
                    entry["failed"]
                    or entry["unresolved"]
                    or not math.isfinite(t)
                    or t <= 0
                    or type(count) is not int
                    or count < 0
                    or count != d["runs"][0][name]["ilp_solves"]
                ):
                    raise ValueError(f"Check {name} in {path.name}")
                if number == 0:
                    solves[name] += count
                elapsed[name] = updates + t
                timings[name] += elapsed[name]
            ratio = elapsed["ilp"] / elapsed["fast-ilp"]
            if not math.isclose(ratio, r["speedup_including_updates"], rel_tol=1e-12):
                raise ValueError(f"Inconsistent speed ratio in {path.name}")
            ratios.append(ratio)
    if len(versions) != 1:
        raise ValueError("Do not pool across software environments")
    return {
        "looks": looks,
        "orders": len(seeds),
        "repeats_per_order": 2,
        "versions": dict(versions.pop()),
        "directed_decisions_counting_each_order_once": 28 * 27 * looks * len(seeds),
        "ilp_solves_counting_each_order_once": solves,
        "mean_seconds_per_pass_including_updates": {
            name: total / len(ratios) for name, total in timings.items()
        },
        "aggregate_speedup": timings["ilp"] / timings["fast-ilp"],
        "min_and_max_pass_speedup": [min(ratios), max(ratios)],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder", nargs="?", type=Path, default=Path(__file__).with_name("records")
    )
    folder = p.parse_args().folder
    panels = [(10, range(2, 12)), (100, range(2, 4))]
    print(
        json.dumps(
            [summarize(folder, looks, seeds) for looks, seeds in panels], indent=2
        )
    )
