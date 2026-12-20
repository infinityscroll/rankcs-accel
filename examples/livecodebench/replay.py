"""Source-pinned replay. Run with Python 3.12 and rankcs-accel 0.1.0 installed."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen
from lcb import parse, URL, PIN, SHA
from rankcs_accel.check import compare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--file", type=Path, help="Use a local copy of the pinned LiveCodeBench JSON"
    )
    p.add_argument("--first", type=int, default=2)
    p.add_argument("--orders", type=int, default=1)
    p.add_argument("--looks", type=int, default=10)
    p.add_argument("--out", type=Path, help="Save one JSON per order in this directory")
    a = p.parse_args()
    if a.orders < 1 or a.first < 0:
        p.error("Need positive order count and a nonnegative first seed")
    if a.file:
        raw = a.file.read_bytes()
    else:
        with urlopen(URL, timeout=50) as stream:
            raw = stream.read(7000000)
    _, _, x = parse(raw)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
    for seed in range(a.first, a.first + a.orders):
        record = compare(x, seed=seed, looks=a.looks, repeats=2)
        record.update(source=URL, source_sha256=SHA, source_revision=PIN)
        blob = json.dumps(record, indent=2, allow_nan=False)
        if a.out:
            path = a.out / f"look{a.looks}_seed{seed:03d}.json"
            with path.open("x") as stream:
                stream.write(blob + "\n")
            print(
                path.name,
                record["status"],
                [round(r["speedup_including_updates"] or 0, 2) for r in record["runs"]],
                flush=True,
            )
        else:
            print(blob, flush=True)
        if record["status"] != "match":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
