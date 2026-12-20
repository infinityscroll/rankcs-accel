"""Pipe raw score streams and both archived masks into replay.cjs (no optimization)."""

import argparse
import base64
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

NAMES = ("mmlu", "hellaswag", "arc", "gsm8k", "winogrande", "truthfulqa")


def panels(source):
    full = {}
    for name in NAMES:
        with np.load(source / f"{name}.npz", allow_pickle=False) as z:
            full[name] = z["scores"].astype(float)
    rank = np.argsort(
        -np.mean([x.mean(0) for x in full.values()], axis=0), kind="stable"
    )
    for name, x in full.items():
        for part, ids in [
            ("top20", rank[:20]),
            ("spread20", rank[np.linspace(0, len(rank) - 1, 20).round().astype(int)]),
        ]:
            yield name, part, x[:, ids]


def stream(source, paired, fp):
    for name, part, x in panels(source):
        n, m = x.shape
        for seed in range(50):
            tag = f"{name}_{part}_{seed:03d}"
            r = json.loads((paired / (tag + ".json")).read_text())
            if not np.allclose(x.mean(0), r["truth"], rtol=1e-13, atol=0):
                raise ValueError("Check the input version for " + tag)
            order = np.random.default_rng(r["seed"]).permutation(n)
            looks = np.array(r["looks"], dtype="<i4")
            payload = [looks.tobytes(), x[order].astype("<f8", copy=False).tobytes()]
            for solver in ["ilp", "shortcut"]:
                b = zlib.decompress(base64.b64decode(r[solver]["masks"]))
                mask = np.unpackbits(np.frombuffer(b, "u1")).reshape(len(looks), m, m)
                payload.append(mask.tobytes())
            fp.write(
                struct.pack(
                    "<IIII48s", sum(map(len, payload)), n, m, len(looks), tag.encode()
                )
            )
            for buf in payload:
                fp.write(buf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Supplement data/processed directory")
    parser.add_argument("paired", type=Path, help="Study results/paired directory")
    args = parser.parse_args()
    stream(args.data, args.paired, sys.stdout.buffer)
