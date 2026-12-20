"""Load a pinned public LiveCodeBench snapshot locally. No model calls."""

import hashlib
import json
import numpy as np

PIN = "f186ab5041d6b768733b8ae8145151c867942134"
URL = f"https://raw.githubusercontent.com/LiveCodeBench/livecodebench.github.io/{PIN}/build/performances_generation.json"
SHA = "17f9a1d69e3f6290fc8b967a4dd13fbb46e34dd05716fdee793780a1cfadd0c1"


def parse(raw):
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Wrong version")
    records = json.loads(raw)["performances"]
    table = {(r["model"], r["question_id"]): float(r["pass@1"]) / 100 for r in records}
    cols = sorted({k[0] for k in table})
    ids = sorted({k[1] for k in table})
    if not (
        len(table) == len(records) == len(cols) * len(ids) == 29540 and len(cols) == 28
    ):
        raise ValueError("Expected a complete 28 by 1055 table")
    matrix = np.asarray([[table[col, q] for col in cols] for q in ids])
    if not np.all((matrix >= 0) & (matrix <= 1)):
        raise ValueError("Invalid pass@1")
    return cols, ids, matrix
