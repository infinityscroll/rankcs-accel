"""Read binary outcomes and resource counts from a pinned public SWE-bench snapshot."""

import hashlib
import json
import math
import re
from pathlib import Path
from urllib.request import urlopen

import numpy as np

PIN = "40f164d5b8f1d249bf95a6df8b74b577fd8e519d"
BASE = f"https://raw.githubusercontent.com/SWE-bench/experiments/{PIN}/evaluation/verified/"


def unique(entries):
    d = dict(entries)
    if len(d) != len(entries):
        raise ValueError("Duplicate JSON key")
    return d


def source(directory):
    hashes = Path(__file__).with_name("SHA256SUMS").read_text().splitlines()
    for line in hashes:
        sha, filename = line.split()
        if not re.fullmatch(r"20260217_mini-v2\.0\.0_[a-z0-9-]+\.json", filename):
            raise ValueError("Unexpected source name")
        if directory is None:
            with urlopen(
                BASE + filename[:-5] + "/per_instance_details.json", timeout=30
            ) as response:
                raw = response.read(1000000)
        else:
            raw = (directory / filename).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("Wrong file hash")
        yield filename, json.loads(raw, object_pairs_hook=unique)


def panel(directory=None):
    items = None
    columns = []
    names = set()
    for name, record in source(directory):
        if name in names or len(record) != 500:
            raise ValueError("Unexpected panel")
        names.add(name)
        if items is None:
            items = sorted(record)
        if sorted(record) != items:
            raise ValueError("Unpaired instance IDs")
        row = []
        for key in items:
            val = record[key]
            ok, calls, cost = val["resolved"], val["api_calls"], val["cost"]
            if (
                type(ok) is not bool
                or type(calls) is not int
                or calls < 0
                or type(cost) not in (float, int)
                or not math.isfinite(cost)
                or cost < 0
            ):
                raise ValueError("Missing or invalid measurement")
            row.append((int(ok), calls, cost))
        columns.append(row)
    if len(names) != 11:
        raise ValueError("Need all 11 systems")
    x = np.asarray(columns).transpose(2, 1, 0)
    return x[0], x[1].astype(np.int64), x[2]
