"""Stream the pinned public results. Check numeric verdicts in memory."""

from collections import defaultdict
import hashlib
import json
import tarfile

import numpy as np

PIN = "93cc0c6450652805fa88c603e246121f34a10cfd"
LOC = ["en-US", "es-MX", "tr-TR", "vi-VN", "zh-CN"]
JUDGE = [
    "model",
    "modelSnapshot",
    "temperature",
    "seed",
    "normalizeGoldPromptSha",
    "normalizePredPromptSha",
    "significantErrorsPromptSha",
]


def numeric(record):
    if (
        type(record.get("majorErrorsCount")) is not int
        or record.get("significantWer") is None
    ):
        uer = -1
    elif record["majorErrorsCount"] < 0:
        raise ValueError("Negative major error count")
    else:
        uer = int(record["majorErrorsCount"] > 0)
    edits = record["werEdits"]
    # Both alignment routines use the same pre-normalized tokenization.
    # Empty normalized reference skips the significance judge, even for insertions.
    if not isinstance(record["werNormalizedGold"], str):
        raise ValueError("Missing normalized reference")
    ask = bool(record["werNormalizedGold"]) and edits > 0
    from_normalized = (
        bool(record.get("sigWerNormalizedGold"))
        and record.get("sigWerNormalizedGold").split()
        != record["sigWerNormalizedPredicted"].split()
    )
    return [
        uer,
        edits,
        record["werRefWords"],
        ask,
        from_normalized,
        bool(record.get("sigWerErrors")),
    ]


def read_stream(stream):
    prefix = f"mu-bench-{PIN}/results/"
    panels = {}
    results = defaultdict(dict)
    meta = {}
    with tarfile.open(mode="r|gz", fileobj=stream) as files:
        for member in files:
            if not (
                member.name.startswith(prefix)
                and member.isfile()
                and member.name.endswith(".json")
            ):
                continue
            parts = member.name[len(prefix) :].split("/")
            if len(parts) == 1 and parts[0] in [
                "leaderboard.json",
                "significance.json",
            ]:
                meta[parts[0].split(".")[0]] = json.load(files.extractfile(member))
            elif len(parts) == 2 and parts[1] == "scores.json":
                panels[parts[0]] = json.load(files.extractfile(member))
            elif len(parts) == 4 and parts[1] == "details" and parts[2] in LOC:
                provider, _, loc, identifier = parts
                record = numeric(json.load(files.extractfile(member)))
                if (loc, identifier) in results[provider]:
                    raise ValueError("Duplicate record")
                results[provider][loc, identifier] = record
    return panels, results, meta


MATRIX_SHA256 = "ba02e0be40425a29fd0091a0cdd0d428a97606cdb1e54c8cae7eede37c18db5a"


def load(stream):
    """Read the pinned repository tarball, without extracting any files."""
    panels, results, meta = read_stream(stream)
    official = {r["id"]: r for r in meta["leaderboard"]["providers"]}
    providers = sorted(
        k
        for k, v in official.items()
        if v.get("overall") and set(v.get("localeResults", {})) == set(LOC)
    )
    if len(providers) != 12:
        raise ValueError("expected 12 complete five-locale systems")
    keys = sorted(results[providers[0]])
    if len(keys) != 4270 or any(sorted(results[p]) != keys for p in providers):
        raise ValueError("the provider item grids differ")
    configs = [[panels[p]["judge"][key] for key in JUDGE] for p in providers]
    if not all(config == configs[0] for config in configs):
        raise ValueError("different scoring configurations")

    group = np.array([LOC.index(k[0]) for k in keys])
    columns = np.array(
        [[results[p][key] for p in providers] for key in keys], dtype=int
    )
    labels, edits, words, ask, token_diff, has_list = np.moveaxis(columns, 2, 0)
    if (
        np.any(labels < 0)
        or np.any(edits < 0)
        or np.any(words < 0)
        or not np.array_equal(ask, token_diff)
        or not np.array_equal(ask, has_list)
        or np.any(labels[ask == 0])
        or ask.sum() != 19276
    ):
        raise ValueError("the judging opportunity check failed")
    # Include provider and row ordering in the check via the sorted numeric arrays.
    payload = b"".join(
        a.astype("<i4").tobytes() for a in [labels, ask, group, edits, words]
    )
    if hashlib.sha256(payload).hexdigest() != MATRIX_SHA256:
        raise ValueError("unexpected public score matrix")
    for j, p in enumerate(providers):
        local = []
        for i, loc in enumerate(LOC):
            select = group == i
            uer = round(float(labels[select, j].mean()), 4)
            wer = round(float(edits[select, j].sum() / words[select, j].sum()), 4)
            ref = official[p]["localeResults"][loc]
            if (uer, wer) != (ref["significantWer"], ref["wer"]):
                raise ValueError("locale score mismatch")
            local.append((uer, wer))
        macro = tuple(round(sum(col) / len(local), 4) for col in zip(*local))
        ref = official[p]["overall"]
        if macro != (ref["significantWer"], ref["wer"]):
            raise ValueError("macro score mismatch")
    return labels.astype(np.int8), group, ask.astype(bool)
