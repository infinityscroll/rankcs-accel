"""An offline check on a single near-tie stream. Uses only the selected solver package."""

import argparse
import hashlib
import io
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.special import logsumexp

DIGEST = "31f6f79eb12208abe4fb04fbbfcd0d5e7682fe7a0e202fd9d4cb2fcf5b5f3e98"
EXPECTED = {
    "default": (
        122,
        False,
        "1d3ada7a7ceb6aea1965003a9857c51096f304aaa430367d5a59099621f3be6f",
    ),
    "extended": (
        114,
        True,
        "2342b4c3bd04b4cd117e2ea1b076cdcf5c0b5381f1102ea0617f8608c1935680",
    ),
}


def read():
    blob = (
        Path(__file__).with_name("mmlu-seed2.csv").read_bytes().replace(b"\r\n", b"\n")
    )
    if hashlib.sha256(blob).hexdigest() != DIGEST:
        raise ValueError("wrong replay file")
    data = np.loadtxt(io.BytesIO(blob), delimiter=",", dtype=np.int64)
    t = data[:, 0]
    wins = data[:, 1:].reshape(len(t), 20, 20)
    changes = np.diff(wins, axis=0, prepend=0)
    net = changes - changes.swapaxes(-1, -2)
    if (
        np.any(np.diagonal(wins, axis1=1, axis2=2))
        or np.any(changes < 0)
        or np.any(
            changes + changes.swapaxes(-1, -2) > np.diff(t, prepend=0)[:, None, None]
        )
        or not np.array_equal(net, net[:, :, 0, None] - net[:, None, :, 0])
    ):
        raise ValueError("incoherent win counts")
    return t, wins


def paths(wins):
    for name in EXPECTED:
        stakes = [0.03, 0.06, 0.12, 0.25, 0.5]
        if name == "extended":
            stakes.extend(2.0 ** (-i) for i in range(6, 13))
            shares = [1 / 10] * 5 + [1 / 14] * 7
        else:
            shares = [1 / 5] * 5
        components = [
            wins * np.log1p(v) + wins.swapaxes(1, 2) * np.log1p(-v) + np.log(p)
            for v, p in zip(stakes, shares)
        ]
        logs = logsumexp(components, axis=0)
        logs[:, np.arange(20), np.arange(20)] = -np.inf
        yield name, logs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--upstream",
        action="store_true",
        help="use rcs from a checkout of the upstream PR",
    )
    p.add_argument(
        "--fast-only",
        action="store_true",
        help="compare the accelerator with archived decision digests",
    )
    opt = p.parse_args()
    if opt.upstream:
        import rcs as package
    else:
        import rankcs_accel as package
    names = [package.FastExactCertifier]
    if not opt.fast_only:
        names.insert(0, package.ExactILPCertifier)
    print("Implementation:", package.__name__)
    t, wins = read()
    for name, evidence in paths(wins):
        saved = None
        for solver in names:
            start = perf_counter()
            engine = solver(20, 0.05)
            masks = []
            for logw in evidence:
                mask = engine.update(logw)
                if engine.failed or engine.n_unresolved:
                    raise RuntimeError(f"inspect {name} at report {len(masks) + 1}")
                masks.append(mask.copy())
                status = package.top_k_status(mask, 5)
                done = bool(status.all())
                if done:
                    if not np.array_equal(status > 0, np.arange(20) < 5):
                        raise ValueError("wrong top five")
                    break
            duration = perf_counter() - start
            packed = np.packbits(masks).tobytes()
            if saved is not None and saved != packed:
                raise ValueError("direct comparison disagrees")
            saved = packed
            digest = hashlib.sha256(packed).hexdigest()
            if (len(masks), done, digest) != EXPECTED[name]:
                raise ValueError("archived comparison disagrees")
            answer = str(t[len(masks) - 1]) if done else "unsettled"
            print(
                name,
                solver.__name__,
                len(masks),
                "reports",
                engine.n_ilp_solves,
                "ILPs",
                f"{duration:.3f}s",
                "top5",
                answer,
                "match",
                flush=True,
            )
    print("All decision checks passed.")


if __name__ == "__main__":
    main()
