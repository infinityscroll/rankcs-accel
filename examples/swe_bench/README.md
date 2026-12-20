# Test on an existing RankCS run

Do exact decisions arrive fast enough to change which evaluations you start next? Here is one way to test this on an existing Python run, followed by a replay on 11 coding agents. The replay uses published records only. The SWE-bench team has not been involved in our tests.

## Keep the original solver in charge

This short pilot uses unmodified [rank-confidence-sequences 0.1.0](https://pypi.org/project/rank-confidence-sequences/0.1.0/) alongside [rankcs-accel 0.1.0](../../README.md#compare-on-your-machine). Use those two packages in a test environment and save [pilot.py](pilot.py) beside your code. These commands also support the example below.

```sh
python -m pip install 'rank-confidence-sequences==0.1.0' \
  https://github.com/infinityscroll/rankcs-accel/releases/download/v0.1.0/rankcs_accel-0.1.0-py3-none-any.whl
```

Wrap your existing `method="ilp"` run with the three lines marked below. The reference still produces every report and makes all retirement decisions. If using `seq.update`, capture the returned report the same way. For a numerical comparison with no changes to your live script, [compare an existing CSV](../../README.md#compare-on-your-machine).

```python
import numpy as np
from rcs import RankConfidenceSequence
from pilot import Pilot

rng = np.random.default_rng(22)
x = (rng.random((300, 10)) < np.linspace(.9, .3, 10)).astype(float)
seq = RankConfidenceSequence(10, method="ilp", population_size=len(x))
trial = Pilot(seq)                         # 1. Before the first report
for t, i in enumerate(rng.permutation(len(x)), 1):
    seq.observe(np.where(seq.active, x[i], np.nan))
    if t % 30 == 0:
        report = seq.report()
        trial.capture(report)              # 2. At every report
        if report.failed:
            raise RuntimeError("Discard this ranking")
        for j in np.flatnonzero((report.top_k(3) != 0) & seq.active):
            seq.retire(int(j))
        if not seq.active.any():
            break
print(trial.replay())                      # 3. After the evaluation
```

The pilot records pairwise log wealth and comparison masks in memory. It checks both solvers against the original reports after the run, without calling your models again. No network calls or files are used by `Pilot`. The snapshot buffer defaults to 64 MiB of array payload, excluding object overhead and the solvers' own memory. Keep the process private. Evidence can be sensitive. Use a single thread per sequence.

Only `status="match"` includes a timing ratio. It times the solver updates alone, excluding data collection, evidence updates and report formatting. Missing reports, unresolved searches, a failed confidence set, a full buffer or disagreements give `inspect`. Each `capture` must follow the report before the next observation. This version uses the private report counter in `rcs` 0.1.0 to catch missed calls.

[Share a result if you can](https://github.com/infinityscroll/rankcs-accel/issues/new?template=field-report.md). It would be useful to know whether the measured latency changes anything in your workflow. Omitting identifying details and reporting a slowdown are both fine.

## What happened on SWE-bench Verified?

The [pinned snapshot](https://github.com/SWE-bench/experiments/tree/40f164d5b8f1d249bf95a6df8b74b577fd8e519d/evaluation/verified) includes 11 runs dated 2026-02-17 using mini-SWE-agent v2.0.0. Each has a binary outcome, an API call count and a cost field on the same 500 tasks. We used all folders with the prefix `20260217_mini-v2.0.0_`. The third and fourth systems are separated by **one** resolved task, 379 versus 378.

We asked which three systems would score highest on this **fixed table**. We replayed a common random task order, checking after every 10 tasks. For each method we fetched only cells for systems still under consideration. All four methods recovered the same correct top three in all 100 orders. All reached the last batch for at least some systems.

| Method | Model–task results | Recorded API calls | Recorded cost sum | Replay loop |
|---|---:|---:|---:|---:|
| Complete evaluation | 5,500 | 282,053 | 2,186.53 | — |
| Deterministic bounds | 5,309.4 | 273,306 | 2,138.13 | 1.6 ms |
| RankCS shortcut | 4,276.1 | 220,514 | 1,837.42 | 31.0 ms |
| Original ILP | 4,225.6 | 217,564 | 1,816.41 | 395.7 ms |
| Accelerated ILP | 4,225.6 | 217,564 | 1,816.41 | 49.4 ms |

All rows after the first give averages over the same 100 permutations. The two exact solvers agreed on **550,000 directed decisions**, every retirement and every requested cell. Their ratio of total replay loop times was **8.00×**. This loop includes reading selected cells from memory, updating the evidence, checking, recording decisions and retiring systems. It excludes downloads, setup, inference, judging and network latency. The separate [16.70× result](../../benchmarks/) uses 20-model panels, common inputs and no retirement.

The shortcut had lower computational overhead. Relative to it, the exact test omitted an average of **50.5 additional model–task results** and **2,949.58 additional recorded calls** (1.34%). The median reduction was 2,535.5 calls. The exact method used fewer calls in 99 orders and tied in one. Compared with evaluating all cells, either exact solver omitted 22.86% of the recorded calls. That larger difference includes the benefit of retiring models.

The call and cost columns sum historical fields on the requested cells. Two records have a zero cost and one call each. We retained those zeros. These figures are conditional replay estimates, without a claim about billing, deployment or performance on new tasks. No API calls to models were made.

## How the screen works

Choose the candidate set, binary score, k, error level and schedule in advance. Use one uniform random permutation without replacement. The target here is the fixed benchmark. For a stochastic system, fix the run per cell independently of sampling before applying this interpretation.

At each look a system with `w` wins and `r` missing outcomes must finish between `w` and `w+r`. A system is definitely out if k others already have more wins than its upper limit. It is definitely in if fewer than k others can reach its lower limit. The bounds-only row uses these rules. The other rows add the chosen RankCS comparisons with the default mixture and error level 0.05. A certified top-k status, or a deterministic decision, freezes that system. Future pairwise evidence involving it stays fixed.

If the question remains open after the last batch, every still-active system has a complete total. Fill the remaining places by those totals, returning no unique set if a tie spans the cutoff. A conflicting decision, failed report or unresolved numerical search raises an error. Complete the table if this happens. The statistical shortcuts can make errors. A full leaderboard with final scores still needs the full evaluation.

To try an on-demand pilot, see [shortlist](run.py). The callback receives integer arrays `rows` and `cols` and returns their rectangular binary score block. Keep your own log of any cells you actually evaluate. The code never receives the held-out scores through this interface.

## Reproduce

Run from this directory. The first command checks the two saved ledgers using only the standard library. The second runs the 20 synthetic tests with pytest installed. The third fetches only 11 public JSON files from the pinned revision, checks [hashes](SHA256SUMS), and repeats all 400 replays. No patches, test environments or credentials are needed. Use `--data DIR` to read those files locally with the names in the hash manifest.

```sh
python audit.py
python -m pytest -q test_pilot.py
python run.py --orders 100 --output new.jsonl
python audit.py new.jsonl
python run.py --first 102 --orders 2 --pilot
```

The [main ledger](observed.jsonl) uses seeds 2 through 101 after exploratory seed 1, with execution order reversed on odd seeds. The [pilot ledger](shadow.jsonl) uses 102 and 103 separately. Its extra capture and verification overhead is excluded from the table. The main replay was timed on a shared Apple M4 Max using Python 3.12.9, NumPy 1.26.4 and SciPy 1.15.3. Timings vary. Exact agreement on these inputs does not establish performance on every panel.

Jitendra Prajapati directed the project. OpenAI Codex wrote the pilot, implemented the screening example and performed the evaluation. Hamed Khosravi and Xiaoming Huo developed [Rank Confidence Sequences](https://arxiv.org/abs/2609.32211), including model retirement. The evaluation records are from [SWE-bench Experiments](https://github.com/SWE-bench/experiments).
