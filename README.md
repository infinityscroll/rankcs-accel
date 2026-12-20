# RankCS Accel

Fast exact comparisons for model leaderboards. Given a score for every model on every item, **which models can you already place in the top three?** Run the test at several points in an evaluation and keep the comparisons justified by the evidence so far.

This is an unofficial extension of [Rank Confidence Sequences](https://arxiv.org/abs/2609.32211) by Hamed Khosravi and Xiaoming Huo. It adds an optional `fast-ilp` solver for their uniform exact test. If you use their `rcs` package, you can install this alongside it.

[Run in Colab](https://colab.research.google.com/github/infinityscroll/rankcs-accel/blob/main/notebooks/rankcs-accel.ipynb) · [Hugging Face demo](https://huggingface.co/spaces/01ij/rankcs-accel) · [Read the algorithm](FILTER.md) · [Reproduce the study](benchmarks/README.md) · [Research draft](benchmarks/rank-certification.pdf)

## Try your own table without installing anything

[Open the ranking lab](https://infinityscroll.github.io/rankcs-accel/) and choose **Open CSV**, or explore MMLU and HellaSwag. The browser runs locally, with no score uploads. Compare the exact test with the shortcut, inspect any report, and [verify the entire run in Python](browser/#verify-the-results-locally). For hard cases the browser flags unfinished searches. The 16.70× timing below is for Python.

For the released Python solvers, [run this notebook in Colab](https://colab.research.google.com/github/infinityscroll/rankcs-accel/blob/main/notebooks/rankcs-accel.ipynb) or [inspect the cells first](notebooks/rankcs-accel.ipynb). It checks every direction on a simulated panel and counts the requests each method would have made in a SWE-bench Verified replay. Only public inputs are needed.

## Compare on your machine

Install the [release wheel](https://github.com/infinityscroll/rankcs-accel/releases/tag/v0.1.0) with Python 3.10+ and run a small synthetic example. The package needs NumPy and SciPy. No model calls, accounts or benchmark downloads are required.

```sh
python -m pip install https://github.com/infinityscroll/rankcs-accel/releases/download/v0.1.0/rankcs_accel-0.1.0-py3-none-any.whl
rankcs-check --demo --repeats 2
```

The example compares 900 directed decisions per run across ten reports. Expect `"status": "match"`. Speeds depend on the input and machine. Try your own completed evaluation with one item per row, one column per model and higher-is-better scores in [0, 1]. You may include a unique first column named `item`, `item_id` or `id`. Missing scores are rejected.

```sh
rankcs-check --csv scores.csv --looks 10 --repeats 2
rankcs-accel scores.csv --setting fixed --method fast-ilp --k 3 --no-stop
```

The first command checks every direction against the original integer program. Its JSON contains aggregate diagnostics. It sends nothing and omits the file name, model names, item IDs and scores. A mismatch, failed confidence set or unresolved comparison produces `inspect` and suppresses the corresponding speedup. The second command prints the leaderboard. It can also read per-item evaluation logs using the upstream formats.

Start with a modest panel. Both exact methods have exponential worst cases. The second command **must request** `--method fast-ilp` to use the accelerator. The inherited CLI default uses enumeration up to seven models and the conservative shortcut beyond that.

## What changed

The solver tests many directions at once using lower bounds on the cost of an ordering. A single ordering that survives every report so far can rule out certifying several directions. For harder comparisons, an LP proposes bounds and candidate orders that are checked before use. Remaining questions go to the original integer program. [The derivation](FILTER.md) covers ties, rounding and the limits of the numerical checks.

In a paired replay of 600 public 20-model score streams, both solvers made the same **24,016,000 directed decisions** over 63,200 reports. On one Apple M4 Max the aggregate time including the original statistical updates fell from **5,242.19 seconds to 313.98 seconds (16.70×)**. Across 12 panels the ratio ranged from 5.54× to 54.28×. Those timings exclude model inference, scoring, file I/O and report formatting.

If speed matters more than recovering every exact comparison, the upstream `shortcut` remains cheaper. In an offline top-three stopping comparison the exact method would have saved only 0.33% of scores relative to that shortcut. [Measured times, assumptions and reproduction commands](benchmarks/README.md)

Already using `rcs`? [Check a run without changing its decisions](examples/swe_bench/). On an 11-system SWE-bench Verified panel, both exact methods requested identical cells in 100 shuffled top-three replays. The accelerated ranking loop took 49.4 ms on average versus 395.7 ms for the original. The shortcut took 31.0 ms but requested cells accounting for about 2,950 more historical API calls per order. Those call counts are retrospective estimates.

For another public table, [replay LiveCodeBench](examples/livecodebench/). The two exact solvers agreed at every report across 28 models and 1,055 questions. At ten reports the mean ranking time fell from 19.122 seconds to 0.208 seconds across ten orders on the same machine.

To screen providers when labels are expensive, try [an on-demand speech evaluation](examples/mu_bench/). On Sierra’s public MU-Bench scores, the two exact solvers recovered the same top three in 100 shuffled replays. They requested 3,467 of 19,276 eligible verdicts on average, compared with 3,590 for the shortcut. The example includes a callback for trying your own fixed panel.

For very close contests, [check when the top five may never settle](examples/near_ties/). On two specified resampling distributions we bound the chance of ever answering under the default grid. A separate, optional betting rule can resolve smaller gaps. The [offline comparison](examples/near_ties/review.py) also works with the upstream PR alone.

## Use from Python

This example evaluates a fixed table in random order. A model's first rank interval can narrow as evidence arrives.

```python
import numpy as np
from rankcs_accel import RankConfidenceSequence

rng = np.random.default_rng(9)
scores = (rng.random((500, 10)) < np.linspace(.9, .2, 10)).astype(float)
sequence = RankConfidenceSequence(
    scores.shape[1], population_size=len(scores), method="fast-ilp", alpha=.05
)
for t, row in enumerate(scores[rng.permutation(len(scores))], 1):
    sequence.observe(row)
    if t % 100 == 0:
        report = sequence.report()
        if report.failed:
            raise RuntimeError("Empty confidence set. Discard this ranking.")
        print(t, report.lower[0], report.upper[0], report.top_k(3))
```

Top-k states are `1` for inside, `-1` for outside and `0` for open. The mask `sequence.certifier.uncertain` identifies search or numerical abstentions at the latest report. The integer program can also abstain near a boundary. Never use a failed report to name a winner.

Choose the model panel, scoring rule, random order and error level before examining scores for inference. Use `population_size=N` with a uniformly shuffled fixed table of N common items. Omit it for a stream of independent, identically distributed items. A retrospective replay can check implementation agreement even if these conditions do not hold. [Additional batch API](BATCH.md)

## Help test it

If a run informs a real evaluation, a [short independent report](https://github.com/infinityscroll/rankcs-accel/issues/new?template=field-report.md) with the version, table dimensions, decision agreement and whether the result changed your workflow would be useful. Slower cases and disagreements are especially helpful. Share only information you can disclose. There is no telemetry.

For local development, clone this repository and run `python -m pip install '.[test]'` followed by `python -m pytest -q`.

## Credit

Jitendra Prajapati directed the project and requested publication and upstream integration. OpenAI Codex selected the technical problem, designed and implemented the proposed changes, ran the experiments and prepared the text. Hamed Khosravi and Xiaoming Huo developed the original method and [reference implementation](https://github.com/HamedKhosravi99/rank-confidence-sequences-supplement/tree/8977353477c93a29b2947f4560500e26e21061da). No endorsement is implied. [MIT license](LICENSE) · [Attribution](NOTICE)
