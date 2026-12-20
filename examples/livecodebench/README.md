# Replay exact rankings on LiveCodeBench

On [one public snapshot](https://github.com/LiveCodeBench/livecodebench.github.io/tree/f186ab5041d6b768733b8ae8145151c867942134) of the LiveCodeBench website, both exact solvers made the same decisions at every checkpoint. These are our measurements on published scores. LiveCodeBench has not evaluated this software as part of this study.

| Reports per order | Shuffled orders | Directed decisions¹ | Reference time² | Fast time² | Aggregate ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 10 | 75,600 | 19.122 s | 0.208 s | 92.00× |
| 100 | 2 | 151,200 | 46.505 s | 0.404 s | 115.17× |

¹ Each order counts once. The 100-report run reuses two orders and overlaps the 10-report run. No disagreements, failures or solver abstentions occurred. Reference ILP solves totaled 2,657 and 1,313 in the two rows, respectively. The accelerator needed no integer solves on these inputs.

² Mean wall time per ranking pass on one Apple M4 Max with Python 3.12.9, NumPy 1.26.4 and SciPy 1.15.3. Each pass includes the same measured time for the reference mixture updates, plus solver initialization and all reports' comparison masks. Ratios divide the sums before rounding. Individual paired ratios ranged from 79.89× to 104.22× at ten reports and 109.06× to 121.69× at 100. The times exclude generating or judging answers, file handling, shuffling and display. They compare two **exact** solvers. The conservative shortcut has a different target.

## Reproduce

Install the [released wheel](../../README.md#compare-on-your-machine), then run from this directory. The first command checks the archived aggregate records offline. The second downloads the pinned public JSON (about 7 MB) and runs one order twice.

```sh
python summarize.py
python replay.py
```

For the full run, start with an empty output directory. To work offline add `--file /path/to/performances_generation.json` to each replay command. The reader checks the file hash, completeness, duplicate cells and score range.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python replay.py --looks 10 --first 2 --orders 10 --out results
python replay.py --looks 100 --first 2 --orders 2 --out results
python summarize.py results
```

The [input file](https://raw.githubusercontent.com/LiveCodeBench/livecodebench.github.io/f186ab5041d6b768733b8ae8145151c867942134/build/performances_generation.json) is published by [LiveCodeBench](https://livecodebench.github.io/). See the [site repository](https://github.com/LiveCodeBench/livecodebench.github.io/tree/f186ab5041d6b768733b8ae8145151c867942134) for attribution and terms. We include timing and diagnostic records only.

## Design

Divide the site's per-question pass@1 percentages by 100 for the 1,055 questions shared by all 28 models. Sort question and model IDs before shuffling rows. Use a fixed finite population, mixture bets, α = 0.05, no retirement, and checkpoint `ceil(1055 * h / reports)` for h from one to the report count. [The comparison driver](../../rankcs_accel/check.py) computes the evidence once for each order. It runs both solvers twice, reversing execution order on the second pass. A diagnostic record reports a speed ratio only after the complete masks agree with no failures or abstentions.

Seed 1 was an exploratory run. The table uses subsequent orders of the same fixed matrix. The models, problems and outcomes were already public. This is a software comparison on one additional table, with no claim about generalization to unseen problems, the official leaderboard or deployment savings.
