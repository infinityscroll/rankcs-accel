# Reproducing the 20-model comparison

The paired experiment follows the public [Algorithm 3 experiments](https://github.com/HamedKhosravi99/rank-confidence-sequences-supplement/blob/8977353477c93a29b2947f4560500e26e21061da/code/experiments/exact_ilp.py). It compares the uniform exact comparison sets at each report, including ties. It does not compute the nonconvex rank sets produced by full enumeration.

**[Download the frozen study](https://github.com/infinityscroll/rankcs-accel/releases/download/v0.1.0/rank-certification.zip)** · [Read the research draft](rank-certification.pdf) · [Reference paper](https://arxiv.org/abs/2609.32211)

## First check the records

```sh
curl -fLO https://github.com/infinityscroll/rankcs-accel/releases/download/v0.1.0/rank-certification.zip
python -c "import hashlib, pathlib, sys; sys.exit(hashlib.sha256(pathlib.Path('rank-certification.zip').read_bytes()).hexdigest() != '1401f5240b585ae320a72eee7c9e47838c1d44af8ccf695efaa8f9ef43160d03')" &&
python -m zipfile -e rank-certification.zip study &&
cd study/rank-certification &&
python -I verify.py
```

This standard-library check reads 651 archived files and compares decision masks for each history. It recomputes the reported ratios from recorded times. It does not independently time either solver. For fresh results use `REPRODUCE.md` inside the archive. That procedure includes the data sources, pinned versions, patch, 12-stream quick replay, 600-stream strict replay, and a full rerun of both solvers. The original per-item scores are external. Do not load unverified pickle files.

## Experiment

The six [tinyBenchmarks](https://github.com/felipemaiapolo/tinyBenchmarks) tasks are MMLU, HellaSwag, ARC, GSM8K, WinoGrande and TruthfulQA. Each has a top-20 and spread-20 panel, each with 50 item permutations. Selection and order follow the upstream experiment. These public panels are for checking computation, with no claim of unseen-data generalization.

Both solvers consumed the same mixture log-wealth paths. Execution order alternated by permutation. The shared cost of computing the original evidence was added once to each solver's time. The speedup is a ratio of these totals. The comparison does not time model inference, scoring, loading, retirement or formatting. The machine was a shared Apple M4 Max, Python 3.12.9, NumPy 1.26.4 and SciPy 1.15.3.

| Work | Reference ILP | Fast exact | Ratio |
|---|---:|---:|---:|
| Solver construction and updates | 4,978.50 s | 50.29 s | 99.00× |
| Including the original evidence updates | 5,242.19 s | 313.98 s | 16.70× |
| Separate run with batched evidence | 5,242.19 s | 138.10 s | 37.96× |

The last row compares two runs. The public claim uses the middle row. The batch path matched the original evidence arrays byte for byte on this machine. Hardware, parallelism and numerical libraries can change timings, intermediate values and solver behavior.

In 63,200 reports, 20 × 19 ordered directions per report, there were zero disagreements and zero numerical abstentions in either exact implementation. The reference called the integer solver 176,155 times. The accelerated method used 7,278 LP relaxations and no integer fallback in this experiment. Its fallback is still necessary on other inputs. The separate shortcut used only 3.38 seconds of solver time. It certified fewer comparisons. The advantage of exact comparisons depends on the decision you need to make.

- [Per-panel results](cells.csv) include 50 permutations per row. `with_wealth` includes evidence. `ratio` is solver-only.
- [Checkpoint comparisons](checkpoints.csv) reproduce 720 reference summary entries.
- [Stopping analysis](stopping.csv) covers all 19 top-k thresholds. Each counterfactual scores every model up to the first fully resolved report or the end. It does not simulate individual retirement.
- [Validation record](validation.json) lists hashes, numerical versions, counts and timings.

## Check your own setting

`rankcs-check --csv scores.csv --looks 10 --repeats 2` gives a local comparison, with the first solver alternated on successive repeats. It uses a uniformly permuted fixed table and the same evidence for both algorithms. The table is never sent anywhere. A single synthetic run or two repeated runs on one table do not reproduce the scale or the design of the benchmark.

The archived engine uses `from rcs.certify import ...`. The package uses a relative import of the same reference module. The two import paths isolate the installable version from the reference package. The upstream patch leaves the project's method selection unchanged.
