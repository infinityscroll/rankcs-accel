# Faster exact leaderboard comparisons

This unofficial, self-contained build uses `rankcs_accel` as its Python namespace and command name. It leaves `rcs` installations alone. It targets the uniform test of [Khosravi and Huo](https://arxiv.org/abs/2609.32211).

From this directory run `python -m pip install .` with Python 3.10 or later. For an existing score table, run `rankcs-accel scores.csv --method fast-ilp --setting fixed --k 3`. As in the original CLI, rows are shuffled by default. Keep a fixed list of models and choose the protocol before inspecting their scores.

```python
import numpy as np
from rankcs_accel import FastExactCertifier, mixture_paths

rng = np.random.default_rng(6)
x = (rng.random((600, 12)) < np.linspace(.9, .2, 12)).astype(float)
x = x[rng.permutation(len(x))]
paths = mixture_paths(x, population_size=len(x), at=[150,300,450,600])
solver = FastExactCertifier(x.shape[1], alpha=.05)
for log_evidence in paths:
    directions = solver.update(log_evidence)
    if solver.failed:
        raise RuntimeError("The confidence set is empty")
    print(int(directions.sum()), int(solver.uncertain.sum()))
```

A true entry at `[i,j]` certifies that i has a higher mean than j. A false entry leaves that direction uncertified. A true `uncertain` entry indicates search or numerical abstention. The default takes the reference ILP fallback. `fallback=False` skips that fallback. See `FILTER.md` in the source package.

For online reports use `RankConfidenceSequence(m, method="fast-ilp")`. Supply `population_size=N` for a uniformly shuffled finite table. `mixture_paths` is for offline tables without retirement. Its optional `component_form=True` computes the same real-valued log mixture in a different floating point order. `TopKRun` permits a pause and later recovery only on fresh i.i.d. items. A failed ranking must never be used to pick a winner.

See NOTICE for the source revision, MIT license, modifications and attribution.
