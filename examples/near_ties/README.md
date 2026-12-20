# When will a close top five ever settle?

[Read the five-page note](near-ties.pdf) · [Offline solver check](review.py) · [Upper bound](bound.py) · [Lower bound](finite.py) · [Online example](reserve.py)

Two models differ by six correct answers on each of two public leaderboards. If we keep resampling the same questions with replacement, should we expect the top five to settle? For the **uniform exact RankCS rule** with the default five bets, the probability of ever answering is under 5% on both panels. We can change the bet separately from the solver and make a correct answer likely within a fixed budget.

| Identical panel and target | MMLU | HellaSwag |
|---|---:|---:|
| Default, upper bound on any top-five answer at any time | 2.263% | 4.493% |
| Half reserve, lower bound on a correct answer by 10 million draws | 84.68% | 98.97% |
| Default, observed correct answers by budget in 100 streams | 0 | 2 |
| Half reserve, observed correct answers by budget in 100 streams | 92 | 100 |

The first two rows are probability bounds, rounded outward. The next two rows are simulations. Both concern just the **specified empirical row distributions**. Use independent draws of complete rows, all 20 models, no retirement, α = .05 and, for the lower bound, a final report at the budget. These results do not describe drawing a permutation without replacement or predicting new questions. We make no calls to models.

The solver and the statistical rule are separate choices. `fast-ilp` speeds up the uniform exact test while targeting its original decisions. The half-reserve example changes the evidence and can change decisions. It leaves half of the default capital in place and distributes the rest over seven smaller bets. This setting is experimental and remains outside [the solver PR](https://github.com/HamedKhosravi99/rank-confidence-sequences-supplement/pull/1).

## Check the mathematics offline

Run from this directory with Python 3.10+. The first three commands need only the standard library.

```sh
python bound.py
python finite.py
python auditresults.py
```

[bound.py](bound.py) uses two candidate rankings that disagree at the cutoff. Until one is rejected there is no unique top five, even allowing all indirect comparisons. The proof bounds the probability that **either** candidate is ever rejected. [finite.py](finite.py) puts a lower bound on success by the budget using one of the reserve accounts and a bound on erroneous rejection. Integer inequalities verify the chosen power bounds. These computations check the numerical ingredients conditional on the two win matrices. The proofs are in the note.

## Check the implementation offline

Copy [review.py](review.py) and [mmlu-seed2.csv](mmlu-seed2.csv) to one directory. They need NumPy, SciPy and just one solver package. The CSV contains simulated aggregate win counts at each report, alongside the draw counts. It contains no individual question scores.

```sh
# With the released rankcs-accel package
python review.py

# Or point Python at the patched upstream code directory, without rankcs-accel
PYTHONPATH=/path/to/rank-confidence-sequences-supplement/code python review.py --upstream
```

The default setting should stay unsettled through 122 reports. The second should settle on report 114, after 4,936,473 draws. In total the script compares 89,680 directed decisions byte for byte between the two solvers and checks the result against stored digests. For a quick digest-only check add `--fast-only`. Reported times cover the solver loop only.

## Try a different panel

For rows drawn independently from one distribution with common scores in [0,1] and larger values better, [reserve.py](reserve.py) supplies evidence to the regular certifier. Choose the panel, bet and target before observing the prospective scores. This synthetic example uses the released [wheel](../../README.md#compare-on-your-machine).

```python
import numpy as np
from rankcs_accel import FastExactCertifier, top_k_status
from reserve import ReserveMixture

rng = np.random.default_rng(12)
wealth = ReserveMixture(6)
certifier = FastExactCertifier(6, .05)
for step in range(1, 51):
    block = rng.random((100, 6)) < [.8, .76, .74, .55, .4, .3]
    dominance = certifier.update(wealth.extend(block))
    if certifier.failed or certifier.n_unresolved:
        raise RuntimeError("Inspect the confidence set before proceeding.")
    status = top_k_status(dominance, 3)
    if status.all():
        print("Top three", np.flatnonzero(status > 0), "at", 100 * step)
        break
else:
    print("Unsettled at budget")
```

The adapter is for fully observed i.i.d. rows. It aggregates binary rows into win counts while the bets are fixed and reports only at block boundaries. During the first $2^{24}$ items it agrees in real arithmetic with the mixture tested here. After that, the smallest bet can decrease using past data, so it has positive asymptotic growth for each positive mean gap. The finite simulation and the bounds never rely on this later change. The tie case remains open. See page 3 of the [note](near-ties.pdf).

## Sensitivity and limitations

On five spread-out 15-model panels every run returned the correct top five under both settings. The reserve used **6.0% to 10.3% more draws** on average. We chose the closer panels and grid after seeing public margins. This research example does not establish a universally better setting. The original package also offers adaptive bets. We make no head-to-head claim against those or PACE.

[recorded.csv](recorded.csv) includes the accelerated and shortcut decisions, summarized by a digest for each run. With the expanded grid the conservative shortcut returned the correct set in 91/100 MMLU and 100/100 HellaSwag runs. [spread.csv](spread.csv) is the sensitivity study.

We also reran every near-tie stream with **both exact solvers**. The [first five seeds](audit-first5.csv) ran the original solver first and the [remaining 95](audit-final95.csv) reversed the order. With 100 seeds, two panels and two betting rules, all 400 paired histories matched the separately recorded accelerated results. There were **47,004 reports and 17,861,520 matching directed decisions**, with no failed confidence sets or numerical abstentions. The original solver called the integer program 133,472 times and the accelerator called it zero times. These timings cover solver work only, with unbalanced execution order. Use the [separate 600-stream comparison](../../benchmarks/) for the 16.70× claim. The mathematical bounds concern exact arithmetic. Always inspect numerical abstentions in a live evaluation.

## Rebuild from the source scores

Use Python 3.12.9, NumPy 1.26.4 and SciPy 1.15.3 to reproduce our random streams, plus the released wheel. For the additional offline tests install pytest. The optional [PDF builder](make_note.py) uses reportlab, pypdf and pdfLaTeX.

1. Obtain the [pinned RankCS supplement](https://github.com/HamedKhosravi99/rank-confidence-sequences-supplement/tree/8977353477c93a29b2947f4560500e26e21061da). Follow the download and preprocessing steps in its [data script](https://github.com/HamedKhosravi99/rank-confidence-sequences-supplement/blob/8977353477c93a29b2947f4560500e26e21061da/code/data/prepare_tinybenchmarks.py). The script checks the source SHA-256 before reading the release. The replays also check the processed numeric arrays.
2. From this directory, set `D` to the resulting `data/processed` directory. Use fresh output filenames. Adding `ilp` to the solver list can take a long time.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python auditbound.py "$D"
python checkfinite.py
python -m pytest -q test_near_ties.py
python race.py "$D" paired.csv --orders 100
python race.py "$D" original-first5.csv --orders 5 --solvers ilp fast
python race.py "$D" original-final95.csv --first 7 --orders 95 --solvers fast ilp
python spread.py "$D" spread-replay.csv
```

After exploratory seed 1, we used seeds 2 through 101 for each setting. `race.py` selects the top 20 unweighted means separately on each benchmark with stable ties. `spread.py` takes 15 rounded, evenly spaced rank quantiles on each of the five binary benchmarks with a 100,000-draw cap. Both sample joint row patterns by a multinomial for each increment between scheduled reports. That preserves the joint distribution at the reports. It does not reconstruct the order within each block. Nonreturns are charged the cap. Times depend on the machine and other activity.

## Credit

Hamed Khosravi and Xiaoming Huo's [Rank Confidence Sequences](https://arxiv.org/abs/2609.32211) gives the original statistical test and explains negative growth of individual pairs under fixed grids in Remark B.3 and Proposition B.4. Qi Kuang and Yin Xia's [PACE study](https://arxiv.org/abs/2611.37108) describes these challenging empirical panels in Section 6.4 and other bets in Appendix C. Our seeds and reporting schedule are our own. The Open LLM Leaderboard matrices come from Felipe Maia Polo et al., [tinyBenchmarks](https://proceedings.mlr.press/v235/maia-polo24a.html) and its [data release](https://github.com/felipemaiapolo/tinyBenchmarks). Jitendra Prajapati directed this project. OpenAI Codex developed the analysis, implementation, verification and text. This draft has no independent review or endorsement.
