# Shortlist speech recognizers before judging every error

**Use case.** You have normalized transcripts for a fixed set of recordings. Which three recognizers have the lowest macro utterance error rate (UER) on that set? You can ask for the expensive error verdicts in batches and stop judging a recognizer once its top-three status is settled. You still need all scores to publish a complete leaderboard.

We replayed the published results from [Sierra's MU-Bench](https://github.com/sierra-research/mu-bench/tree/93cc0c6450652805fa88c603e246121f34a10cfd). The 12 complete providers cover the same 4,270 utterances in five locales. Of 51,240 provider–utterance cells, 19,276 had normalized word differences eligible for a significance judgment. The rest had a known zero verdict. The code checks all 60 locale results and all 12 macro results for both UER and WER against the [public table](https://github.com/sierra-research/mu-bench/blob/93cc0c6450652805fa88c603e246121f34a10cfd/results/leaderboard.json).

| Rule for a three-provider shortlist | Mean eligible verdicts revealed | Range |
|---|---:|---:|
| Score every cell that needs a verdict | 19,276 | 19,276 |
| Worst-case completion bounds | 15,106.15 | 14,978–15,288 |
| Exact, keep scoring everyone until the whole list settles | 8,582.79 | 3,496–13,420 |
| e-Bonferroni, retire individually | 3,590.68 | 2,039–5,109 |
| RankCS shortcut, retire individually | 3,589.95 | 2,039–5,109 |
| Original exact ILP, retire individually | 3,467.03 | 1,986–4,951 |
| Accelerated exact ILP, retire individually | **3,467.03** | 1,986–4,951 |

Across 100 random orders, both exact implementations recovered the same top three as full scoring. They agreed on 591,624 directed decisions across 4,482 reports. The original made 5,662 integer solves. Screening avoided all of them on this panel. The exact rule used **122.92 fewer judgments on average than the shortcut** (3.424% fewer, 99 wins and one tie). Most of the reduction versus a full evaluation comes from early stopping and retirement. The accelerator changes the work done to make each decision. It preserves the decisions and the number of judgments.

These are our retrospective measurements on a single public table. We ran this independently of Sierra and the providers. We made no transcription or judgment calls. We counted eligible cells, without estimating API requests, dollars, normalization, latency or billing. Confidence here concerns only random ordering of a fixed table of verdicts. It says nothing about fresh recordings or a fresh stochastic judge.

## Try the recorded panel

Install the [released wheel](../../README.md#compare-on-your-machine) and run these commands from this directory. The summary checks the [aggregate records](records.csv) offline. The next command streams a pinned public repository archive into memory, runs one order and checks that the live requests give the same results as both batch implementations. The archive includes text. We extract no files and publish no transcripts, per-item labels or identifiers.

```sh
python summarize.py
URL=https://codeload.github.com/sierra-research/mu-bench/tar.gz/93cc0c6450652805fa88c603e246121f34a10cfd
curl -qfsSL "$URL" | python replay.py
```

For seed 2 expect 3,683 eligible verdicts for either exact solver and 3,743 for the shortcut. To rerun all orders with the frozen software versions, use Python 3.12.9, NumPy 1.26.4 and SciPy 1.15.3. Start with a fresh output filename.

```sh
curl -qfsSL "$URL" | python replay.py --orders 100 --out rerun.csv
python summarize.py rerun.csv
python -m pytest -q test_shortlist.py
```

Pytest is needed only for the last command. The replay stops on a disagreement and flags failed sets, solver abstentions, wrong strict comparisons and full-table fallbacks. None occurred in the archived runs. The file also includes top-one and top-five sensitivity checks. Changing k changes the decision problem.

## Try your own fixed panel

[shortlist.py](shortlist.py) is a stand-alone example that imports the released package. It needs consecutive locale numbers starting at zero, a boolean matrix of potentially nonzero cells and a callback that returns a binary error flag for each requested cell, in order. All unmarked cells **must** have zero error. The example below uses synthetic labels to show the interface.

```python
import numpy as np
from shortlist import shortlist

rng = np.random.default_rng(24)
locale = np.repeat([0, 1], [750, 1000])
eligible = rng.random((len(locale), 5)) < 0.55
errors = eligible & (rng.random(eligible.shape) < [0.1, 0.2, 0.3, 0.75, 0.9])

def judge(items, providers):
    return errors[items, providers]

result = shortlist(locale, eligible, judge, k=3, seed=41)
print(result.chosen, result.judgments, result.fallback)
```

For a prospective test, fix the panel, masks, outcomes or deterministic scoring function, metric, k and error budget first. Leave `seed=None` or use a fresh independent draw. Do not search seeds for a favorable outcome. A reproducible pilot can hide stored verdicts behind the callback and compare the result with the completed table afterward. Scores must be invariant to the query order and batch. No model can rejoin once retired. On failure, numerical abstention or an unsettled cutoff, the adapter requests all remaining eligible verdicts. A tie across the completed cutoff gives `chosen=None`.

## What is being certified?

The [scorer](https://github.com/sierra-research/mu-bench/blob/93cc0c6450652805fa88c603e246121f34a10cfd/scoring/score.py) aggregates the indicator `majorErrorsCount > 0` for UER (field `significantWer`). It rounds each locale rate to four decimals, averages across locales and rounds again. We use this endpoint directly. The [alignment code](https://github.com/sierra-research/mu-bench/blob/93cc0c6450652805fa88c603e246121f34a10cfd/scoring/metrics.py) skips the significance step for an empty normalized reference or no edits. On this snapshot our eligibility mask matches both normalized token differences with nonempty references and the saved nonempty error lists. Six incomplete providers are excluded.

Write $y_{ij}$ for the binary error on item $i$ and provider $j$, $n_l$ for the number of items in locale $l$, $n_*$ for the smallest locale size, $N$ for the total and $L$ for the number of locales. For the raw macro error $\mu_j$, set

$$
x_{ij}=(1-y_{ij})n_*/n_{l(i)},\qquad
C=L n_*/N,\qquad \bar x_j=C(1-\mu_j).
$$

The published rounded error differs from $\mu_j$ by at most 0.0001 up to floating-point rounding. Use $g=0.00020001 C$ to cover both endpoints. Under the null that $j$ does not strictly beat $k$ on rounded error, the full-table mean of

$$
\frac{x_{ij}}{1+g} - \frac{x_{ik}+g}{1+g}
$$

is nonpositive. Both terms are in $[0,1]$. We feed two columns per provider to the fixed-population RankCS mixture and take the first-to-second block of ordered comparisons, dropping the diagonal. The same guard covers the intermediate mean of rounded locale rates.

Sampling is a uniform permutation of all items. While both providers are active their pair sees every item. We freeze both copies at retirement, so each true null keeps a stopped nonnegative test supermartingale under this sampling design. The average over the true weak order's null pairs is again one. The uniform [RankCS test](../../FILTER.md) uses this average to control the probability of any erroneous strict comparison over the reporting sequence, under its assumptions and subject to the solver's numerical limits. Outcomes for speakers or providers need not be independent within the fixed table. We do not estimate the population UER of future speakers or replace the benchmark's significance analysis.

We used α = 0.05, reports at `ceil(h N / 100)` for h from 1 through 100 and seeds 2–101 after exploring the table and seed 1. The comparison against worst-case bounds uses the same known-zero mask, rounding, reports and individual retirement. It only settles a pair if the largest possible error of one provider is below the smallest possible error of the other.

## Sources and credit

Andrea Li and Soham Ray (2026), [MU-Bench: A Multilingual Transcription Benchmark from Real Phone Calls](https://github.com/sierra-research/mu-bench). See the [source license and citation](https://github.com/sierra-research/mu-bench/tree/93cc0c6450652805fa88c603e246121f34a10cfd#license) for the Apache 2.0 software and CC BY-NC 4.0 data terms. This is an independent noncommercial research example. Hamed Khosravi and Xiaoming Huo developed [Rank Confidence Sequences](https://arxiv.org/abs/2609.32211). Jitendra Prajapati directed this project. OpenAI Codex designed and implemented the adapter, performed the analysis and prepared this example.
