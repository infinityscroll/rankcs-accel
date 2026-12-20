# Try RankCS on a table of your own

**[Open the lab](https://infinityscroll.github.io/rankcs-accel/)** or [download the self-contained HTML file](https://raw.githubusercontent.com/infinityscroll/rankcs-accel/main/docs/index.html). No Python or solver installation is needed for the browser. The [Python release](../README.md) is the implementation timed in the 16.70× study. This page uses a separate JavaScript implementation.

## A first comparison

1. Start with MMLU, five places and **Half reserve**. At 4,936,473 draws the exact test has confirmed five places. The shortcut has confirmed four. Select **Shortcut** above the table to find the two undecided models at the cutoff. Click its **First at** link to see when it catches up.
2. Switch to **Default**. The same sequence of items leaves the top five open at 10 million draws. Changing the betting rule changes the evidence. Changing the solver alone should preserve the exact decisions.
3. Choose **Open CSV** for a fixed table, or download the synthetic example in that dialog. Supply one header and one row per common item. Use 2–40 model columns with complete scores in [0, 1], higher is better. Use UTF-8, standard comma-separated quoting, no blank records and at most 16 MiB. An optional first column named `id`, `item` or `item_id` needs distinct nonempty values.
4. Inspect **Export**. Counts only is a small diagnostic summary. Full JSON contains model names, mean scores, rank bounds, a comparison history and, for imports, the numeric row permutation. Keep full exports private when needed.

The site serves the same file you can build with `python browser/build.py` at the project root. To run a checked-out copy offline, serve only the static directory with `python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open `http://127.0.0.1:8000/`. The scoring file stays in a local worker. The page includes no telemetry, uploads, third-party scripts or persistent storage. Visiting a hosted site still makes a request to the host. External links lead to other sites. Check every export before sharing.

If you tried this on an evaluation, [tell us what actually happened](https://github.com/infinityscroll/rankcs-accel/issues/new?template=field-report.md). A failure or a decision to keep the faster shortcut is useful feedback. Please leave out confidential names and data.

## Verify the results locally

Install the [release wheel](../README.md#compare-on-your-machine). For an imported score table, use the exact same rows in their original order with the matching **full** JSON.

```sh
python browser/verify_export.py rankcs-report.json --csv scores.csv
```

This reruns the upstream integer program and shortcut in Python, checks every directed comparison at every report, and checks the displayed means, rank intervals and first top-k resolution times. The integer program can be expensive. Add `--fast` for the accelerated Python solver. For either public IID replay, omit `--csv`. The illustrative synthetic preset can be downloaded and reimported as a CSV before verification. The counts-only summary cannot be verified this way.

Expect `status` equal to `match`. An incomplete search, failed confidence set, invalid report or disagreement requires inspection. Agreement checks consistency with the provided table, permutation and settings. It cannot establish the source of a table or whether the panel was chosen in advance.

## Statistical scope

The two included leaderboards simulate independent draws with replacement from **fixed empirical panels**, using seed 2 of the [near-tie experiment](../examples/near_ties/). Each includes 20 models selected by their score on that specific benchmark. These are historical demonstrations. They do not rank current models. We store simulated cumulative successes and pair wins at 122 reports, not the original item tables. The browser uses the same five default bets and the same seven smaller fractions as that experiment. The schedule ends before the optional strategy would change its last bet.

Each local import draws one uniform random permutation without replacement and evaluates up to 100 reports with the default five bets and the finite-population correction. The target is the table itself. Each report counts strict comparisons across models, allowing ties in the underlying order. Membership is certified only when the whole rank interval lies in the top k. Treat an open result as undecided. A complete table can also be ranked by sorting its final means directly. The sequential question is how early one could have stopped.

The RankCS error level of 0.05 applies across reports of a single prespecified experiment under its sampling assumptions. Choosing a rule or repeating shuffles based on the answers changes that interpretation. For the synthetic example, the file order is fixed for illustration. This app is for replays, with no model calls or actual savings implied.

## Implementation and checks

- [study.js](study.js) computes mixture wealth and the shortcut. For a fixed table, five log accounts are accumulated separately. The update is equivalent in real arithmetic to the reference mixture, with a different floating-point order.
- [engine.js](engine.js) uses the [same ordering problem and simultaneous bounds](../FILTER.md). It skips LP and integer-program dependencies. The remaining comparisons use a bounded search over strict and tied pair relations. A feasible order must pass every report. Each search node propagates transitivity and tests lower bounds at **each** previous report. For a stronger bound on a selected report, subtract each pair's minimum cost. For each triple, take the minimum sum of residuals across its 13 weak orders, add it to the bound and reduce each involved state by at most that amount, flooring at zero. Every feasible triple previously paid at least that much. The sum of the reductions on its chosen states is at least the added amount, so the new bound plus remaining residuals still underestimates the original cost. This permits overlapping triples.
- For the supplied binary64 evidence, costs are rounded down at a power-of-two scale for rejection tests. Feasible witnesses are checked with a conservative upper sum and margin. Branches near the numerical boundary can abstain. The worker stops after 25,000 nodes per query or 35,000 per report. Unfinished searches are flagged and never treated as proofs. The worst case remains exponential. This is a numerical implementation without formal certification.
- [agreement.csv](agreement.csv) records the 600-stream replay from raw scores. The JavaScript implementation matched **24,016,000** directed reference decisions across 63,200 reports with zero abstentions. The shortcut matched its own archived masks as well. The exact method certified 74,590 additional directed decisions summed over report positions. A previously certified comparison can count repeatedly. This figure is neither a count of distinct model pairs nor a cost saving.

## Reproduce the checks

Run from the project root with Node.js 24 and Python 3.12. The build uses the standard library. The JavaScript tests use built-in Node modules. They compare against exhaustive weak orders for 2–7 models, exercise capped searches, test CSV parsing and replay both examples.

```sh
node --test browser/test.cjs browser/workflow.cjs
python browser/build.py /tmp/rankcs-check.html
cmp /tmp/rankcs-check.html docs/index.html
```

For a full replay, follow the [source table instructions](../examples/near_ties/#rebuild-from-the-source-scores) and [verify and extract the study archive](../benchmarks/#first-check-the-records). Use the indicated NumPy and SciPy versions. Set `D` to the processed data directory and `PAIRED` to the archive's `rank-certification/results/paired` directory. The input pipe streams each reordered score table directly to Node. No score files are written. Use a little-endian host.

```sh
python browser/presets.py "$D" > /tmp/rankcs-presets.json
cmp /tmp/rankcs-presets.json browser/presets.json
python browser/streams.py "$D" "$PAIRED" | node browser/replay.cjs > /tmp/rankcs-replay.csv
cmp /tmp/rankcs-replay.csv browser/agreement.csv
```

The final column counts search nodes. Different numerical libraries may change that count. Inspect differences as well as the summary on standard error.

Hamed Khosravi and Xiaoming Huo introduced [Rank Confidence Sequences](https://arxiv.org/abs/2609.32211). The simulated panels derive from the [tinyBenchmarks](https://github.com/felipemaiapolo/tinyBenchmarks) tables via their [supplement](https://github.com/HamedKhosravi99/rank-confidence-sequences-supplement). Jitendra Prajapati directed RankCS Accel. OpenAI Codex developed this implementation, its analysis and tests. These are internal checks. External evaluation is welcome.
