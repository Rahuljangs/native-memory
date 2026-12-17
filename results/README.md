# Recorded benchmark cases

Run `python3 tools/verify_results.py` from the repository root to recompute the
reported scores and mean timings on any CPU. The script reads synthetic cases
from two separate Tacit-4B BF16 experiments on a 48 GiB M4 Pro. It checks the
arithmetic on recorded predictions and timings. It does not run inference.

Every row represents one question in its original option order. The
`expected` column gives the answer key. Each method column gives the predicted
option, numbered 0 through 3. Alternative orderings are excluded.

## Does restoring a prefix save time?

[Manufacturing data](manufacturing.csv) compares recomputing the full policy
(`fresh_full`) with restoring saved attention state (`disk_correct`). Both
methods answered 42 of 48 questions correctly. Columns ending in `_s1`, `_s2`
and `_s3` give the three warm API durations in seconds for each case. Averaging
144 calls per method gives 621.1 ms and 219.3 ms respectively.

The model was already loaded and the saved state had been prepared. These
measurements do not compare against a server with the prefix already in memory.

## Does compiling facts change accuracy?

[Multidomain data](multidomain.csv) covers six synthetic memories with 16
questions each. The original reader (`baseline`) scored 40/96. The pipeline
selected on a separate development split (`optimized`) scored 62/96. It adds
source-linked facts and sorts answer options. Running full context with the
same compiled representation (`fresh_optimized`) also scored 62/96. Both
runs used identical facts, so the accuracy gain cannot be attributed to caching.

Filter `category` for names containing `counterfactual` to see where the
pipeline struggled. It answered 7 of 36 changed-assumption questions correctly,
down from 13. On the remaining questions the score rose from 27/60 to 55/60.
The questions within each memory share records, so the examples are correlated.

## How the data was exported

[The exporter](../tools/extract_results.py) reads the original run archives
`tacit_manufacturing_v1` and `tacit4b_multidomain_v1`. It joins primary
predictions to answer keys by case ID, restores the original option indices
for sorted choices and checks timed predictions against the accuracy run.
Only the two CSV files are required to verify the headline metrics.
