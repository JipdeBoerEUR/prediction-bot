# Correction of the original run

Written and pushed on 2026-12-30, **before** the corrected backtest was run.

## Why

A review of the original run found places where the code does not do what the
method says. This is a correction, not tuning. The original numbers were -1.8% a
year, Sharpe -0.16, after base costs.

**What we have already seen.** During the review we left out the trades from
fix 1, with the original parameters. That moved the result after base costs from
-1.8% to -0.9% a year. So we know that fix 1 probably makes the result look better.
We also saw that fixes 2 and 3 hardly change it when the original parameters are
kept. We have not seen a new parameter search with any of the fixes.

**We publish the corrected result whatever it is.**

## The three fixes

1. **A stock with no peers gets no signal.** If a stock has no link in the graph
   used that day, there is no peer-implied return, so its residual and z-score are
   missing (NaN). On a day when some stocks have no return, the graph used is the
   one without those stocks. The original code gave such a stock a signal based on
   its own return only.
   The exit rules stay the same. A missing z-score never forces an exit, so a
   position in a stock that loses its links stays open until its stop or its holding
   limit.
2. **The filter for reused tickers uses past data only.** On each day it takes the
   median dollar volume of the index-member days up to and including that day. Below
   $5 million, the stock is not treated as a member that day. The original code used
   the median over the whole history, including the future.
3. **The test period ends on 2026-09-29.** The data was downloaded on 2026-09-30
   before the US market closed, so that day is incomplete.

There is also a guard: the run stops if a test year has no completed trial. The
original code would have skipped that year. This never happened, so the guard
changes no result.

## What stays the same

The search space, the random seeds, 32 trials per window, the three training years,
the cost levels, the exit rules, the position limits, the market filter and the
price file (SHA-256 in `data/download_manifest.json`). Python 3.11 with the pinned
packages, as in the original run.

## Order of work

1. Commit and push this file.
2. Run the original code (commit `7153ea9`) again from scratch, in a separate folder.
   It must pick the parameters in `results/windows.csv`. If not, stop.
3. Make the fixes, with tests.
4. Run the corrected optimisation and evaluation **once**, in a new Optuna folder.
5. Publish original and corrected side by side. The corrected result is the headline.

No further changes after seeing the result. If another bug turns up, the work stops
and the owner decides.

## Known and not changed

- Stocks that leave the index can stay in the graph until the next rebuild.
- The dollar volume in fix 2 uses Yahoo's dividend-adjusted prices. Later dividends
  lower those prices a little, so the $5 million line is slightly approximate.
- All years up to 2026 were examined repeatedly. The corrected run is not a fresh
  test, and a better number is not new evidence.
