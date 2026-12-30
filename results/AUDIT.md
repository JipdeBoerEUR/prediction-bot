# Checks and known issues

This describes the original walk-forward backtest, whose numbers are in
`REPORT.md`. The audit of the old trading bot is not repeated here. Its code is
under the git tag `live-bot-archive`.

## What is checked

| Check | How |
|---|---|
| Signals use past data only | `tests/test_wfbt.py` changes all later returns and confirms that earlier signals don't move |
| Trades fill at the next open, with costs | `tests/test_wfbt.py`, on a small example worked out by hand |
| A gap through the stop fills at the worse open price | `tests/test_wfbt.py` |
| Parameters for a test year use the 3 years before it | `window_bounds` in `run_walkforward.py`: training ends on the last trading day before the test year |
| The fast graph maths is right | `tests/test_wfbt.py` compares it with the simple version in `wfbt/reference.py` |
| The price file is the one behind the results | SHA-256 in `data/download_manifest.json`, checked on every run |

## Known issues in the original run

These are not fixed here, so that the published numbers stay as they were. They
will be corrected in a separate step, and both results will be shown.

1. **A stock without linked peers still gets a signal.** Its peer-implied return
   should be undefined. Instead, a tiny numerical term in the solver leaves a very
   small residual, and the z-score blows that up into a normal-looking signal. Such
   a trade says nothing about catching up with peers. (`wfbt/signals.py`)
2. **One small look-ahead.** The filter that removes reused tickers uses a stock's
   median trading volume over its whole history, including the future.
   (`wfbt/data.py`)
3. **The last day is incomplete.** The prices were downloaded on 2026-09-30 at
   17:14 UTC, before the US market closed (`created_utc` in
   `data/download_manifest.json`).

## Disclosed, and not changed

- **Index membership.** The graph is rebuilt every 21 trading days. A stock that
  leaves the index can stay in the graph until the next rebuild. H&R Block (HRB)
  was bought on 2020-09-21, the day it left the index (`oos_trades_base.csv`).
- **Neutrality is not enforced.** Beta is close to zero on average, but daily net
  exposure ranged from −51% to +40% of equity (`oos_daily.csv`).
- **Survivorship.** 13.6% of index member-days have no prices
  (`data/download_manifest.json`), mostly delisted companies. The direction of the
  bias is unknown for a long/short book.
- **Deflated Sharpe Ratio.** It counts completed trials, not pruned ones, so the
  correction for trying many parameter sets is slightly too mild.
- **Reused data.** The years up to 2026 were looked at many times, also while the
  old bot was built. No part of this period is truly fresh test data.
