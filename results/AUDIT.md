# Checks and known issues

This describes the corrected walk-forward backtest, whose numbers are in
`REPORT.md`. The audit of the old trading bot is not repeated here. Its code is
under the git tag `live-bot-archive`.

## What is checked

| Check | How |
|---|---|
| Signals use past data only | `tests/test_wfbt.py` changes all later returns and confirms that earlier signals don't move |
| The filter for reused tickers uses past data only | `tests/test_wfbt.py` changes later trading volume and confirms that earlier days don't move |
| A stock without linked peers gets no signal | `tests/test_wfbt.py`, also on days when a peer has no return |
| Trades fill at the next open, with costs | `tests/test_wfbt.py`, on a small example worked out by hand |
| A gap through the stop fills at the worse open price | `tests/test_wfbt.py` |
| Parameters for a test year use the 3 years before it | `window_bounds` in `run_walkforward.py`: training ends on the last trading day before the test year |
| No test year is skipped | `run_walkforward.py` stops if a year has no completed trial, and `wfbt/sim.py` refuses a gap between test periods |
| The fast graph maths is right | `tests/test_wfbt.py` compares it with the simple version in `wfbt/reference.py` |
| The price file is the one behind the results | SHA-256 in `data/download_manifest.json`, checked on every run |

## Corrected

The original run had three errors. `CORRECTION.md` describes the fixes. It was
published before the corrected run. The original results are in `original/`.

1. **A stock without linked peers still got a signal.** Its peer-implied return
   should be undefined. Instead, a tiny numerical term in the solver left a very
   small residual, and the z-score blew that up into a normal-looking signal.
   (`wfbt/signals.py`)
2. **One small look-ahead.** The filter that removes reused tickers used a stock's
   median trading volume over its whole history, including the future.
   (`wfbt/data.py`)
3. **The last day was incomplete.** The prices were downloaded on 2026-09-30 at
   17:14 UTC, before the US market closed (`created_utc` in
   `data/download_manifest.json`). The test period now ends on 2026-09-29.

## Disclosed, and not changed

- **Index membership.** The graph is rebuilt every 21 trading days. A stock that
  leaves the index can stay in the graph until the next rebuild. Robert Half (RHI)
  was bought on 2024-06-24, the day it left the index (`oos_trades_base.csv`).
- **Neutrality is not enforced.** Beta is close to zero on average, but daily net
  exposure ranged from −50% to +50% of equity (`oos_daily.csv`).
- **Survivorship.** 13.6% of index member-days have no prices
  (`data/download_manifest.json`), mostly delisted companies. The direction of the
  bias is unknown for a long/short book.
- **Ticker filter.** It uses dividend-adjusted prices. Later dividends lower those
  a little, so the $5 million line is slightly approximate.
- **Deflated Sharpe Ratio.** It counts completed trials, not pruned ones, so the
  correction for trying many parameter sets is slightly too mild.
- **Reused data.** The years up to 2026 were looked at many times, also while the
  old bot was built. No part of this period is truly fresh test data.
