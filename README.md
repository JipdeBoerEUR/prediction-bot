# Do lagging stocks catch up with their peers?

A backtest of one question: does an S&P 500 stock that lags its correlated peers
catch up, and does that survive trading costs?

**In this backtest, any edge before costs is too weak to tell apart from zero, and
after costs the strategy loses money.** This is a negative result.

## Result

Out-of-sample backtest, 2019-01-02 to 2026-09-29, in 8 test windows.

| Book | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| Strategy, 5 bp per side + 0.5%/yr borrow | -4.8% | -0.51 | -43.9% |
| Strategy, 15 bp per side + 2%/yr borrow | -18.2% | -2.22 | -79.7% |
| Same signals, zero costs (diagnostic, not achievable) | +2.7% | 0.34 | -25.5% |
| Equal-weight S&P 500 members with prices | +14.4% | 0.77 | -40.0% |
| SPY buy and hold | +17.3% | 0.93 | -33.7% |

The t-statistic of the zero-cost daily returns is 0.95, so that gain could easily be
chance. Source: [`results/summary.json`](results/summary.json). The full method,
results and limitations are in [`results/REPORT.md`](results/REPORT.md).

### Original and corrected

These are the numbers of a corrected run. A review of the original run found three
errors: stocks without linked peers still got a signal, one filter looked ahead
slightly, and the last day was incomplete. The fixes were written down in
[`CORRECTION.md`](CORRECTION.md) and published before the corrected run, which was
done once.

| Strategy | Original: CAGR | Sharpe | Corrected: CAGR | Sharpe |
|---|---|---|---|---|
| Base costs | -1.8% | -0.16 | -4.8% | -0.51 |
| Stress costs | -15.8% | -1.87 | -18.2% | -2.22 |
| Zero costs (diagnostic) | +5.9% | 0.69 | +2.7% | 0.34 |

The corrected result is worse. The new search also chose different parameters in all 8
windows, which shows how fragile the result is. The original files are in
[`results/original/`](results/original/).

## How it works

1. Link S&P 500 stocks whose daily returns were strongly correlated in the past.
2. Each day, estimate what every stock should have returned, given its peers.
3. Measure how unusually far the stock lagged or led them that day.
4. At the next open, buy the biggest laggards and short the biggest leaders.
5. Choose the parameters on three past years, then test them on the next year.

## Limitations

- 13.6% of index member-days have no prices, mostly delisted companies. For a
  long/short book the direction of that bias is unknown.
- Trading costs are modelled, not measured. The risk-free rate is set to 0%.
- Beta is close to zero on average, but neutrality is not enforced. Daily net
  exposure ranged from -50% to +50% of equity.
- The graph is rebuilt every 21 trading days, so a stock that has left the index
  can stay in it for a while.
- The years up to 2026 were examined repeatedly, so they are not fresh test data.
- The news and AI parts of the old trading bot were never tested. That code is no
  longer here; it is under the git tag `live-bot-archive`.

## How to run it

Python 3.11, on Windows or Linux.

```
python -m pip install -r requirements-backtest.txt
ruff check .
pytest -q tests
```

The tests use made-up data. The backtest itself needs `data/prices.parquet`, which
is not published because it is Yahoo Finance data. `python download_data.py`
downloads your own copy. Yahoo revises its history, so your numbers will differ
slightly from the table.

```
python run_walkforward.py --eval-only    # re-run the test years with the saved parameters
python make_report.py                    # rebuild results/REPORT.md and the charts
```

## About

By Jip de Boer. Built with AI coding agents, with the research decisions and checks
by me. MIT licence. Index membership data:
[fja05680/sp500](https://github.com/fja05680/sp500) (MIT).
