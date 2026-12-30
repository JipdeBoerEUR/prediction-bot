# Do lagging stocks catch up with their peers?

A backtest of one question: does an S&P 500 stock that lags its correlated peers
catch up, and does that survive trading costs?

**There are signs of a small edge before costs, but the evidence is weak, and
costs more than remove it.** This is a negative result.

## Result

Out-of-sample backtest, 2019-01-02 to 2026-09-30, in 8 test windows.

| Book | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| Strategy, 5 bp per side + 0.5%/yr borrow | -1.8% | -0.16 | -31.0% |
| Strategy, 15 bp per side + 2%/yr borrow | -15.8% | -1.87 | -74.9% |
| Same signals, zero costs (diagnostic, not achievable) | +5.9% | 0.69 | -23.4% |
| Equal-weight S&P 500 members with prices | +14.3% | 0.76 | -40.0% |
| SPY buy and hold | +17.4% | 0.93 | -33.7% |

Source: [`results/summary.json`](results/summary.json). The full method, results
and limitations are in [`results/REPORT.md`](results/REPORT.md).

These are the numbers of the original run. That run has three known issues, listed
in [`results/AUDIT.md`](results/AUDIT.md): stocks without linked peers still got a
signal, one filter looked ahead slightly, and the last day is incomplete. A
corrected run will be added next to the original.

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
  exposure ranged from -51% to +40% of equity.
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
