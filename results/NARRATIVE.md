**Bottom line: there are signs of a small edge before costs, but the evidence is
weak, and costs more than remove it.** In this out-of-sample backtest over
2019-01 → 2026-09, with parameters re-chosen each year on the previous 3 years
only, the strategy returned **−1.8% a year (Sharpe −0.16)** at base costs and
**−15.8% a year** at stress costs. Holding the same stocks equal-weighted earned
+14.3% a year; SPY earned +17.4%. This is a negative result, reported as it came
out.

**What the backtest shows**

- **A weak sign of an edge before costs.** The same trades at zero costs give
  +5.9% a year, Sharpe 0.69, against −1.8% a year after base costs. The average
  trade earns +8.5 bps before costs, but part of that is the general rise of the
  market while the trade was open. This data was examined repeatedly, so a
  t-statistic near 2 is weak evidence.
- **Costs more than remove it.** The strategy holds a position for 1.7 days on
  average and turns the book over about 76× a year. A round trip costs 10 bps at
  base, more than the 8.5 bps average gross gain. Base costs totalled about $58k
  on $100k of starting capital.
- **Beta is close to zero, but neutrality is not enforced.** Beta to SPY is 0.01
  over the whole period. Net exposure on single days ranged from −51% to +40% of
  equity. The strategy had no positions at all on 18.5% of days.
- **The result changes from year to year.** Only 3 of 8 test windows were
  positive (2020, 2023, 2024). 2025 returned −9.6% and 2026 to September −17.1%,
  and both were negative before costs too (−1.1% and −11.7%). The drawdown
  reached −31% in mid-2026.

**How far to trust the parameters**

- **Neighbouring parameters give the same sign.** In every test window, all
  one-step neighbours had the same sign as the chosen set. This is weaker than it
  sounds: the holding limit was never reached out of sample, so most neighbours
  that only change `max_hold` are the same run again.
- **The in-sample results were not convincing.** The chosen parameters averaged
  Sharpe 0.34 in training. The Deflated Sharpe Ratio was at most 0.44, far from
  0.95. It counts completed trials only, so it is slightly too mild. In the first
  window even the best training result was negative.
- **The search had not converged in-sample.** In 6 of 8 windows the best training
  score still improved after trial 16. More trials were not run.

**What could bias this.** About 14% of index member-days have no price data,
mostly companies that were delisted or acquired. For a long/short book the
direction of that bias is unknown. Signals use past data only and trades fill at
the next open, which the tests check. The original run did have one small case of
look-ahead, in the filter for reused tickers (see `AUDIT.md`).
