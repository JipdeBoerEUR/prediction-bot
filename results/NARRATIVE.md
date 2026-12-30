**Bottom line: in this backtest, any edge before costs is too weak to tell apart
from zero, and after costs the strategy loses money.** Over 2019-01 → 2026-09,
with parameters re-chosen each year on the previous 3 years only, it returned
**−4.8% a year (Sharpe −0.51)** at base costs and **−18.2% a year** at stress
costs. Holding the same stocks equal-weighted earned +14.4% a year; SPY earned
+17.3%. This is a negative result, reported as it came out.

**What the backtest shows**

- **No reliable edge before costs.** The same trades at zero costs give +2.7% a
  year, Sharpe 0.34, against −4.8% a year after base costs. The t-statistic of
  the zero-cost daily returns is 0.95, so this could easily be chance. The data was
  also examined repeatedly, which makes the evidence weaker still.
- **The longs gained and the shorts lost, before costs.** The average trade earned
  +4.4 bps: +15.3 bps for longs and −6.5 bps for shorts. Stocks rose over this
  period, which helps longs and hurts shorts, so the gain on longs is not proof of
  catching up.
- **Costs are larger than the average gain.** The strategy holds a position for 1.7
  days on average and turns the book over about 74× a year. A round trip costs
  10 bps at base, more than twice the average gross gain. Base costs totalled about
  $54k on $100k of starting capital.
- **Beta is close to zero, but neutrality is not enforced.** Beta to SPY is 0.01
  over the whole period. Net exposure on single days ranged from −50% to +50% of
  equity. The strategy had no positions at all on 18.3% of days.
- **Only 2 of 8 test windows were positive** (2020 and 2023). 2025 returned −12.2%
  and 2026 to September −16.9%, and both were negative before costs too (−5.4% and
  −11.5%). The drawdown reached −44% in July 2026.

**How far to trust the parameters**

- **The chosen parameters are not stable.** The correction changed the chosen
  parameters in all 8 windows, and the 2024 result went from +20.5% to −0.4%
  (section 2). A result that depends this much on small changes is fragile.
- **Neighbouring parameters mostly agree.** In 7 of 8 test windows, all one-step
  neighbours had the same sign as the chosen set: negative in five, positive in
  two. In 2024 the chosen Sharpe was about zero and the neighbours ranged from
  −0.46 to +0.42.
- **The in-sample results were not convincing.** The chosen parameters averaged
  Sharpe 0.32 in training, and were negative in the first two windows. The Deflated
  Sharpe Ratio was at most 0.43, far from 0.95. It counts completed trials only, so
  it is slightly too mild.
- **The search had not converged in-sample.** In 6 of 8 windows the best training
  score still improved after trial 16. More trials were not run.

**What could bias this.** About 14% of index member-days have no price data,
mostly companies that were delisted or acquired. For a long/short book the
direction of that bias is unknown. Signals use past data only and trades fill at
the next open, which the tests check.
