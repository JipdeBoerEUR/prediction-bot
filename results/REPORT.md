# Walk-Forward Backtest Report — Graph Stat-Arb Strategy (price-only)

> **Backtest, not live trading.** The headline is **out-of-sample**: each test
> window was traded with parameters chosen only on the 3 years before it, and the
> test windows are stitched together. Training figures are marked IS (in-sample). Period **2019-01-02 → 2026-09-29**, universe =
> **point-in-time S&P 500 members with Yahoo Finance prices**, long/short, costs
> stated below. **Survivorship bias remains** (delisted members are missing). For a
> long/short book its direction is unknown. This is the **corrected** run. Section 2
> compares it with the original; `CORRECTION.md` has the plan, written beforehand. The news and AI parts of the old bot were
> **never tested** (no historical headline data).

## 1. Headline — out-of-sample, 2019-01-02 → 2026-09-29

| Book | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Calmar | Total return |
|---|---|---|---|---|---|---|---|
| Strategy — base costs | -4.8% | 8.8% | -0.51 | -0.71 | -43.9% | -0.11 | -31.6% |
| Strategy — stress costs | -18.2% | 8.9% | -2.22 | -2.82 | -79.7% | -0.23 | -78.9% |
| _Diagnostic: same trades, zero costs_ | +2.7% | 8.8% | 0.34 | 0.49 | -25.5% | 0.10 | +22.4% |
| Benchmark: equal-weight S&P 500 members (same universe) | +14.4% | 20.2% | 0.77 | 1.09 | -40.0% | 0.36 | +182.0% |
| Benchmark: SPY buy & hold | +17.3% | 19.2% | 0.93 | 1.31 | -33.7% | 0.51 | +242.3% |

| Book | Trades | Win rate (net) | Avg holding (days) | Turnover (one-way/yr) | Avg gross exposure | Avg net exposure | Profit factor |
|---|---|---|---|---|---|---|---|
| Strategy — base costs | 5,708 (2,855 L / 2,853 S) | 54% | 1.7 | 74.1× | 50% | -1% | 0.94 |
| Strategy — stress costs | 5,708 (2,855 L / 2,853 S) | 50% | 1.7 | 73.0× | 51% | -1% | 0.77 |

Market exposure (daily-return regression on SPY): base beta **0.01**,
annualised alpha **-4.6%** (t = -1.46);
stress beta 0.01, alpha -19.9% (t = -6.20).
t-stat of the mean daily return, base: **-1.42** (|t| < 2 ≈ not distinguishable from zero).
Beta is close to zero on average, but neutrality is **not enforced**: daily net exposure
ranged from **-50%** to **+50%** of equity.

Costs paid (base): trading $52,963, short borrow $916
on $100,000 starting capital. Exit reasons (base): RESIDUAL_REVERTED 5,444, TRAILING_STOP 205, STOP_LOSS 48, MAX_HOLD 11.

![Equity and drawdown](equity_drawdown.png)

## 2. Original and corrected

The original run had three errors: a stock without linked peers still got a signal, the
filter for reused tickers used future trading volume, and the last day was incomplete.
`CORRECTION.md` describes the fixes and was published before the corrected run. The original
files are in `results/original/`. The original period ends on 2026-09-30, the corrected one on
2026-09-29.

| Book | Original: CAGR | Sharpe | Max drawdown | Corrected: CAGR | Sharpe | Max drawdown |
|---|---|---|---|---|---|---|
| Strategy, base costs | -1.8% | -0.16 | -31.0% | -4.8% | -0.51 | -43.9% |
| Strategy, stress costs | -15.8% | -1.87 | -74.9% | -18.2% | -2.22 | -79.7% |
| Same signals, zero costs (diagnostic) | +5.9% | 0.69 | -23.4% | +2.7% | 0.34 | -25.5% |
| Equal-weight universe | +14.3% | 0.76 | -40.0% | +14.4% | 0.77 | -40.0% |
| SPY buy and hold | +17.4% | 0.93 | -33.7% | +17.3% | 0.93 | -33.7% |
| Trades (base costs) | 5,777 | | | 5,708 | | |

**A different number is not new evidence.** This data was examined repeatedly, and part of the
effect of the correction was known beforehand.

Return per test year:

| Test year | Base: original | corrected | Stress: original | corrected | Zero costs: original | corrected | Trades: original | corrected |
|---|---|---|---|---|---|---|---|---|
| 2019 | -12.3% | -8.1% | -25.1% | -22.4% | -5.2% | +0.0% | 766 | 829 |
| 2020 | +16.0% | +17.1% | +2.6% | +2.6% | +23.2% | +25.0% | 597 | 645 |
| 2021 | -8.3% | -11.9% | -23.5% | -25.9% | +0.3% | -4.1% | 880 | 839 |
| 2022 | -1.1% | -2.6% | -5.3% | -6.8% | +1.1% | -0.4% | 210 | 210 |
| 2023 | +4.1% | +2.1% | -12.0% | -13.5% | +13.1% | +10.8% | 819 | 806 |
| 2024 | +20.5% | -0.4% | -2.0% | -19.4% | +33.5% | +10.6% | 1012 | 1034 |
| 2025 | -9.6% | -12.2% | -24.5% | -24.6% | -1.1% | -5.4% | 885 | 735 |
| 2026 | -17.1% | -16.9% | -26.9% | -26.8% | -11.7% | -11.5% | 608 | 610 |

Chosen parameters:

| Test year | Run | Train Sharpe | lookback | threshold | alpha | z_window | entry_z | exit_z | max_hold | stop_k |
|---|---|---|---|---|---|---|---|---|---|---|
| 2019 | original | -0.33 | 126 | 0.6 | 2.0 | 120 | 2.0 | 0.0 | 15 | 3.5 |
| 2019 | corrected | -0.07 | 504 | 0.4 | 0.25 | 40 | 1.5 | 0.0 | 20 | 3.0 |
| 2020 | original | 0.20 | 504 | 0.4 | 2.0 | 40 | 2.0 | 0.0 | 15 | 5.0 |
| 2020 | corrected | -0.28 | 504 | 0.5 | 1.0 | 60 | 1.75 | 0.25 | 20 | 4.0 |
| 2021 | original | 0.64 | 252 | 0.5 | 2.0 | 40 | 1.75 | 0.0 | 10 | 4.0 |
| 2021 | corrected | 0.22 | 126 | 0.3 | 0.5 | 120 | 1.5 | 0.0 | 10 | 5.0 |
| 2022 | original | 0.29 | 252 | 0.5 | 1.0 | 60 | 2.0 | 0.25 | 15 | 4.5 |
| 2022 | corrected | 0.40 | 504 | 0.55 | 0.5 | 40 | 1.75 | 0.0 | 10 | 2.5 |
| 2023 | original | 0.41 | 126 | 0.45 | 0.5 | 120 | 1.75 | 0.0 | 20 | 4.5 |
| 2023 | corrected | 0.55 | 126 | 0.5 | 1.0 | 120 | 1.5 | 0.0 | 15 | 4.0 |
| 2024 | original | 0.24 | 252 | 0.4 | 0.25 | 40 | 1.75 | 0.25 | 20 | 5.0 |
| 2024 | corrected | 0.02 | 252 | 0.35 | 1.0 | 120 | 2.0 | 0.5 | 10 | 3.5 |
| 2025 | original | 0.50 | 252 | 0.4 | 0.25 | 40 | 2.25 | 0.75 | 10 | 4.0 |
| 2025 | corrected | 0.71 | 252 | 0.5 | 2.0 | 120 | 1.75 | 0.0 | 5 | 3.5 |
| 2026 | original | 0.75 | 252 | 0.3 | 0.5 | 40 | 1.5 | 0.0 | 10 | 5.0 |
| 2026 | corrected | 1.02 | 252 | 0.3 | 2.0 | 40 | 1.5 | 0.0 | 5 | 5.0 |

## 3. Plain-language summary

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


## 4. Method

**Strategy.** Every 21 trading days, link S&P 500 members whose daily returns
were correlated ≥ `threshold` over the last `lookback` days. A stock without links has no
peers and gets no signal. Each day, compute
every stock's *peer-implied* return by graph smoothing, `h = (I + αL)⁻¹x`, and the
residual `x − h`. Standardise the residual against that stock's previous
`z_window` residuals → z-score. At the close: **buy** the most negative
z ≤ −entry_z, **short** the most positive z ≥ +entry_z (max 5 long + 5 short,
10% of equity each), filled at the **next open**. Exit a long when z ≥ −exit_z and a
short when z ≤ +exit_z, on a stop of `stop_k` × daily σ (clamped 4–15%,
trailing once in profit), or after `max_hold` days. New entries only when SPY >
its 200-day average and VIX < 30. Note that z measures only *today's* lag, so an exit
means "today was no longer an unusual lag", not "the gap has closed".

**Data.** Yahoo Finance daily prices, split- and dividend-adjusted, downloaded
2026-09-30T17:14:53+00:00 (yfinance 1.2.0); S&P 500 membership history from
the public `fja05680/sp500` dataset (MIT licence). A stock must be an index member when
the graph is rebuilt and on the day of its signal. 815 stocks were members at
some point in the span; 657 have Yahoo prices; **member-day coverage
86.4%** — the missing rest are mostly
delisted/acquired companies. On average 433 members
with prices per day.

*Data cleaning (every step listed):* (1) **ticker-reuse screen** — Yahoo files
prices under today's owner of a ticker, so some old index tickers show a
different company (e.g. "EP" = El Paso Corp until 2012, a tiny firm today).
A stock is left out on every day that its median dollar volume so far, on index-member
days up to and including that day, is below $5M. Days left out:
AIV (3), AMCR (3), BBT (1,996), BKR (1), EP (100), FOXA (1), PARA (870), SUN (9).
(2) **DHR** prices before the 2016 Fortive spin-off are blanked (Yahoo's adjusted
history is mis-scaled, creating a fake +61% day). (3) Every remaining
|daily return| > 50% on a member day (5) was checked:
all came with heavy trading volume, and most match known events (PG&E 2019,
the March 2020 oil crash, Globe Life 2024); Moderna 2026-08-19 is confirmed by
volume (~40× normal) only. All were **kept** — no clipping. Nothing else was modified.
SHA-256 of prices.parquet: `a7222df6245dee945087de224c377e7515059f12c7d3a7f49e5f0a8034f1ff84`.

**Costs** (every fill, per side, plus a borrow fee on shorts):

| Level | Commission | Slippage (½ spread + impact) | Total per side | Short borrow |
|---|---|---|---|---|
| Base | 1 bp | 4 bp | 5 bp | 50 bp/yr |
| Stress | 1 bp | 14 bp | 15 bp | 200 bp/yr |

Parameters were optimised under **base** costs only; the stress run re-trades the
same chosen parameters with higher costs. Cash earns 0% (no T-bill data), which
also means Sharpe uses a 0% risk-free rate. The "zero costs" row is a **diagnostic
only** (same parameters and signals, no costs) showing how much gross edge the
costs consume — it is not an achievable result.

**Walk-forward.** 8 windows: train 3 calendar years → test the next
year (2026 = Jan–Sep). Parameters re-chosen each window; positions carry over at
the switch instead of being force-closed.

**Search space** (grid, so "neighbour" is well-defined). The ranges follow finance logic, but
earlier work on the old bot had already looked at part of this period:

| Parameter | Values | Why this range |
|---|---|---|
| lookback (correlation window, days) | [126, 252, 504] | 6 months–2 years: shorter = noisy correlations, longer = stale relationships |
| threshold (min correlation for a link) | [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6] | < 0.3 links are mostly noise; > 0.6 leaves few links outside same-industry pairs |
| alpha (peer pull) | [0.25, 0.5, 1.0, 2.0] | log-spaced: peers barely matter → peers dominate |
| z_window (residual history, days) | [40, 60, 120] | ~2–6 months of the stock's own residual volatility |
| entry_z | [1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0] | < 1.5 fires constantly on noise; > 3 is too rare to trade |
| exit_z | [0.0, 0.25, 0.5, 0.75, 1.0] | 0 = wait until the stock no longer lags on the day; 1 = exit while it still lags |
| max_hold (days) | [5, 10, 15, 20] | short-term reversal literature: effects last ~1–4 weeks |
| stop_k (stop in daily σ) | [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0] | 2σ = tight (stopped on noise), 5σ = loose |

**Fixed, not optimised:** 5 long + 5 short slots at 10% each, rebuild every 21 days,
regime filter (SPY 200-DMA, VIX 30), costs. **Sentiment threshold: not in the search
space** — no historical sentiment data exists.

**Optimiser.** Optuna TPE sampler (seed 42 + window), per window: 12 random
"coarse" trials, then TPE "fine" trials concentrated near the best so far.
Objective = Sharpe of daily net returns over the 3 training years (base costs);
< 30 trades → score −1. MedianPruner stops a trial early if its Sharpe after training
year 1 or 2 is below the median of earlier trials. The 8 windows run in
4 processes; every trial is checkpointed to `results/optuna/window_<k>.log`.

**Trials run (multiple-testing count): 256** — complete 184,
pruned 72, failed 0. Plus 103
robustness evaluations (the chosen sets and their neighbours, below) that were **not** used to choose anything.
Optimisation wall-clock: 1.8 min
(budget 90 min; deadline hit: False).

## 5. Results by sub-period (each test window, out-of-sample)

| Test window | Strategy base | Strategy stress | Zero-cost diagnostic | EW members | SPY | Strat. Sharpe (OOS) | Train Sharpe (IS) | Strat. MaxDD | Trades |
|---|---|---|---|---|---|---|---|---|---|
| 2019-01-02→2019-12-31 | -8.1% | -22.4% | +0.0% | +30.9% | +31.1% | -1.22 | -0.07 | -12.9% | 829 |
| 2020-01-02→2020-12-31 | +17.1% | +2.6% | +25.0% | +14.3% | +18.3% | 1.69 | -0.28 | -3.7% | 645 |
| 2021-01-04→2021-12-31 | -11.9% | -25.9% | -4.1% | +30.1% | +28.7% | -1.28 | 0.22 | -19.6% | 839 |
| 2022-01-03→2022-12-30 | -2.6% | -6.8% | -0.4% | -10.8% | -18.2% | -0.56 | 0.40 | -5.0% | 210 |
| 2023-01-03→2023-12-29 | +2.1% | -13.5% | +10.8% | +15.9% | +26.2% | 0.27 | 0.55 | -8.3% | 806 |
| 2024-01-02→2024-12-31 | -0.4% | -19.4% | +10.6% | +13.4% | +24.9% | -0.00 | 0.02 | -5.7% | 1034 |
| 2025-01-02→2025-12-31 | -12.2% | -24.6% | -5.4% | +12.1% | +17.7% | -1.39 | 0.71 | -13.0% | 735 |
| 2026-01-02→2026-09-29 | -16.9% | -26.8% | -11.5% | +10.2% | +12.9% | -1.97 | 1.02 | -25.7% | 610 |

Strategy positive in **2 of 8** test windows; beat the equal-weight
universe in **2 of 8**.

![Per-window returns](oos_by_window.png)

## 6. Chosen parameters per window (stability check)

Parameters that jump around from window to window are a sign the optimiser is
fitting noise. **DSR** = Deflated Sharpe Ratio of the chosen in-sample result
given the *completed* trials in that window. Pruned trials have no final Sharpe and are not
counted, so the correction is slightly too mild (probability the true IS Sharpe > 0 after the
selection effect; < 0.95 = the in-sample "best" is not statistically convincing).

| Test window | Train Sharpe (IS) | Trades (IS) | DSR | lookback | threshold | alpha | z_window | entry_z | exit_z | max_hold | stop_k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2019-01-02→2019-12-31 | -0.07 | 2436 | 0.03 | 504 | 0.4 | 0.25 | 40 | 1.5 | 0.0 | 20 | 3.0 |
| 2020-01-02→2020-12-31 | -0.28 | 2656 | 0.04 | 504 | 0.5 | 1.0 | 60 | 1.75 | 0.25 | 20 | 4.0 |
| 2021-01-04→2021-12-31 | 0.22 | 2099 | 0.33 | 126 | 0.3 | 0.5 | 120 | 1.5 | 0.0 | 10 | 5.0 |
| 2022-01-03→2022-12-30 | 0.40 | 2428 | 0.17 | 504 | 0.55 | 0.5 | 40 | 1.75 | 0.0 | 10 | 2.5 |
| 2023-01-03→2023-12-29 | 0.55 | 1646 | 0.37 | 126 | 0.5 | 1.0 | 120 | 1.5 | 0.0 | 15 | 4.0 |
| 2024-01-02→2024-12-31 | 0.02 | 2155 | 0.09 | 252 | 0.35 | 1.0 | 120 | 2.0 | 0.5 | 10 | 3.5 |
| 2025-01-02→2025-12-31 | 0.71 | 1922 | 0.43 | 252 | 0.5 | 2.0 | 120 | 1.75 | 0.0 | 5 | 3.5 |
| 2026-01-02→2026-09-29 | 1.02 | 2515 | 0.35 | 252 | 0.3 | 2.0 | 40 | 1.5 | 0.0 | 5 | 5.0 |

## 7. Robustness — neighbouring parameters

For each window, every parameter was moved one grid step up/down (one at a time)
and re-traded on the same test window. A real edge should survive small changes;
a lone spike surrounded by bad neighbours is overfitting. (These runs start each
test window with no positions, so "chosen" can differ slightly from section 5,
where positions carry over between windows.)

| Test year | Chosen OOS Sharpe | Neighbours | Median neighbour OOS Sharpe | Neighbours with OOS Sharpe > 0 | Median neighbour IS Sharpe |
|---|---|---|---|---|---|
| 2019 | -1.22 | 10 | -1.30 | 0% | -0.22 |
| 2020 | 1.49 | 14 | 1.53 | 100% | -0.57 |
| 2021 | -0.91 | 10 | -0.77 | 0% | 0.16 |
| 2022 | -1.02 | 13 | -1.02 | 0% | 0.21 |
| 2023 | 0.27 | 12 | 0.48 | 100% | 0.37 |
| 2024 | 0.00 | 15 | -0.02 | 40% | -0.03 |
| 2025 | -1.34 | 12 | -1.36 | 0% | 0.53 |
| 2026 | -1.92 | 9 | -1.89 | 0% | 0.85 |

![Neighbour robustness](neighbours.png)

## 8. Convergence

| Test year | Trials | Pruned | Best IS Sharpe after half the trials | Best IS Sharpe final | Last improvement at trial # |
|---|---|---|---|---|---|
| 2019 | 32 | 12 | -0.22 | -0.07 | 27 |
| 2020 | 32 | 8 | -0.33 | -0.28 | 17 |
| 2021 | 32 | 17 | 0.18 | 0.22 | 16 |
| 2022 | 32 | 4 | 0.13 | 0.40 | 29 |
| 2023 | 32 | 9 | 0.55 | 0.55 | 12 |
| 2024 | 32 | 6 | -0.10 | 0.02 | 31 |
| 2025 | 32 | 13 | 0.62 | 0.71 | 28 |
| 2026 | 32 | 3 | 0.62 | 1.02 | 24 |

If the best in-sample score was still improving near the last trial, the search
had **not converged** — more trials might find a better *in-sample* score (which,
per sections 6–7, would not necessarily help out-of-sample).

## 9. Limitations — read before quoting any number

1. **Survivorship bias (direction unknown).** Only 86.4% of index member-days have prices;
   the missing members are mostly companies that were acquired, went bankrupt or
   were delisted. The equal-weight benchmark is probably flattered. The strategy holds
   longs *and* shorts, so missing stocks could have helped or hurt it.
2. **News and AI parts never tested.** The old bot's headline gates, LSTM forecast and
   "brain" model are absent. This is the price-only idea.
3. **Reused data.** The years up to 2026 were examined repeatedly, before and during the
   correction. This is not a fresh test, and a t-statistic above 2 would not change that.
4. **Costs are modelled, not measured.** Flat bps per side; no market-impact curve,
   no hard-to-borrow names, no borrow recalls, no short-sale restrictions. Fills at
   the open assume the open price was obtainable.
5. **0% risk-free rate** in Sharpe/Sortino and 0% on cash.
6. **Daily bars:** stop-losses use the day's high and low. The order in which they happened
   is unknown, so a trailing stop can be missed until the next day.
7. **Multiple testing:** 256 trials across windows. The OOS design protects
   the headline from direct selection bias, but the *design* (search space, costs,
   windows) was chosen by a human who knows market history 2019–2026.
8. **Adjusted prices:** dividend-adjusted, so dividends are treated as reinvested
   for longs; shorts implicitly pay them (correct direction).
9. **Index membership is not checked every day.** The graph is rebuilt every 21 trading days, so
   a stock that leaves the index can stay in it until the next rebuild. Robert Half (RHI) was
   bought on 2024-06-24, the day it left the index, and sold a day later.

## 10. Reproduce

```
python -m pip install -r requirements-backtest.txt
python download_data.py
python run_walkforward.py --budget-min 90
python make_report.py
```
The price file is Yahoo Finance data and is not published. Yahoo revises its history, so a new
download will give slightly different numbers. The SHA-256 above identifies the file used here.
Seeds: numpy/random 42; Optuna TPE seed 42+window. Resuming an interrupted
run continues the saved studies but the sampler's random state restarts, so a
resumed run is not bit-identical to an uninterrupted one.
Versions: Python 3.11.15, numpy 2.4.3, pandas 3.0.1, Optuna 5.0.0.

Files: `oos_daily.csv` (equity curves + exposure), `oos_trades_base.csv` /
`oos_trades_stress.csv` (every closed trade, without prices), `oos_by_window.csv`, `windows.csv`
(chosen params), `all_trials.csv` (every Optuna trial), `neighbours.csv`,
`convergence.csv`, `summary.json`, `optuna/` (checkpoints), `original/` (the run before the
correction).
