# AGENTS.md

Instructions for every coding agent in this repo (Codex, Claude Code and others).

## Project

This is a small research project, not a trading bot. It answers one question: **does an S&P 500 stock that lags its correlated peers catch up, and does that survive trading costs?**

The answer from the corrected backtest: any edge before costs is too weak to tell apart from zero, and after costs the strategy loses money. That negative result is the outcome of the project. Presenting it clearly and correctly is the goal; making it look better is not.

## Start of every session

1. Read `PROGRESS.md` if it exists. It is local, never committed, and holds what is done, what is next, and decisions made.
2. Run `git status` and check that you are on the right branch.
3. Before you stop, update `PROGRESS.md` so that another agent can continue without this chat.

Only one agent edits at a time. If you find uncommitted changes you didn't make, ask before you touch them.

## Commands

Python 3.11. Everything must work on Windows (PowerShell) and Linux.

| Task | Command |
|---|---|
| Install | `python -m pip install -r requirements-backtest.txt` |
| Lint | `ruff check .` |
| Test | `pytest -q tests` |
| Re-run the out-of-sample evaluation (a few minutes) | `python run_walkforward.py --eval-only` |
| Rebuild the report and charts | `python make_report.py` |

- `--eval-only` overwrites files in `results/` and also touches `results/optuna/*.log`. Check `git diff` afterwards and restore the logs.
- Ask before you run `run_walkforward.py` without `--eval-only`, or `download_data.py`. The first can redo the optimisation. The second can replace the price file with revised Yahoo data that no longer matches the saved results.
- `results/REPORT.md` is generated. Change `make_report.py` or `results/NARRATIVE.md`, never the report itself.

If you rename a file or command, update this table in the same PR.

## Code map

| Path | What it does |
|---|---|
| `wfbt/data.py` | Loads prices and point-in-time index membership |
| `wfbt/signals.py` | Correlation graph, peer-implied return, residual, z-score |
| `wfbt/exits.py` | Stop-loss, trailing stop and signal exit rules |
| `wfbt/sim.py` | Day-by-day trading with next-open fills, stops and costs |
| `wfbt/metrics.py` | Sharpe, drawdown, Deflated Sharpe Ratio and other statistics |
| `wfbt/reference.py` | Simple versions of the graph maths, used only by the tests |
| `download_data.py` | Downloads prices and index membership into `data/` |
| `run_walkforward.py` | Chooses parameters on 3 past years, tests on the next year |
| `make_report.py` | Turns `results/` into the report and charts |
| `tests/` | Small synthetic tests, no price file needed |
| `results/` | The only source for published numbers. Known issues are in `results/AUDIT.md` |
| `results/original/` | The run before the correction. Never change these files |
| `CORRECTION.md` | The plan of the correction, written before the corrected run. Never change it afterwards |
| `data/` | Local input data. The price file is never committed |

## Reference numbers

Out-of-sample, 2019-01-02 to 2026-09-29, corrected run. Source: `results/summary.json`. The original run gave -1.8% a year and Sharpe -0.16 after base costs (`results/original/summary.json`).

| Book | Key in `summary.json` | CAGR | Sharpe | Max drawdown |
|---|---|---|---|---|
| Strategy, base costs | `oos_base` | -4.8% | -0.51 | -43.9% |
| Strategy, stress costs | `oos_stress` | -18.2% | -2.22 | -79.7% |
| Same signals, zero costs (diagnostic) | `oos_gross` | +2.7% | 0.34 | -25.5% |
| Equal-weight universe | `ew_universe` | +14.4% | 0.77 | -40.0% |
| SPY buy and hold | `spy_buy_hold` | +17.3% | 0.93 | -33.7% |

Base costs are 5 bp per side plus 0.5% per year borrow on shorts. Stress costs are 15 bp and 2%.

If a change moves any of these numbers, **stop and report it**. It is either a bug in the change or a bug in the old result, and the owner decides which.

## Research rules

1. **Never change the strategy, parameters, search space, test period or cost levels to improve the result.** All years up to September 2026 have been seen, so they can't serve as fresh test data. One exception was made, by the owner: the correction in `CORRECTION.md` fixed code that didn't do what the method says, and was run once. It is finished and is no reason for another one.
2. **No look-ahead.** A signal at the close of day *t* uses data up to *t* and trades at the open of *t+1*. Parameters for a test year use only earlier years. Keep the tests that prove this.
3. **New analysis is a diagnostic.** Label it that way, use the saved parameters in `results/windows.csv`, and don't re-optimise.
4. **Every published number needs a source** in `results/` or a script in this repo, named next to it.
5. **Never show the zero-cost result without the after-cost result.**
6. **Don't cite the old `optimize_params.py`.** It tuned trading costs and had no train/test split.
7. **Always state the limitations:** 13.6% of index member-days have no prices, mostly delisted companies; costs are modelled, not measured; the risk-free rate is set to 0%; the news and AI parts of the old bot were never tested.

## Data and secrets

- Never commit `data/prices.parquet` or any other raw price data, including price columns in trade files. Check `git diff --cached --stat` before every commit.
- Never commit `.env`, keys, tokens or personal files. An old API key exists in the git history: never print, copy or use it.
- No live trading and no broker connections.

## Code style

- Simple, explicit Python. The owner must be able to explain every line, so prefer a clear loop to a clever one-liner.
- Comments explain why, and explain the finance or maths where it isn't obvious.
- Pass `encoding="utf-8"` whenever you open a text file. Build paths with `os.path` or `pathlib`.
- Don't rely on `fork`. Multiprocessing must work with `spawn`, which is what Windows uses.
- Every fix or new calculation gets a test on small synthetic data, without network access or the price file.
- Ask before adding a dependency.

## Writing style

Plain English, short sentences, for a reader who knows finance but not this repo. No emojis, badge walls or sales language. Don't use "profitable", "alpha-generating" or "production-ready". Say "backtest" whenever you give a result.

## Git

- One branch and one pull request per phase, with small commits and clear messages.
- Agents push branches and open pull requests. **Only the owner merges.**
- Never commit to `main`, force-push, rewrite history, or delete remote branches or tags. Prepare the command and explain it instead.
- Never merge `cloud-backtest` or `claude/upbeat-bohr-vlq0b6`. Their history contains the price file. Copy the files you need.
- The PR description says what changed, how it was checked, and whether the reference numbers are unchanged.

## Before you say something is done

- [ ] `ruff check .` and `pytest -q tests` pass
- [ ] The reference numbers are unchanged, if you touched `wfbt/`, `run_walkforward.py` or the data loading
- [ ] No price data, keys or personal files are staged
- [ ] Numbers in the docs match `results/`
- [ ] You say plainly what you did not check

## Scope

Finish what is planned and don't add features. Write new ideas as one line under "Possible next steps" in the README.
