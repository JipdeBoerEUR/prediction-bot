"""Tests for the scripts around the engine: they must work on Windows and Linux,
and must never save prices. All data here is made up.
"""
import ast
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest

import make_report
import run_walkforward as rw

ROOT = Path(__file__).resolve().parent.parent


def _write_toy_data(folder: Path, n_days: int = 260, n_stocks: int = 3) -> None:
    """A tiny prices.parquet + membership.parquet in the real file format."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", periods=n_days)
    tickers = [f"S{i}" for i in range(n_stocks)]
    frames = []
    for name in [*tickers, "SPY", "^VIX"]:
        close = 100 * np.cumprod(1 + rng.normal(0, 0.01, n_days))
        frames.append(pd.DataFrame({"date": dates, "ticker": name, "open": close, "high": close,
                                    "low": close, "close": close, "volume": 1e6}))
    pd.concat(frames).to_parquet(folder / "prices.parquet", index=False)
    pd.DataFrame({"member_symbol": tickers, "yf_symbol": tickers,
                  "start": dates[0], "end": pd.NaT}).to_parquet(folder / "membership.parquet", index=False)


def _days_seen_by_worker(_) -> int:
    return len(rw._MD.dates)


def test_worker_processes_load_the_price_data(tmp_path):
    # With "spawn" a worker starts empty. Without the initializer _MD is None.
    _write_toy_data(tmp_path, n_days=260)
    with rw.make_pool(1, str(tmp_path)) as pool:
        assert pool.map(_days_seen_by_worker, [0]) == [260]


def test_optuna_study_can_be_saved_and_reopened(tmp_path, monkeypatch):
    # Optuna's default file lock fails on Windows without extra rights.
    monkeypatch.setattr(rw, "OPTUNA_DIR", str(tmp_path / "optuna"))
    study = rw._study(0)
    study.add_trial(optuna.trial.create_trial(value=1.5))
    assert [t.value for t in rw._study(0).trials] == [1.5]


def test_year_without_completed_trial_stops_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(rw, "OPTUNA_DIR", str(tmp_path / "optuna"))      # empty: no trials at all
    monkeypatch.setattr(rw, "TEST_PERIODS", [("2018-06-01", "2018-06-29")])
    _write_toy_data(tmp_path, n_days=1000)
    md = rw.load_market_data(str(tmp_path))
    with pytest.raises(SystemExit, match="2018 has no completed trial"):
        rw.evaluate(md, 1, {}, str(tmp_path))


def test_saved_trades_contain_no_prices(tmp_path):
    trades = pd.DataFrame({"ticker": ["A"], "entry_px": [10.0], "exit_px": [11.0], "ret_gross": [0.1]})
    rw.save_trades(trades, str(tmp_path / "t.csv"))
    assert list(pd.read_csv(tmp_path / "t.csv").columns) == ["ticker", "ret_gross"]


def test_published_trade_files_contain_no_prices():
    paths = list((ROOT / "results").rglob("oos_trades_*.csv"))
    assert paths
    for path in paths:
        columns = pd.read_csv(path, nrows=0).columns
        assert not {"entry_px", "exit_px"} & set(columns)


def test_report_text_is_read_as_utf8(tmp_path):
    path = tmp_path / "text.md"
    path.write_bytes("−1.8% → loss".encode("utf-8"))
    assert make_report.read_text(str(path)) == "−1.8% → loss"


def test_console_messages_can_be_printed_on_windows():
    # A Windows console or log file can use cp1252, which has no arrow character.
    for script in ("download_data.py", "run_walkforward.py", "make_report.py"):
        tree = ast.parse((ROOT / script).read_text(encoding="utf-8"))
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and ast.unparse(call.func) in ("print", "sys.exit", "SystemExit"):
                for part in ast.walk(call):
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        part.value.encode("cp1252")       # raises if it can't be printed


def test_comparison_puts_original_before_corrected():
    def run(value):
        book = {"cagr": value, "sharpe": value, "max_drawdown": -0.1, "n_trades": 7}
        summary = dict.fromkeys(("oos_base", "oos_stress", "oos_gross", "ew_universe", "spy_buy_hold"), book)
        windows = pd.DataFrame({"test": ["2019-01-02→2019-12-31"], "train_sharpe": [value], "p_alpha": [value]})
        by_year = pd.DataFrame({"test": ["2019-01-02→2019-12-31"], "trades": [7], "strategy_base_return": [value],
                                "strategy_stress_return": [value], "strategy_gross_diagnostic_return": [value]})
        return summary, windows, by_year

    old, new = run(0.01), run(0.02)
    head, params, year = make_report.comparison_tables(new[0], old[0], new[1], old[1], new[2], old[2])
    assert "| Strategy, base costs | +1.0% | 0.01 | -10.0% | +2.0% | 0.02 | -10.0% |" in head
    assert "| 2019 | original | 0.01 | 0.01 |" in params and "| 2019 | corrected | 0.02 | 0.02 |" in params
    assert "| 2019 | +1.0% | +2.0% | +1.0% | +2.0% | +1.0% | +2.0% | 7 | 7 |" in year
