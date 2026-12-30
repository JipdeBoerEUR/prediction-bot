"""Exit rules for one open position: stop distance, stop-loss / trailing stop,
and the signal exit. Pure functions without state, so they are easy to test.

They come unchanged from the old bot's trade_utils.py (git tag
live-bot-archive), except that its unused take-profit option is gone.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple


def vol_scaled_stop_pct(
    sigma_daily: Optional[float],
    k: float = 3.0,
    floor: float = 0.04,
    cap: float = 0.15,
) -> float:
    """Stop distance as a fraction of the entry price: k daily standard
    deviations, but never less than `floor` or more than `cap`.

    A volatile stock gets a wider stop than a quiet one. Otherwise normal noise
    would stop it out. If sigma is missing or invalid, use `floor`.
    """
    if sigma_daily is None or not math.isfinite(sigma_daily) or sigma_daily <= 0:
        return floor
    return min(cap, max(floor, k * float(sigma_daily)))


def check_position_exit(
    side: int,
    entry_price: float,
    current_price: float,
    extreme_price: Optional[float],
    stop_pct: float,
    trail_pct: Optional[float] = None,
) -> Tuple[Optional[str], float]:
    """Is this position stopped out? Returns (reason or None, new extreme price).

    side          : +1 long, -1 short
    extreme_price : best price since entry (highest for a long, lowest for a
                    short); None on the first check
    stop_pct      : distance of the hard stop from the entry price, e.g. 0.06
    trail_pct     : distance of the trailing stop from the best price;
                    None = no trailing stop

    The trailing stop only starts once the position has been in profit, and it
    only counts when it is tighter than the hard stop.
    """
    new_extreme = float(extreme_price) if extreme_price is not None else float(entry_price)

    if (
        side not in (1, -1)
        or not math.isfinite(entry_price) or entry_price <= 0
        or not math.isfinite(current_price) or current_price <= 0
        or not math.isfinite(stop_pct) or stop_pct <= 0
    ):
        return None, new_extreme

    if side == 1:
        new_extreme = max(new_extreme, current_price)
        stop_level = entry_price * (1.0 - stop_pct)
        effective, trailing_active = stop_level, False
        if trail_pct is not None and trail_pct > 0 and new_extreme > entry_price:
            trail_level = new_extreme * (1.0 - trail_pct)
            if trail_level > stop_level:
                effective, trailing_active = trail_level, True
        if current_price <= effective:
            return ("TRAILING_STOP" if trailing_active else "STOP_LOSS"), new_extreme
        return None, new_extreme

    # Short: a loss when the price rises, so everything is mirrored.
    new_extreme = min(new_extreme, current_price)
    stop_level = entry_price * (1.0 + stop_pct)
    effective, trailing_active = stop_level, False
    if trail_pct is not None and trail_pct > 0 and new_extreme < entry_price:
        trail_level = new_extreme * (1.0 + trail_pct)
        if trail_level < stop_level:
            effective, trailing_active = trail_level, True
    if current_price >= effective:
        return ("TRAILING_STOP" if trailing_active else "STOP_LOSS"), new_extreme
    return None, new_extreme


def statarb_signal_exit(side: int, residual_z: Optional[float], exit_z: float) -> bool:
    """Signal exit, in the same z-score units as the entry.

        long  (+1): exit when z >= -exit_z
        short (-1): exit when z <= +exit_z

    Note what this does and doesn't say. z measures how far the stock lagged its
    peers TODAY. An exit means "today was no longer an unusual lag". It does not
    mean that the gap from the entry day has closed.

    A missing z never forces an exit.
    """
    if residual_z is None or not math.isfinite(residual_z):
        return False
    if side == 1:
        return residual_z >= -exit_z
    if side == -1:
        return residual_z <= exit_z
    return False
