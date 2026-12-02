"""A registry of causal, single-symbol, single-timeframe feature functions."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Feature:
    function: Callable[[pd.DataFrame, int], pd.Series]
    lookback: Callable[[int], int]  # minimum raw bars to seed a value


def parameter_grid(standards):
    """Expand integer bar windows. An odd half-window exercises both roundings."""
    if isinstance(standards, Integral):
        standards = [standards]
    out = set()
    for n in standards:
        if isinstance(n, bool) or not isinstance(n, Integral) or n <= 0:
            raise ValueError("feature standards must be positive integer windows")
        out.update((max(1, n // 2), (n + 1) // 2, n, n * 2))
    if not out:
        raise ValueError("empty feature grid")
    return tuple(sorted(out))


def _smoothed(values, window, alpha):
    # Seed a recursive EMA/Wilder mean with the first complete arithmetic mean.
    first = values.first_valid_index()
    result = pd.Series(np.nan, index=values.index, dtype="float64")
    if first is None:
        return result
    start = values.index.get_loc(first)
    seed = start + window - 1
    if seed >= len(values):
        return result
    series = values.iloc[seed:].astype("float64").copy()
    series.iat[0] = values.iloc[start : seed + 1].mean(skipna=False)
    result.iloc[seed:] = series.ewm(alpha=alpha, adjust=False).mean().to_numpy()
    return result


def ema(bars, n):
    return _smoothed(bars.close, n, 2 / (n + 1))


def atr(bars, n):
    previous = bars.close.shift()
    terms = pd.concat([bars.high - bars.low, (bars.high - previous).abs(), (bars.low - previous).abs()], axis=1)
    return _smoothed(terms.max(axis=1), n, 1 / n)


def rsi(bars, n):
    change = bars.close.diff()
    gains = _smoothed(change.clip(lower=0), n, 1 / n)
    losses = _smoothed((-change).clip(lower=0), n, 1 / n)
    total = gains + losses
    return 100 * gains / total.where(total > 0)


def vwap(bars, n):
    size = bars.volume.rolling(n).sum()
    return bars.notional.rolling(n).sum() / size.where(size > 0)


def realized_volatility(bars, n):
    log_return = np.log(bars.close).diff()
    return np.sqrt(log_return.pow(2).rolling(n).sum().clip(lower=0))


def taker_buy_share(bars, n):
    size = bars.volume.rolling(n).sum()
    return bars.buy_volume.rolling(n).sum() / size.where(size > 0)


def turnover_burst_ratio(bars, n):
    baseline = bars.notional.shift().rolling(n).median()
    return bars.notional / baseline.where(baseline > 0)


REGISTRY = {
    "ema": Feature(ema, lambda n: n),
    "atr": Feature(atr, lambda n: n),
    "rsi": Feature(rsi, lambda n: n + 1),
    "vwap": Feature(vwap, lambda n: n),
    "realized_volatility": Feature(realized_volatility, lambda n: n + 1),
    "taker_buy_share": Feature(taker_buy_share, lambda n: n),
    "turnover_burst_ratio": Feature(turnover_burst_ratio, lambda n: n + 1),
}


def compute_features(bars, standards: Mapping, *, registry=None, score_start=None):
    """Every selected family and all its windows share the longest warm-up.

    Recursive values retain history back to the supplied stream's first bar.
    To match a continuous run across slots, replay that same history or carry
    the recursive state. A lookback specifies initialization, not finite memory.
    """
    if not standards:
        raise ValueError("at least one feature is required")
    registry = REGISTRY if registry is None else registry
    if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
        raise ValueError("timezone-aware bar index required")
    if not bars.index.is_monotonic_increasing or bars.index.has_duplicates:
        raise ValueError("feature inputs must be unique and time-ordered")
    columns = {}
    longest = 0
    for name, base in standards.items():
        feature = registry[name]
        for window in parameter_grid(base):
            lookback = feature.lookback(window)
            if not isinstance(lookback, Integral) or lookback < 1:
                raise ValueError("lookback must return a positive integer")
            values = feature.function(bars, window)
            if not isinstance(values, pd.Series) or not values.index.equals(bars.index):
                raise ValueError(f"{name} returned a misaligned series")
            columns[f"{name}_{window}"] = values
            longest = max(longest, lookback)
    warmup = np.arange(len(bars)) < longest - 1
    if score_start is not None:
        start = pd.Timestamp(score_start)
        if start.tzinfo is None:
            raise ValueError("score_start must be timezone aware")
        warmup |= bars.index < start
    return pd.DataFrame({**columns, "warmup": warmup}, index=bars.index)


class LeakageError(AssertionError):
    """The most recent future observations changed a historical feature value."""


def assert_prefix_invariant(bars, standards, cuts, *, registry=None, score_start=None):
    """Re-evaluate every registered output at each requested inclusive timestamp."""
    cuts = tuple(cuts)
    if not cuts:
        raise ValueError("at least one prefix cut is required")
    args = {"registry": registry, "score_start": score_start}
    full = compute_features(bars, standards, **args)
    for cut in cuts:
        prefix = bars.loc[:cut]
        if len(prefix) == 0 or len(prefix) == len(bars):
            raise ValueError("a prefix cut must leave observations on both sides")
        replay = compute_features(prefix, standards, **args)
        for name in full:
            if not replay[name].equals(full[name].iloc[:len(prefix)]):
                raise LeakageError(f"{name} changed when observations after {cut} were removed")
