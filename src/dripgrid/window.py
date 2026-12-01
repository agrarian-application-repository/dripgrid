"""Steps 03 binned and 04 window: readings -> 30-min bins -> the model's 480-bin window ending at t.

Same rules as training:
- bins are 30 min, labelled by their start (pandas resample("30min"): floor to :00 / :30 UTC);
  readings sharing a bin are averaged, per quantity; the 3 quantities are joined by bin;
- gaps of up to MAX_GAP_FILL bins are filled by linear interpolation between the readings on both
  sides (as in training: pandas interpolate(limit=2, limit_area="inside")); a longer gap
  means no prediction.
The readable packet is already on the 30-min grid (one value per bin, bin i = t0 - i * 30 min), so
binning places each value in its own bin. t = the packet's t0, the newest bin, even when it holds
no usable value (then step 04 refuses the window). Training's trim of the newest bin is not copied.
"""

from dataclasses import dataclass

import numpy as np

from .payload import QUANTITIES
from .steplog import StepError, utc

BIN_MS = 30 * 60 * 1000          # 30 min
SEQ_LEN = 480                    # the model's window: 480 bins = 10 days, the last one is t
MAX_GAP_FILL = 2                 # bins (1 h)
NAMES = [name for _, name in QUANTITIES]


# ---- 03 binned ------------------------------------------------------------------------------

@dataclass
class Binned:
    bins: np.ndarray              # (n,) int64, bin start in ms, ascending
    values: np.ndarray            # (n, 3) float64, mean per bin; NaN = no reading of that quantity
    counts: np.ndarray            # (n, 3) int, readings per bin
    t: int                        # the newest bin (ms): the packet's t0


def bin_readings(cleaned):
    """03: 30-min bins (floor), mean per bin per quantity, joined by bin; t = the packet's t0."""
    floored = {name: ts - ts % BIN_MS for name, (ts, _) in cleaned.series.items()}
    bins = np.unique(np.concatenate(list(floored.values())))
    values = np.full((len(bins), len(NAMES)), np.nan)
    counts = np.zeros((len(bins), len(NAMES)), dtype=int)
    for j, name in enumerate(NAMES):
        idx = np.searchsorted(bins, floored[name])
        n = np.bincount(idx, minlength=len(bins))
        total = np.zeros(len(bins))
        np.add.at(total, idx, cleaned.series[name][1])
        values[n > 0, j] = total[n > 0] / n[n > 0]
        counts[:, j] = n
    return Binned(bins, values, counts, cleaned.t)


def binned_summary(b):
    return (f"{len(b.bins)} bins {utc(b.bins[0])} -> {utc(b.bins[-1])}, t = {utc(b.t)}; "
            f"bins without a reading: " + ", ".join(f"{name} {int(np.isnan(b.values[:, j]).sum())}"
                                                  for j, name in enumerate(NAMES)))


def binned_text(b):
    lines = [f"# 03 binned: {binned_summary(b)}",
             "bin_utc," + ",".join(NAMES) + "," + ",".join(f"n_{name}" for name in NAMES)]
    for start, v, n in zip(b.bins, b.values, b.counts):
        lines.append(f"{utc(start)}," + ",".join("" if np.isnan(x) else repr(float(x)) for x in v)
                     + "," + ",".join(str(int(k)) for k in n))
    return "\n".join(lines)


# ---- 04 window ------------------------------------------------------------------------------

@dataclass
class Window:
    grid: np.ndarray              # (480,) int64, bin starts in ms; grid[-1] = t
    values: np.ndarray            # (480, 3) float64, gaps filled
    filled: np.ndarray            # (480, 3) bool, True where the value was filled
    t: int
    older_bins: int               # payload bins before the window (ignored)


def make_window(binned):
    """04: the 480 bins ending at t, short gaps filled; refuses a window that can't be completed."""
    t = binned.t
    grid = t - BIN_MS * np.arange(SEQ_LEN - 1, -1, -1, dtype=np.int64)
    values = np.full((SEQ_LEN, len(NAMES)), np.nan)
    inside = binned.bins >= grid[0]
    values[np.searchsorted(grid, binned.bins[inside])] = binned.values[inside]

    for row, which in ((-1, f"bin t ({utc(t)})"), (0, f"the window's first bin ({utc(grid[0])})")):
        missing = [name for j, name in enumerate(NAMES) if np.isnan(values[row, j])]
        if missing:
            raise StepError(f"no {', '.join(missing)} reading in {which}")

    filled = np.isnan(values)
    for j, name in enumerate(NAMES):
        gap = np.flatnonzero(filled[:, j])
        if len(gap) == 0:
            continue
        runs = np.split(gap, np.flatnonzero(np.diff(gap) > 1) + 1)
        longest = max(runs, key=len)
        if len(longest) > MAX_GAP_FILL:
            raise StepError(f"gap of {len(longest)} bins ({len(longest) / 2:g} h) in {name}, "
                            f"{utc(grid[longest[0]])} -> {utc(grid[longest[-1]])}; at most "
                            f"{MAX_GAP_FILL} bins can be filled")
        have = ~filled[:, j]
        values[gap, j] = np.interp(gap, np.flatnonzero(have), values[have, j])
    return Window(grid, values, filled, t, int((~inside).sum()))


def window_summary(w):
    return (f"t = {utc(w.t)}, from {utc(w.grid[0])}; filled: "
            + ", ".join(f"{name} {int(w.filled[:, j].sum())}" for j, name in enumerate(NAMES))
            + (f"; {w.older_bins} older payload bins ignored" if w.older_bins else ""))


def window_text(w):
    lines = [f"# 04 window: {window_summary(w)}",
             "step,bin_utc," + ",".join(NAMES) + ",filled"]
    for k, (start, v, f) in enumerate(zip(w.grid, w.values, w.filled)):
        lines.append(f"{k},{utc(start)}," + ",".join(repr(float(x)) for x in v) + ","
                     + "+".join(name for name, is_filled in zip(NAMES, f) if is_filled))
    return "\n".join(lines)
