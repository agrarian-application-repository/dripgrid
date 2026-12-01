"""Steps 01 raw and 02 cleaned: the readable packet -> the live sensor's readings as numbers.

The input is the readable packet (unpacked from frames by step 00, or a .json file as is), the
live sensor's 480 bins, newest first; cells are named only by geohash (cells.py):
    {"source": "<the live sensor's geohash>",
     "t0": <start of the newest 30-min bin, seconds since 1970 UTC, on :00 / :30>,
     "step": 1800,
     "moisture_soil_30": [480 values], "temperature_soil_30": [...], "ec_soil_30": [...],
     "locations": [{"geohash": "...", "sand_percent": ..., "clay_percent": ...,
                    "organic_matter": ..., "ec": ..., "elevation": ...}, ... 4 cells]}
Value i belongs to the bin starting at t0 - i * step; each is a number or null. Other keys (e.g. an
old `id` in a location) are ignored. Step 01 checks that the 4 geohashes form a 2x2 grid as the
sender does, names them nw, ne, sw, se by corner (cells.py), resolves `source` to the live cell
and takes each cell's soil from `locations`.

Cleaning follows training: numbers, zero values dropped;
null / NaN values are dropped too (training drops them when binning). Dropped values are gaps,
filled (at most 2 bins) or refused by step 04.
"""

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import cells as cells_mod
from .steplog import StepError, utc

QUANTITIES = (("moisture_soil_30", "moisture"),       # packet key, name; the model's order
              ("temperature_soil_30", "temperature"),
              ("ec_soil_30", "ec"))
STEP_SECONDS = 1800                                   # 30-min bins
N_BINS = 480                                          # the model's window: 10 days


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_number(x):
    return (isinstance(x, (int, float)) and not isinstance(x, bool)) or x is None


def _utc_s(s):
    """Seconds since the epoch -> 'YYYY-MM-DD HH:MM:SS' (UTC): the raw log keeps the seconds."""
    return datetime.fromtimestamp(int(s), timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


# ---- 01 raw ---------------------------------------------------------------------------------

@dataclass
class Raw:
    path: Path
    size: int
    source: str                                       # the live sensor's geohash
    live: str                                         # its cell (nw, ne, sw, se)
    times: np.ndarray                                 # (480,) int64 seconds, newest first: t0 - i * step
    values: dict                                      # packet key -> list of 480 numbers / None, as received
    soil: dict                                        # cell -> {soil property: value}, from locations
    geohashes: dict                                   # cell -> geohash, from locations
    grid: dict                                        # cell -> (row, col) of its geohash on the geohash grid


def read_raw(path, cells):
    """01: read the readable packet, check its structure, resolve its geohashes to cells."""
    path = Path(path)
    if not path.is_file():
        raise StepError(f"payload {path} not found")
    try:
        with open(path) as f:
            packet = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise StepError(f"payload is not valid JSON: {e}")
    if not isinstance(packet, dict):
        raise StepError("payload is not a JSON object")
    if "data" in packet and "t0" not in packet:
        raise StepError('payload is in the old {"data": {"reports": ...}} form; this container '
                        "reads the readable packet (source, t0, step, 480 bins per metric, locations)")

    source = packet.get("source")
    if not isinstance(source, str) or not source:
        raise StepError("payload has no source")
    t0, step = packet.get("t0"), packet.get("step")
    if not _is_int(t0) or t0 <= 0:
        raise StepError(f"t0 is not a time in seconds: {t0!r}")
    if step != STEP_SECONDS or not _is_int(step):
        raise StepError(f"step must be {STEP_SECONDS}, got {step!r}")
    if t0 % STEP_SECONDS:
        raise StepError(f"t0 {t0} ({_utc_s(t0)}) is not the start of a 30-min bin (:00 / :30 UTC)")
    values = {}
    for key, _ in QUANTITIES:
        v = packet.get(key)
        if not isinstance(v, list):
            raise StepError(f"payload has no list {key}")
        if len(v) != N_BINS:
            raise StepError(f"{key} has {len(v)} values, expected {N_BINS}")
        bad = [i for i, x in enumerate(v) if not _is_number(x)]
        if bad:
            raise StepError(f"{key}[{bad[0]}] is not a number: {v[bad[0]]!r}")
        values[key] = v
    try:
        r = cells_mod.resolve(source, packet.get("locations"), cells)
    except ValueError as e:
        raise StepError(str(e))

    times = t0 - STEP_SECONDS * np.arange(N_BINS, dtype=np.int64)
    return Raw(path, path.stat().st_size, source, r.live, times, values, r.soil, r.geohashes, r.grid)


def raw_summary(raw):
    return (f"source {raw.source} = {raw.live}, {len(raw.times)} bins, {_utc_s(raw.times[-1])} -> "
            f"{_utc_s(raw.times[0])} UTC; 2x2 grid: "
            + ", ".join(f"{c} {raw.geohashes[c]}" for c in raw.geohashes))


def raw_text(raw):
    lines = [f"# 01 raw: {raw.path.name}, {raw.size} bytes", f"# {raw_summary(raw)}",
             "# locations, named by their corner of the 2x2 grid (row, col: the geohash's cell on the"
             " geohash grid of its precision, from the south-west); soil from the packet:",
             "# cell,geohash,row_offset,col_offset," + ",".join(cells_mod.SOIL_PROPERTIES)]
    r0 = min(r for r, _ in raw.grid.values())
    c0 = min(c for _, c in raw.grid.values())
    lines += [f"# {c},{raw.geohashes[c]},{raw.grid[c][0] - r0},{raw.grid[c][1] - c0},"
              + ",".join(repr(v) for v in s.values()) for c, s in raw.soil.items()]
    lines += ["# newest first, as received; time = t0 - i * step",
              "index,time_s,utc," + ",".join(name for _, name in QUANTITIES)]
    for i, s in enumerate(raw.times):
        lines.append(f"{i},{s},{_utc_s(s)}," + ",".join(
            "null" if raw.values[key][i] is None else repr(raw.values[key][i]) for key, _ in QUANTITIES))
    return "\n".join(lines)


# ---- 02 cleaned -----------------------------------------------------------------------------

@dataclass
class Cleaned:
    live: str
    t: int                                           # the packet's newest bin t0 (ms): the window ends there
    series: dict                                     # name -> (timestamps ms int64, values float64), by time
    dropped: dict = field(default_factory=dict)      # name -> {"zero": n, "not a number": n}


def clean(raw):
    """02: zero and null / NaN values dropped (they become gaps); oldest first."""
    live = raw.live
    order = np.argsort(raw.times, kind="stable")                 # oldest first
    series, dropped = {}, {}
    for key, name in QUANTITIES:
        ts, values = [], []
        counts = {"zero": 0, "not a number": 0}
        for i in order:
            x = raw.values[key][i]
            v = math.nan if x is None else float(x)
            if math.isnan(v) or math.isinf(v):
                counts["not a number"] += 1
            elif v == 0:
                counts["zero"] += 1
            else:
                ts.append(int(raw.times[i]) * 1000)
                values.append(v)
        if not ts:
            raise StepError(f"no {name} readings in the payload")
        series[name] = (np.array(ts, dtype=np.int64), np.array(values, dtype=np.float64))
        dropped[name] = counts
    return Cleaned(live, int(raw.times[0]) * 1000, series, dropped)


def cleaned_summary(c):
    parts = []
    for name, (ts, _) in c.series.items():
        gone = ", ".join(f"{k} {n}" for k, n in c.dropped[name].items() if n)
        parts.append(f"{name} {len(ts)}" + (f" (dropped: {gone})" if gone else ""))
    return "; ".join(parts)


def cleaned_text(c):
    lines = [f"# 02 cleaned: live sensor {c.live}", f"# {cleaned_summary(c)}",
             "quantity,timestamp_ms,utc,value"]
    for name, (ts, values) in c.series.items():
        lines += [f"{name},{t},{utc(t)},{float(v)!r}" for t, v in zip(ts, values)]
    return "\n".join(lines)
