"""Step 05 context: the (5, 14) context for t, in raw units.

Rows: nw, ne, sw, se, then the live sensor again (row 4). Columns, in input_spec.json's order:
    5 soil (the packet's locations, step 01) | 7 EO as of t (eo.csv, below) |
    dx, dy relative to the live sensor (grid positions from src/data/cells.json)
EO: src/data/pool.eo.csv, the EO pool, holds one row per image per geohash (geohash, timestamp,
<indices>). The packet's 4 geohashes (step 01 named their cells) are looked up there exactly; if
any has no row, the step is refused (no inference). Otherwise their rows become eo.csv, keyed by
the cell names (nw, ne, sw, se) instead of the geohashes, written to <work>/runs/<name>/eo.csv
(unless DRIPGRID_WRITE_EO = false: then kept in memory) and read from there.
EO as in training: per cell, the newest image taken at or before t,
if at most LOOKBACK_DAYS old:
    <index>_latest  its value;   <index>_delta  it minus the previous image (0 if none);
    age             (t - its acquisition time) / LOOKBACK_DAYS, shared by the indices.
No such image: <index>_latest and <index>_delta are NaN here (step 06 sets them to 0, scaled,
as training does) and age is 1.
"""

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .cells import is_geohash
from .steplog import StepError, utc

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
LOOKBACK_DAYS = 10
DAY_MS = 24 * 3600 * 1000
CELLS = ("nw", "ne", "sw", "se")                 # rows 0-3; row 4 = the live sensor
POOL_NAME = "pool.eo.csv"


def load_spec(path=DATA_DIR / "input_spec.json"):
    with open(path) as f:
        return json.load(f)


def load_pool(path=DATA_DIR / POOL_NAME):
    """The EO pool: (header, {geohash: [[timestamp, value, ...] as text, ...]}), ValueError if the
    file is wrong. Header: geohash, timestamp, then the index names. The rows are kept as text, so
    that eo.csv repeats them exactly."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or header[:2] != ["geohash", "timestamp"] or len(header) < 3:
            raise ValueError(f"{path}: the header must be geohash,timestamp,<index>,... (got {header})")
        pool = {}
        for line, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(header) or not is_geohash(row[0]):
                raise ValueError(f"{path}:{line}: expected a geohash and {len(header) - 1} values, got {row}")
            _parse_row(row[1:])                                # refuses a bad time or value now
            pool.setdefault(row[0], []).append(row[1:])
    return header, pool


def select_eo(header, pool, geohashes):
    """05: the cells' EO from the pool, as the rows of eo.csv: header cell, timestamp, <indices>
    and one row per image per cell, the cell's geohash replaced by its name (nw, ne, sw, se).
    geohashes: {cell: geohash} from the packet (step 01). StepError if a geohash has no EO."""
    missing = [f"{c} {geohashes[c]}" for c in CELLS if geohashes[c] not in pool]
    if missing:
        raise StepError(f"no EO data in {POOL_NAME} for {', '.join(missing)}; inference stopped")
    return ["cell"] + header[1:], [[c] + row for c in CELLS for row in pool[geohashes[c]]]


def write_eo(header, rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header] + rows)
    return path


def _parse_row(row):
    """[timestamp, value, ...] as text -> (ms, [float, ...])."""
    stamp, *values = row
    ms = int(datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp() * 1000)
    return ms, [float(v) for v in values]


def load_eo(path):
    """eo.csv -> {cell: (acquisition times ms int64 ascending, values (n, n_indices) float64)},
    index names."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        return index_eo(next(reader), reader)


def index_eo(header, rows):
    """eo.csv's header and rows (cell, timestamp, <indices>) -> as load_eo."""
    indices = header[2:]
    by_cell = {}
    for cell, *row in rows:
        by_cell.setdefault(cell, []).append(_parse_row(row))
    eo = {}
    for cell, items in by_cell.items():
        items.sort(key=lambda x: x[0])
        eo[cell] = (np.array([ms for ms, _ in items], dtype=np.int64),
                    np.array([v for _, v in items], dtype=np.float64))
    return eo, indices


@dataclass
class Context:
    t: int
    live: str
    columns: list                 # the 14 column names
    rows: list                    # nw, ne, sw, se, live sensor
    values: np.ndarray            # (5, 14) float64, raw units; NaN = no image (EO latest / delta)
    image: list                   # per row: acquisition time (ms) of the image used, or None


def eo_as_of(times, values, t):
    """(latest, delta, age, acquisition ms) for one cell at t, or (None, None, 1.0, None)."""
    k = np.searchsorted(times, t, side="right") - 1            # newest image at or before t
    if k < 0:
        return None, None, 1.0, None
    age = (t - int(times[k])) / (LOOKBACK_DAYS * DAY_MS)
    if age > 1.0:
        return None, None, 1.0, None
    delta = values[k] - values[k - 1] if k >= 1 else np.zeros(values.shape[1])
    return values[k], delta, age, int(times[k])


def pool_to_eo(pool, geohashes, eo_path=None):
    """05, first part: the 4 cells' EO from the pool (StepError if a geohash has none), written to
    eo_path and read back from it, or, with eo_path None, kept in memory. -> as load_eo."""
    header, rows = select_eo(*pool, geohashes)
    if eo_path is None:
        return index_eo(header, rows)
    return load_eo(write_eo(header, rows, eo_path))


def build_context(window, live, spec, soil, cells, eo, indices):
    """05: the context for window.t. soil: {cell: {property: value}} from the packet;
    cells: cells.json (the grid positions dx, dy); eo, indices: from pool_to_eo."""
    t = window.t
    columns = [c["name"] for c in spec["input"]["context_cols"]]
    missing = [c for c in CELLS if c not in soil] + [c for c in CELLS if c not in eo]
    if missing:
        raise StepError(f"no soil or EO for {', '.join(sorted(set(missing)))}")

    per_cell, image = {}, {}
    for cell in CELLS:
        latest, delta, age, when = eo_as_of(*eo[cell], t)
        row = []
        for col in columns:
            if col in ("dx", "dy"):
                row.append(float(cells[cell][col] - cells[live][col]))
            elif col == "age":
                row.append(age)
            elif col.endswith("_latest") or col.endswith("_delta"):
                index, kind = col.rsplit("_", 1)
                if index not in indices:
                    raise StepError(f"eo.csv has no {index} (needed for {col})")
                source = latest if kind == "latest" else delta
                row.append(np.nan if source is None else float(source[indices.index(index)]))
            elif col in soil[cell]:
                row.append(float(soil[cell][col]))
            else:
                raise StepError(f"context column {col} not in the packet's soil or the EO features")
        per_cell[cell], image[cell] = row, when

    rows = list(CELLS) + [live]
    values = np.array([per_cell[c] for c in CELLS] + [per_cell[live]], dtype=np.float64)
    values[4, [columns.index("dx"), columns.index("dy")]] = 0.0     # the live sensor relative to itself
    return Context(t, live, columns, rows, values, [image[c] for c in CELLS] + [image[live]])


def context_summary(c):
    imgs = ", ".join(f"{r} {utc(m) if m is not None else 'none'}" for r, m in zip(c.rows[:4], c.image[:4]))
    return f"t = {utc(c.t)}, live sensor {c.live}; EO image used: {imgs}"


def context_text(c):
    labels = c.rows[:4] + [f"live ({c.live})"]
    lines = [f"# 05 context (raw units): {context_summary(c)}",
             "# EO latest/delta NaN = no image within 10 days (0 after scaling, as in training)",
             "row," + ",".join(c.columns) + ",eo_image_utc"]
    for label, v, m in zip(labels, c.values, c.image):
        lines.append(f"{label}," + ",".join("NaN" if np.isnan(x) else repr(float(x)) for x in v)
                     + f",{utc(m) if m is not None else ''}")
    return "\n".join(lines)
