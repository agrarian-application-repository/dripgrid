"""The model's 4 cells, found and named from the packet's geohashes (no geohash is stored).

src/data/cells.json holds the model's 2x2 grid: each cell's position, as in training
(`relative_dx`, `relative_dy` of the raw data's locations), x east, y north:

    {"nw": {"dx": 0, "dy": 0}, "ne": {"dx": 1, "dy": 0},
     "sw": {"dx": 0, "dy": -1}, "se": {"dx": 1, "dy": -1}}

The packet names its 4 locations only by geohash, and `source`, the live sensor, is one of them.
Step 01 (resolve) checks that they form a 2x2 grid **exactly as the sender does** before sending
(the sender's 2x2 grid check), so whatever the
sender sends passes here and nothing else does:
- exactly 4, each a valid geohash (1 to 12 characters of the geohash alphabet), all of the same
  precision and different;
- on the geohash grid of that precision (each geohash's row and column number, counted from the
  south-west corner of the world): a north pair above a south pair, and a west pair left of an
  east pair, each pair at most one geohash cell out of line;
- exactly one location at each corner.
The corner names them: north and west = nw, and so on. The cells need not be adjacent geohash
cells (the plot's cells are about 2 geohash cells apart at precision 9).

The names (nw, ne, sw, se) stay inside the app: the EO pool (pool.eo.csv) is keyed by geohash, and
step 05 turns the packet's 4 geohashes' rows into eo.csv keyed by these names (a geohash without EO
in the pool refuses the packet), the model's rows and outputs come in that order,
and dx, dy are the positions above, made relative to the live sensor by step 05.
"""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CELLS = ("nw", "ne", "sw", "se")                 # the model's order
SOIL_PROPERTIES = ("sand_percent", "clay_percent", "organic_matter", "ec", "elevation")
BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"       # geohash alphabet
GEOHASH_RE = re.compile(r"[0-9b-hjkmnp-z]{1,12}")  # as the sender's GEOHASH_RE


def load_cells(path=DATA_DIR / "cells.json"):
    """{cell: {"dx", "dy"}} for the 4 cells; ValueError if the file is wrong."""
    with open(path) as f:
        cells = json.load(f)
    if not isinstance(cells, dict) or sorted(cells) != sorted(CELLS):
        raise ValueError(f"{path}: must hold exactly the cells {', '.join(CELLS)}")
    for name, cell in cells.items():
        if not (isinstance(cell, dict) and all(_is_number(cell.get(k)) for k in ("dx", "dy"))):
            raise ValueError(f"{path}: {name} needs numbers dx and dy")
    positions = sorted((cells[c]["dx"], cells[c]["dy"]) for c in CELLS)
    xs, ys = sorted({p[0] for p in positions}), sorted({p[1] for p in positions})
    if not (len(xs) == 2 and len(ys) == 2 and xs[1] - xs[0] == 1 and ys[1] - ys[0] == 1
            and positions == sorted((x, y) for x in xs for y in ys)):
        raise ValueError(f"{path}: the positions are not a 2x2 grid of unit spacing")
    return {name: cells[name] for name in CELLS}


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_geohash(text):
    return isinstance(text, str) and GEOHASH_RE.fullmatch(text) is not None


def geohash_cell(geohash):
    """(row, col) of a geohash on the geohash grid of its precision, counted from the south-west
    corner of the world (latitude bits -> row, longitude bits -> col); the sender's geohashCell."""
    row = col = 0
    even = True
    for ch in geohash:
        value = BASE32.index(ch)
        for bit in range(4, -1, -1):
            b = (value >> bit) & 1
            if even:
                col = (col << 1) | b
            else:
                row = (row << 1) | b
            even = not even
    return row, col


def _sides(items, key):
    """The 4 items split into a low pair and a high pair along `key` (row or col), or None when
    the pairs overlap or a pair is more than one geohash cell out of line (the sender's sides())."""
    ordered = sorted(items, key=lambda it: it[key])              # stable, as JS sort
    low, high = ordered[:2], ordered[2:]
    if high[0][key] > low[1][key] and low[1][key] - low[0][key] <= 1 and high[1][key] - high[0][key] <= 1:
        return {it["index"] for it in low}, {it["index"] for it in high}
    return None


def check_grid(geohashes):
    """{cell: index into geohashes} when the 4 (valid, same precision, distinct) geohashes form a
    2x2 grid, else ValueError saying what is wrong, worded as the sender's warning."""
    items = [{"index": i, "geohash": g, **dict(zip(("row", "col"), geohash_cell(g)))}
             for i, g in enumerate(geohashes)]
    listing = ", ".join(geohashes)
    rows = _sides(items, "row")                                  # (south, north)
    if rows is None:
        raise ValueError(f"the locations' geohashes do not form a 2x2 grid: they are not two "
                         f"rows, north and south ({listing})")
    cols = _sides(items, "col")                                  # (west, east)
    if cols is None:
        raise ValueError(f"the locations' geohashes do not form a 2x2 grid: they are not two "
                         f"columns, west and east ({listing})")
    south, north = rows
    west, east = cols
    corners = {"nw": north & west, "ne": north & east, "sw": south & west, "se": south & east}
    if any(len(v) != 1 for v in corners.values()):
        raise ValueError(f"the locations' geohashes do not form a 2x2 grid: they are not one "
                         f"location per corner ({listing})")
    return {c: next(iter(corners[c])) for c in CELLS}


@dataclass
class Resolved:
    live: str                     # the live sensor's cell
    soil: dict                    # cell -> {soil property: value}
    geohashes: dict               # cell -> its geohash, as in the packet
    grid: dict                    # cell -> (row, col) of its geohash on the geohash grid


def resolve(source, locations, cells):
    """The packet's `source` and `locations` -> Resolved, or ValueError naming the problem:
    not exactly 4 locations; a geohash null / missing or not a valid geohash; the 4 not of the
    same precision; two equal; not a 2x2 grid (see the module docstring); `source` not one of
    them; a soil value that is not a number."""
    if not isinstance(locations, list):
        raise ValueError("the packet has no list locations")
    if len(locations) != 4:
        raise ValueError(f"locations has {len(locations)} entries, a 2x2 grid needs 4")
    geohashes = []
    for i, loc in enumerate(locations):
        if not isinstance(loc, dict):
            raise ValueError(f"locations[{i}] is not an object")
        geohash = loc.get("geohash")
        if geohash is None:
            raise ValueError(f"locations[{i}] has no geohash")
        if not is_geohash(geohash):
            raise ValueError(f"locations[{i}]: {geohash!r} is not a valid geohash (1 to 12 of {BASE32})")
        bad = [p for p in SOIL_PROPERTIES if not _is_number(loc.get(p))]
        if bad:
            raise ValueError(f"locations[{i}] ({geohash}): "
                             + ", ".join(f"{p} is not a number ({loc.get(p)!r})" for p in bad))
        geohashes.append(geohash)
    lengths = sorted({len(g) for g in geohashes})
    if len(lengths) != 1:
        raise ValueError(f"the geohashes are of different precisions ({', '.join(map(str, lengths))} "
                         f"characters): {', '.join(geohashes)}")
    if len(set(geohashes)) != 4:
        twice = sorted({g for g in geohashes if geohashes.count(g) > 1})
        raise ValueError(f"two locations have the same geohash ({', '.join(twice)})")
    by_cell = check_grid(geohashes)
    if source not in geohashes:
        raise ValueError(f"source {source!r} is not one of the locations' geohashes "
                         f"({', '.join(geohashes)})")

    source_index = geohashes.index(source)
    return Resolved(
        live=next(c for c, i in by_cell.items() if i == source_index),
        soil={c: {p: float(locations[i][p]) for p in SOIL_PROPERTIES} for c, i in by_cell.items()},
        geohashes={c: geohashes[i] for c, i in by_cell.items()},
        grid={c: geohash_cell(geohashes[i]) for c, i in by_cell.items()},
    )
