"""Steps 09 mxo, 10 moisture, 11 output: csa's .mxo -> moisture for the 3 other cells -> JSON.

The output names the cells by geohash, as the packet does (step 01's mapping):
    {"t": "2026-11-17T14:30Z", "<geohash>": moisture, ...}    the 3 cells other than the live one

The .mxo holds the model's output as raw little-endian FP16, no header: 4 values in the order of
input_spec.json output.cells (nw, ne, sw, se), scaled. moisture = value * s + m with moisture's
pair; the live sensor's own cell is not predicted by the model and is dropped.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .steplog import StepError, iso, utc

DECIMALS = 2


# ---- 09 mxo ---------------------------------------------------------------------------------

@dataclass
class Mxo:
    values: np.ndarray            # (4,) float16, scaled
    cells: list
    t: int


def read_mxo(csa_run, spec):
    """09: the 4 FP16 values, in the output's cell order."""
    values = np.fromfile(csa_run.mxo, dtype="<f2")
    cells = spec["output"]["cells"]
    if values.size != len(cells):
        raise StepError(f"{csa_run.mxo.name} holds {values.size} values, expected {len(cells)}")
    if not np.isfinite(values).all():
        raise StepError(f"{csa_run.mxo.name} holds non-finite values: {values.tolist()}")
    return Mxo(values, cells, csa_run.t)


def mxo_summary(m):
    return ", ".join(f"{c} {float(v):.5g}" for c, v in zip(m.cells, m.values)) + " (scaled, FP16)"


def mxo_text(m):
    return "\n".join([f"# 09 mxo: {mxo_summary(m)}", "cell,scaled_fp16,hex"]
                     + [f"{c},{float(v)!r},{np.array(v, '<f2').tobytes().hex()}" for c, v in zip(m.cells, m.values)])


# ---- 10 moisture ----------------------------------------------------------------------------

@dataclass
class Moisture:
    cells: list                   # the 3 cells other than the live sensor
    values: dict                  # cell -> moisture (data's units, float64)
    scaled: dict                  # cell -> scaled value (all 4, for the log)
    live: str
    t: int


def to_moisture(mxo, spec, live):
    """10: un-scale with moisture's m and s; drop the live sensor's cell."""
    pair = spec["scaling"]["temporal"][spec["output"]["feature"]]
    m, s = float(pair["m"]), float(pair["s"])
    scaled = {c: float(v) for c, v in zip(mxo.cells, mxo.values)}
    cells = [c for c in mxo.cells if c != live]
    return Moisture(cells, {c: scaled[c] * s + m for c in cells}, scaled, live, mxo.t)


def moisture_summary(m):
    return ", ".join(f"{c} {m.values[c]:.{DECIMALS}f}" for c in m.cells) + f" (live sensor {m.live} dropped)"


def moisture_text(m):
    lines = [f"# 10 moisture: t = {utc(m.t)}; {moisture_summary(m)}", "cell,scaled,moisture,kept"]
    for c, v in m.scaled.items():
        lines.append(f"{c},{v!r},{repr(m.values[c]) if c in m.values else ''},{'yes' if c in m.values else 'no (live sensor)'}")
    return "\n".join(lines)


# ---- 11 output ------------------------------------------------------------------------------

@dataclass
class Output:
    path: Path
    content: dict
    t: int


def write_output(moisture, path, geohashes):
    """11: {"t": ..., "<geohash>": moisture, ...} for the 3 cells, to output/<name>.json;
    geohashes: cell -> the packet's geohash."""
    content = {"t": iso(moisture.t),
               **{geohashes[c]: round(moisture.values[c], DECIMALS) for c in moisture.cells}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content) + "\n")
    return Output(path, content, moisture.t)


def output_summary(o):
    return f"{o.path.name}: {json.dumps(o.content)}"


def output_text(o):
    return "\n".join([f"# 11 output: {o.path}", json.dumps(o.content)])
