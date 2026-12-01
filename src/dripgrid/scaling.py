"""Steps 06 scaled and 07 input .bin: raw window + context -> the model's 1,510 values -> raw file.

Scaling with src/data/input_spec.json only (no scikit-learn):
    temporal column     (x - m) / s          m, s of that quantity
    context, "scale"    (x - m) / s          soil feature, <index>_latest
    context, "divide"   x / s                <index>_delta (a difference: m cancels)
    context, "raw"      x                    age, dx, dy
computed in float64, then cast to float32. EO latest / delta with no image (NaN from step 05)
become 0, as in training. Joined as the model expects: the 1,440 temporal values (step by step,
the 3 quantities within a step), then the 70 context values (row by row).
Step 07 writes them as FP16: model_single.unn is compiled with -ip FP16,
as Ubotica asks (the Myriad X computes in FP16; the input files must be FP16 too).
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .steplog import StepError, utc


# ---- 06 scaled ------------------------------------------------------------------------------

@dataclass
class Scaled:
    x: np.ndarray                 # (1510,) float32: the model's input
    labels: list                  # per value: (part, row, column)
    raw: np.ndarray               # (1510,) float64, the values before scaling (NaN = no EO image)
    t: int
    no_image: int                 # EO values set to 0 for lack of an image


def _pair(spec, group, feature):
    pair = spec["scaling"][group][feature]
    return float(pair["m"]), float(pair["s"])


def scale(window, context, spec):
    """06: both parts scaled with input_spec.json and joined into 1,510 float32 values."""
    inp = spec["input"]
    if list(window.values.shape) != inp["temporal_shape"] or list(context.values.shape) != inp["context_shape"]:
        raise StepError(f"shapes {window.values.shape} / {context.values.shape} don't match "
                        f"input_spec.json {inp['temporal_shape']} / {inp['context_shape']}")
    if [c["name"] for c in inp["context_cols"]] != context.columns:
        raise StepError("context columns don't match input_spec.json")

    tm, ts = zip(*(_pair(spec, "temporal", c) for c in inp["temporal_cols"]))
    temporal = (window.values - np.array(tm)) / np.array(ts)

    cm, cs = [], []
    for col in inp["context_cols"]:
        m, s = _pair(spec, col["group"], col["feature"]) if col["group"] else (0.0, 1.0)
        cm.append(m if col["rule"] == "scale" else 0.0)
        cs.append(s if col["rule"] in ("scale", "divide") else 1.0)
    no_image = np.isnan(context.values)
    ctx = (context.values - np.array(cm)) / np.array(cs)
    ctx[no_image] = 0.0

    x = np.concatenate([temporal.ravel(), ctx.ravel()]).astype(np.float32)
    if x.size != inp["n_values"] or not np.isfinite(x).all():
        raise StepError(f"scaled input has {x.size} values ({int((~np.isfinite(x)).sum())} not finite), "
                        f"expected {inp['n_values']} finite")
    labels = [("temporal", f"step {k} {utc(window.grid[k])}", c)
              for k in range(len(window.grid)) for c in inp["temporal_cols"]]
    labels += [("context", r, c) for r in context.rows[:4] + [f"live ({context.live})"] for c in context.columns]
    raw = np.concatenate([window.values.ravel(), context.values.ravel()])
    return Scaled(x, labels, raw, window.t, int(no_image.sum()))


def scaled_summary(s):
    return (f"{s.x.size} values (float32), min {s.x.min():.3f}, max {s.x.max():.3f}"
            + (f"; {s.no_image} EO values without an image set to 0" if s.no_image else ""))


def scaled_text(s):
    lines = [f"# 06 scaled: t = {utc(s.t)}; {scaled_summary(s)}",
             "# the model's input in file order: index 0-1439 temporal, 1440-1509 context",
             "index,part,row,column,raw,scaled"]
    for i, ((part, row, col), r, v) in enumerate(zip(s.labels, s.raw, s.x)):
        lines.append(f"{i},{part},{row},{col},{'NaN' if np.isnan(r) else repr(float(r))},{repr(float(v))}")
    return "\n".join(lines)


# ---- 07 input .bin --------------------------------------------------------------------------

FILE_DTYPE = "<f2"                       # FP16, little-endian: the .unn's input precision


@dataclass
class BinFile:
    path: Path
    size: int
    md5: str
    t: int
    max_rounding: float                  # largest |FP16 - float32| over the 1,510 values


def write_bin(scaled, path):
    """07: the input file for csa: FP16 little-endian, no header (3,020 bytes); read back and compared."""
    path = Path(path)
    x16 = scaled.x.astype(FILE_DTYPE)
    if not np.isfinite(x16).all():
        raise StepError(f"{int((~np.isfinite(x16)).sum())} scaled values don't fit in FP16")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = x16.tobytes()
    path.write_bytes(data)
    back = np.fromfile(path, dtype=FILE_DTYPE)
    if back.size != scaled.x.size or not np.array_equal(back, x16):
        raise StepError(f"{path.name}: read back differs from what was written")
    rounding = float(np.abs(x16.astype(np.float32) - scaled.x).max())
    return BinFile(path, path.stat().st_size, hashlib.md5(data).hexdigest(), scaled.t, rounding)


def bin_summary(b):
    return f"{b.path.name}, {b.size} bytes (FP16), md5 {b.md5}"


def bin_text(b):
    return "\n".join([f"# 07 input .bin: {bin_summary(b)}", f"path,{b.path}", f"bytes,{b.size}",
                      "format,float16 little-endian no header", f"md5,{b.md5}",
                      f"max_fp16_rounding,{b.max_rounding!r}"])
