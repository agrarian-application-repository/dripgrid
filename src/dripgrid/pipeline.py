"""One cycle for one payload: the steps in order; a refused step -> the error output.

The payload is a JSON file (name = its file stem), or a complete message of frame files
(frames.py; name = the message id): step 00 frames then rebuilds it into the JSON payload, written
to <work>/frames/<id>.json, and the run goes on at step 01 as for a JSON file. The frame files
are consumed together, like a JSON payload, and the rebuilt file with them.

Under /ubotica it writes only output/<name>.json and deletes the consumed payload (below). Everything else is ours, in <work> = app/work/: csa's folder <work>/csa/
(csa.py), the cells' EO <work>/runs/<name>/eo.csv (step 05; not with write_eo = false) and, with
log_steps = true, the debug logs <work>/runs/<name>/logs/ (the run's folder rebuilt on a rerun).
Exit codes: 0 done, 1 a step refused the input, 2 internal error (setup included); the error
output is written in both failure cases.
Consumed payloads are deleted: after exit 0 or 1 (the run wrote its output), a payload in
nbiot_input/ is removed. After exit 2 it stays, so a fixed container can retry it; a payload given
as a path outside nbiot_input/ is never deleted. A failed delete is reported on stderr and doesn't
change the exit code. Each run prints one line on stdout (docker logs):
    <UTC time>  <name>  ok  <output JSON>  <seconds>s
    <UTC time>  <name>  error  <NN> <step>: <reason>  <seconds>s
"""

import json
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone

from . import cells, context, csa, frames, output, payload, scaling, window
from .steplog import StepError, StepLog, Timer

def load_app_data():
    """The app's own data (src/data/): input_spec.json, cells.json, pool.eo.csv."""
    return {"spec": context.load_spec(), "cells": cells.load_cells(), "eo_pool": context.load_pool()}


def make_context(cfg, data, name, results, w):
    """05: eo.csv from the EO pool for the packet's geohashes, then the context."""
    raw = results["raw"]
    eo_path = cfg.work / "runs" / name / "eo.csv" if cfg.write_eo else None
    eo, indices = context.pool_to_eo(data["eo_pool"], raw.geohashes, eo_path)
    return context.build_context(w, raw.live, data["spec"], raw.soil, data["cells"], eo, indices)


def write_input(scaled, f, name):
    """07: csa's folders emptied, the .unn copied in, then the .bin written to inputImages/."""
    csa.prepare(f)
    return scaling.write_bin(scaled, f.inputs / f"{name}.bin")


def steps(cfg, data, name, results):
    """(number, name, function of the previous step's result, summary, log text), in order.
    `results` holds every earlier step's result by name, for steps that need more than the last."""
    f = csa.folders(cfg.csa_config, cfg.work)
    return [
        (1, "raw", lambda source: payload.read_raw(getattr(source, "payload_path", source), data["cells"]),
         payload.raw_summary, payload.raw_text),
        (2, "cleaned", payload.clean,
         payload.cleaned_summary, payload.cleaned_text),
        (3, "binned", window.bin_readings, window.binned_summary, window.binned_text),
        (4, "window", window.make_window, window.window_summary, window.window_text),
        (5, "context", lambda w: make_context(cfg, data, name, results, w), context.context_summary, context.context_text),
        (6, "scaled", lambda c: scaling.scale(results["window"], c, data["spec"]),
         scaling.scaled_summary, scaling.scaled_text),
        (7, "input_bin", lambda s: write_input(s, f, name),
         scaling.bin_summary, scaling.bin_text),
        (8, "csa", lambda b: csa.run_csa(b, f, cfg.csa), csa.csa_summary, csa.csa_text),
        (9, "mxo", lambda r: output.read_mxo(r, data["spec"]), output.mxo_summary, output.mxo_text),
        (10, "moisture", lambda m: output.to_moisture(m, data["spec"], results["raw"].live),
         output.moisture_summary, output.moisture_text),
        (11, "output", lambda m: output.write_output(m, cfg.output / f"{name}.json", results["raw"].geohashes),
         output.output_summary, output.output_text),
    ]


def write_output(cfg, name, content):
    cfg.output.mkdir(parents=True, exist_ok=True)
    path = cfg.output / f"{name}.json"
    path.write_text(json.dumps(content) + "\n")
    return path


def open_log(cfg, name, payload_path):
    """The debug logs <work>/runs/<name>/logs/ (an earlier run's folder replaced), or none."""
    if not cfg.log_steps:
        return StepLog()
    run_dir = cfg.work / "runs" / name
    replaced = run_dir.exists()
    if replaced:
        shutil.rmtree(run_dir)
    log = StepLog(run_dir / "logs")
    log.note(f"start: payload {payload_path}"
             + (" (replaced an earlier run of this payload)" if replaced else ""))
    return log


def consume(cfg, source, log):
    """Delete the payload once its output is written, if it sits in nbiot_input/. A frame message:
    all its frame files together (those in nbiot_input/), and the payload rebuilt from them."""
    if isinstance(source, frames.Message):
        name = source.id
        paths = [p for p in source.paths if p.resolve().parent == cfg.nbiot_input.resolve()]
        rebuilt = cfg.work / "frames" / f"{source.id}.json"
        paths += [rebuilt] if rebuilt.exists() else []
    else:
        name = source.stem
        paths = [source] if source.resolve().parent == cfg.nbiot_input.resolve() else []
    for path in paths:
        try:
            path.unlink(missing_ok=True)
            log.note(f"payload deleted: {path}")
        except OSError as e:
            log.note(f"payload NOT deleted: {path}: {e}")
            print(f"{now()}  {name}  payload not deleted: {path}: {e}", file=sys.stderr, flush=True)


def reject_superseded(cfg, newer):
    """After a run of the complete message `newer`: every incomplete message in nbiot_input/ whose
    frame files all came before `newer`'s last one is given up (its missing frames are taken as
    lost): its files are moved to nbiot_input/rejected/ (a name already there gets a numbered
    suffix), it gets the error output {"status": "error", "step": "frames", ...} and one line on
    stdout. A frame of it arriving later starts a new incomplete message, given up the same way."""
    if any(p.resolve().parent != cfg.nbiot_input.resolve() for p in newer.paths):
        return                                    # a message run from another folder
    rejected = cfg.nbiot_input / "rejected"
    messages = frames.scan(cfg.nbiot_input)[0]
    for m in messages.values():
        if m.complete or m.id == newer.id or m.mtime_ns > newer.mtime_ns:
            continue
        reason = (f"frame(s) {', '.join(map(str, m.missing))} of {m.total} never arrived; "
                  f"superseded by {newer.id}")
        moved = 0
        for path in m.paths:
            try:
                rejected.mkdir(exist_ok=True)
                target, k = rejected / path.name, 1
                while target.exists():
                    target, k = rejected / f"{path.name}.{k}", k + 1
                path.rename(target)
                moved += 1
            except OSError as e:
                print(f"{now()}  {m.id}  frame file not moved to rejected/: {path}: {e}",
                      file=sys.stderr, flush=True)
        try:
            write_output(cfg, m.id, {"status": "error", "step": "frames", "reason": reason})
        except OSError as e:
            print(f"{now()}  {m.id}  error output not written: {e}", file=sys.stderr, flush=True)
        report(m.id, "error", f"00 frames: {reason}; {moved} file(s) moved to {rejected}", 0)


@dataclass(frozen=True)
class Result:
    code: int                     # 0 done, 1 refused, 2 internal (setup included)
    step: str                     # the failing step's name ("setup" before step 01); "" when done


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def report(name, status, detail, seconds):
    """The run's one line on stdout."""
    print(f"{now()}  {name}  {status}  {detail}  {seconds:.1f}s", flush=True)


def run(cfg, source):
    """One run on `source`: a JSON payload's path, or a complete frames.Message (step 00 first)."""
    is_message = isinstance(source, frames.Message)
    name = source.id if is_message else source.stem
    payload_path = source                                         # what the run consumes
    start = time.perf_counter()
    log = StepLog()                                               # no logging until open_log succeeds
    result, number, step_name = source, 0, "setup"
    try:
        log = open_log(cfg, name, source)
        data, results = load_app_data(), {}
        run_steps = steps(cfg, data, name, results)
        if is_message:
            run_steps.insert(0, (0, "frames", lambda m: frames.rebuild(m, cfg.work / "frames"),
                                 frames.rebuilt_summary, frames.rebuilt_text))
        for number, step_name, function, summary, text in run_steps:
            with Timer() as timer:
                result = function(result)
            results[step_name] = result
            log.step(number, step_name, text(result))
            log.note(f"{number:02d} {step_name:9s} ok      {timer.seconds * 1000:7.1f} ms  {summary(result)}")
    except StepError as e:
        log.note(f"{number:02d} {step_name:9s} FAILED  {e}")
        out = write_output(cfg, name, {"status": "error", "step": step_name, "reason": str(e)})
        log.note(f"error output: {out}")
        consume(cfg, payload_path, log)
        report(name, "error", f"{number:02d} {step_name}: {e}", time.perf_counter() - start)
        return Result(1, step_name)
    except Exception as e:                                        # a bug, not a bad payload
        log.note(f"{number:02d} {step_name:9s} INTERNAL ERROR\n{traceback.format_exc()}")
        reason = f"internal error: {type(e).__name__}: {e}"
        try:
            write_output(cfg, name, {"status": "error", "step": step_name, "reason": reason})
        except OSError as write_error:
            reason += f" (error output not written: {write_error})"
        report(name, "error", f"{number:02d} {step_name}: {reason}", time.perf_counter() - start)
        traceback.print_exc(file=sys.stderr)
        return Result(2, step_name)

    log.note(f"done: {result.path}")
    consume(cfg, payload_path, log)
    report(name, "ok", json.dumps(result.content), time.perf_counter() - start)
    return Result(0, "")
