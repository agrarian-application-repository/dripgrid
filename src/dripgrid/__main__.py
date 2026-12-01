"""python -m dripgrid [--watch] [payload]   (app/run.sh runs it; settings: DRIPGRID_* variables, config.py)

    (none)      process the newest payload in nbiot_input/ once, then exit: a JSON file, or a
                complete message of frame files (frames.py); told apart by content, whatever the
                file names; an incomplete message is not a payload
    <payload>   process that file once (a path, or a name in nbiot_input/, ".json" optional; a
                frame file stands for its whole message, which must be complete), or the complete
                message with that id in nbiot_input/ (e.g. T981)
    --watch     stay up: process the newest once, then each new payload as it lands (watch.py)

Exit codes: 0 done, 1 the payload was refused (or nbiot_input/ holds no payload), 2 internal or
setup failure (settings, folders, csa) or a usage error.
"""

import argparse
import json
import sys
from pathlib import Path

from . import config, frames, pipeline, watch


def find_payload(arg, cfg):
    """A JSON payload's path, a complete frames.Message, or a str: why there is nothing to run.
    A frame file stands for its message, in its own folder."""
    message = frames.find(cfg.nbiot_input, arg)
    if message is not None and not Path(arg).exists():
        return message
    path = Path(arg)
    if not path.exists():
        for candidate in (cfg.nbiot_input / arg, cfg.nbiot_input / f"{arg}.json"):
            if candidate.exists():
                path = candidate
                break
        else:
            return cfg.nbiot_input / (arg if arg.endswith(".json") else f"{arg}.json")   # step 01 reports it
    path = path.resolve()
    found = frames.classify(path)
    if found and found[0] == "frame":
        msg_id = frames.parse_frame(found[1])[0]
        message = frames.find(path.parent, msg_id)
        if message is None:
            m = next(m for (fid, _), m in frames.scan(path.parent)[0].items() if fid == msg_id)
            return (f"{path.name} is a frame of message {msg_id}, which is not complete: "
                    f"{len(m.files)} of {m.total}, missing {', '.join(map(str, m.missing))}")
        return message
    return path


def setup_failed(error, payload_arg):
    """stderr; plus the payload's error output when both its name and the output folder are known."""
    print(f"{pipeline.now()}  setup failed: {error}", file=sys.stderr, flush=True)
    if payload_arg and error.output is not None:
        name = Path(payload_arg).name.removesuffix(".json")
        content = {"status": "error", "step": "setup", "reason": str(error)}
        try:
            (error.output / f"{name}.json").write_text(json.dumps(content) + "\n")
        except OSError as e:
            print(f"error output not written: {e}", file=sys.stderr)
    return 2


def main():
    parser = argparse.ArgumentParser(prog="run.sh", description="DripGrid: soil moisture of the 3 other "
                                     "cells from one sensor's payload. Settings: DRIPGRID_* variables.")
    parser.add_argument("--watch", action="store_true",
                        help="stay up: the newest payload once, then each new one as it lands")
    parser.add_argument("payload", nargs="?",
                        help="process this payload once (path, or name in nbiot_input/); default: the newest")
    args = parser.parse_args()
    if args.watch and args.payload:
        parser.error("--watch takes no payload")

    try:
        cfg = config.load()
        config.check(cfg)
    except config.SetupError as e:
        return setup_failed(e, args.payload)

    if args.watch:
        return watch.watch(cfg)
    if args.payload:
        path = find_payload(args.payload, cfg)
        if isinstance(path, str):
            print(f"{pipeline.now()}  {path}; nothing run, nothing deleted", file=sys.stderr, flush=True)
            return 1
    else:
        path = watch.newest(cfg.nbiot_input)
        if path is None:
            _, incomplete, _, _ = watch.candidates(cfg.nbiot_input)
            waiting = "".join(f"; frames {m.id}: {len(m.files)} of {m.total}, missing "
                              f"{', '.join(map(str, m.missing))}" for m in incomplete.values())
            print(f"{pipeline.now()}  no payload (JSON or complete frame message) in "
                  f"{cfg.nbiot_input}{waiting}", file=sys.stderr, flush=True)
            return 1
    code = pipeline.run(cfg, path).code
    if isinstance(path, frames.Message):
        pipeline.reject_superseded(cfg, path)
    return code


if __name__ == "__main__":
    sys.exit(main())
