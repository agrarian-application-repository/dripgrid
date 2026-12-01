"""Picking payloads in nbiot_input/: the newest one (one-shot), or each new one as it lands (--watch).

Files are told apart by their content only, whatever their names (frames.classify): a JSON
payload starts with "{"; a frame file holds exactly one frame. A payload is a JSON file, or a
complete message of frame files: a message counts only once all its frames are there; until then
it waits, and its frame files are left alone. Its modification time is its newest frame file's.
Hidden and temporary files (.x, *.tmp, *.part) are skipped.

Watch mode:
1. On startup, the newest existing payload is processed once (the one-shot rule); every other
   payload already there is left alone.
2. Every POLL_S seconds nbiot_input/ is listed. A payload not seen since startup is new: a JSON
   file by (name, modification time), so a file rewritten under the same name counts as new; a
   message by (id, number of frames).
3. A new payload is processed once it is the same at two polls in a row (Ubotica's side may still
   be writing it): a JSON file's size; a message's files, their modification times and sizes.
   Several ready payloads: oldest modification time first, one at a time.
4. A payload that fails gets its error output and watching goes on. A setup failure (settings,
   folders, csa) ends the container with exit 2; its restart policy starts it again.
A message's frames as they arrive, and files that are neither payloads nor frames, are logged once.
A response request (frames.REQUEST_PREFIX: sent by the ground side only to get a response back) is
removed from nbiot_input/ when seen, or kept with DRIPGRID_KEEP_REQUESTS=true; logged once.
After each run of a complete message, every incomplete message whose frames all came before it is
given up (pipeline.reject_superseded): its files are moved to nbiot_input/rejected/, with an error
output. rejected/ is a folder, so it is never scanned.
What has been seen is kept in memory only: a restart starts again at 1. A processed payload is
deleted (pipeline.consume; a message: all its frame files), so a restart finds only payloads not
yet processed (or kept after exit 2).
SIGTERM (docker stop) ends it with exit 0, after the run in progress if there is one.
"""

import signal
import sys
import time

from . import config, frames, pipeline

POLL_S = 5


def candidates(folder):
    """({key: (mtime_ns, signature, source)} for the JSON payloads and the complete messages,
    {(id, total): Message} of the incomplete ones, [other files], [response requests]).
    source: a Path or a Message.
    Files are told apart by content only (frames.classify), whatever their names."""
    messages, jsons, others, requests = frames.scan(folder)
    found = {("json", name, mtime): (mtime, size, folder / name)
             for name, (mtime, size) in jsons.items()}
    incomplete = {}
    for key, m in messages.items():
        if m.complete:
            found[("frames",) + key] = (m.mtime_ns, m.signature, m)
        else:
            incomplete[key] = m
    return found, incomplete, others, requests


def newest(folder):
    """The newest payload: a JSON file's Path or a complete frames.Message; None if there is none."""
    found = candidates(folder)[0]
    if not found:
        return None
    return max(found.items(), key=lambda kv: (kv[1][0], kv[0][1]))[1][2]


def label(source):
    return source.id if isinstance(source, frames.Message) else source.name


class Stop:
    """SIGTERM: exit now when idle, else after the run in progress."""

    def __init__(self):
        self.busy = False
        self.requested = False
        signal.signal(signal.SIGTERM, self.handle)

    def handle(self, *_):
        if not self.busy:
            raise SystemExit(0)
        self.requested = True


def process(cfg, source, stop):
    """One run; a setup failure inside it (step "setup") ends the watch with exit 2."""
    stop.busy = True
    result = pipeline.run(cfg, source)
    if isinstance(source, frames.Message):
        pipeline.reject_superseded(cfg, source)
    stop.busy = False
    if result.code == 2 and result.step == "setup":
        raise config.SetupError(f"run of {label(source)} failed at setup")
    if stop.requested:
        raise SystemExit(0)


class Notes:
    """Logs each incomplete message's progress and each unknown file once; removes the response
    requests (or, with keep, logs each once)."""

    def __init__(self, folder, keep_requests):
        self.folder = folder
        self.keep_requests = keep_requests
        self.progress = {}
        self.others = set()
        self.requests = set()

    def update(self, incomplete, others, requests=()):
        for key, m in incomplete.items():
            state = (len(m.files), m.total)
            if self.progress.get(key) != state:
                self.progress[key] = state
                print(f"{pipeline.now()}  frames {m.id}: {len(m.files)} of {m.total} received, waiting for "
                      f"{', '.join(map(str, m.missing))}", flush=True)
        for key in [k for k in self.progress if k not in incomplete]:
            del self.progress[key]
        for name in sorted(set(others) - self.others):
            print(f"{pipeline.now()}  {name}: neither a JSON payload nor a frame; left alone",
                  flush=True)
        self.others = set(others)
        for name in sorted(set(requests) - self.requests):
            if self.keep_requests:
                print(f"{pipeline.now()}  {name}: response request; kept (DRIPGRID_KEEP_REQUESTS=true)",
                      flush=True)
                continue
            try:
                (self.folder / name).unlink(missing_ok=True)
                print(f"{pipeline.now()}  {name}: response request; removed", flush=True)
            except OSError as e:
                print(f"{pipeline.now()}  {name}: response request NOT removed: {e}", file=sys.stderr,
                      flush=True)
        self.requests = set(requests)


def watch(cfg):
    stop = Stop()
    notes = Notes(cfg.nbiot_input, cfg.keep_requests)
    print(f"{pipeline.now()}  watching {cfg.nbiot_input} every {POLL_S} s", flush=True)
    try:
        found, incomplete, others, requests = candidates(cfg.nbiot_input)
        notes.update(incomplete, others, requests)
        seen = set(found)
        first = newest(cfg.nbiot_input)
        if first is not None:
            process(cfg, first, stop)
        signatures = {}                               # key -> signature at the last poll
        while True:
            time.sleep(POLL_S)
            config.check(cfg)
            found, incomplete, others, requests = candidates(cfg.nbiot_input)
            notes.update(incomplete, others, requests)
            new = {k: v for k, v in found.items() if k not in seen}
            ready = sorted((k for k, (_, sig, _) in new.items() if signatures.get(k) == sig),
                           key=lambda k: (new[k][0], k[1]))
            signatures = {k: sig for k, (_, sig, _) in new.items() if k not in ready}
            for key in ready:
                seen.add(key)
                process(cfg, new[key][2], stop)
    except config.SetupError as e:
        print(f"{pipeline.now()}  setup failed: {e}", file=sys.stderr, flush=True)
        return 2
