"""Per-run debug logs (only with log_steps = true): logs/NN_<step>.txt per step and logs/run.log;
StepError, raised by a step that refuses its input; time formatting shared by the step logs."""

import time
from datetime import datetime, timezone
from pathlib import Path


class StepError(Exception):
    """A step refused its input: becomes the error output {"status": "error", "step", "reason"}."""


def utc(ms):
    """Milliseconds since the epoch -> 'YYYY-MM-DD HH:MM' (UTC)."""
    return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


def iso(ms):
    """Milliseconds since the epoch -> 'YYYY-MM-DDTHH:MMZ' (UTC), as in the output JSON."""
    return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


class StepLog:
    """logs/run.log and logs/NN_<step>.txt in `folder`; folder None = no logging, nothing written."""

    def __init__(self, folder=None):
        self.folder = Path(folder) if folder is not None else None
        if self.folder is not None:
            self.folder.mkdir(parents=True, exist_ok=True)

    def note(self, text):
        """One line in run.log, UTC time first."""
        if self.folder is None:
            return
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(self.folder / "run.log", "a") as f:
            f.write(f"{stamp}  {text}\n")

    def step(self, number, name, text):
        """The step's result as text: logs/<NN>_<name>.txt."""
        if self.folder is None:
            return
        (self.folder / f"{number:02d}_{name}.txt").write_text(text if text.endswith("\n") else text + "\n")


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start
