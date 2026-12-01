"""csa's folder, and step 08 csa: run Ubotica's csa on the one .bin and collect its .mxo.

Everything csa needs lives in our own folder <work>/csa/ (work = app/work/: inside our container,
never under /ubotica):
    <work>/csa/csa.json                  app/config/csa.json with folderStructure = the absolute
                                         paths below (the guide: "update folderStructure")
    <work>/csa/inputImages/<name>.bin    step 07
    <work>/csa/outputTensors/<name>.mxo  written by csa
    <work>/csa/goldOutput/               empty (compareAgainstReference 0)
    <work>/csa/cnnsAndpcds/<unn>         a copy of app/models/<unn> (no link: one assumption fewer)
    <work>/csa/csa.log                   csa runs from this folder
The subfolder names are app/config/csa.json's folderStructure values. Absolute paths, so nothing
depends on how csa reads relative ones. csa runs every input file in inputImages/, so each run
first empties inputImages/ and outputTensors/ (prepare(), step 07).
"""

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .steplog import StepError

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
TIMEOUT_S = 300
OUTPUT_BYTES = 8                         # 4 FP16 values
FOLDER_KEYS = ("inputImagesPath", "outputImagesPath", "referenceTensorFolder", "cnnsAndPcdFolder")


@dataclass(frozen=True)
class Folders:
    base: Path                           # <work>/csa: csa's working folder (csa.log)
    config: Path                         # <work>/csa/csa.json, the one csa runs with
    template: dict                       # app/config/csa.json
    paths: dict                          # folderStructure key -> absolute folder

    @property
    def inputs(self):
        return self.paths["inputImagesPath"]

    @property
    def outputs(self):
        return self.paths["outputImagesPath"]

    @property
    def models(self):
        return self.paths["cnnsAndPcdFolder"]

    @property
    def unn_name(self):
        return self.template["inputNN"]["nnInputName"]


def folders(csa_config, work):
    """csa's folders under <work>/csa/, named as in app/config/csa.json's folderStructure."""
    with open(csa_config) as f:
        template = json.load(f)
    base = Path(work) / "csa"
    paths = {}
    for key in FOLDER_KEYS:
        name = template["folderStructure"][key].strip("/")
        if not name or "/" in name or name in (".", ".."):
            raise StepError(f"{csa_config}: folderStructure.{key} must be one folder name, got {name!r}")
        paths[key] = base / name
    return Folders(base, base / "csa.json", template, paths)


def prepare(f):
    """Before step 07 writes the .bin: empty inputImages/ and outputTensors/, drop the old csa.log,
    copy the .unn in, write <work>/csa/csa.json with the absolute folders."""
    for d in (f.inputs, f.outputs):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    for d in f.paths.values():
        d.mkdir(parents=True, exist_ok=True)
    (f.base / "csa.log").unlink(missing_ok=True)
    unn = MODELS_DIR / f.unn_name
    if not unn.is_file():
        raise StepError(f"model {unn} not found")
    shutil.copyfile(unn, f.models / f.unn_name)
    config = {**f.template, "folderStructure": {**f.template["folderStructure"],
                                                **{k: f"{p}/" for k, p in f.paths.items()}}}
    f.config.write_text(json.dumps(config, indent=2) + "\n")


@dataclass
class CsaRun:
    mxo: Path
    exit_code: int
    seconds: float
    command: list
    stdout: str
    stderr: str
    log: str                             # csa.log
    t: int


def run_csa(bin_file, f, csa_path):
    """08: run csa with <work>/csa/csa.json on the one .bin in inputImages/, check exactly one
    8-byte .mxo came back."""
    csa_path = Path(csa_path)
    others = [p.name for p in f.inputs.iterdir() if p.name != bin_file.path.name]
    if others:
        raise StepError(f"{f.inputs} holds other files too ({', '.join(others)}): csa would run them all")
    if not (csa_path.is_file() and os.access(csa_path, os.X_OK)):
        raise StepError(f"csa not found or not executable: {csa_path}")

    command = [str(csa_path), "-j", str(f.config)]
    start = time.perf_counter()
    try:
        done = subprocess.run(command, cwd=f.base, capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise StepError(f"csa did not finish within {TIMEOUT_S} s")
    seconds = time.perf_counter() - start
    log_file = f.base / "csa.log"
    log = log_file.read_text(errors="replace") if log_file.exists() else ""

    if done.returncode != 0:
        detail = (done.stderr or done.stdout).strip().splitlines()
        raise StepError(f"csa exited with code {done.returncode}" + (f": {detail[-1]}" if detail else ""))
    mxo = f.outputs / f"{bin_file.path.stem}.mxo"
    found = sorted(p.name for p in f.outputs.iterdir())
    if found != [mxo.name]:
        raise StepError(f"expected only {mxo.name} in {f.outputs.name}/, found: {', '.join(found) or 'nothing'}")
    if mxo.stat().st_size != OUTPUT_BYTES:
        raise StepError(f"{mxo.name} is {mxo.stat().st_size} bytes, expected {OUTPUT_BYTES}")
    return CsaRun(mxo, done.returncode, seconds, command, done.stdout, done.stderr, log, bin_file.t)


def csa_summary(r):
    return f"exit {r.exit_code}, {r.seconds:.2f} s, {r.mxo.name}"


def csa_text(r):
    return "\n".join([f"# 08 csa: {csa_summary(r)}", f"# command: {' '.join(r.command)}",
                      "# ---- stdout", r.stdout.rstrip(), "# ---- stderr", r.stderr.rstrip(),
                      "# ---- csa.log", r.log.rstrip()])
