"""The settings: 7 required DRIPGRID_* environment variables, resolved to absolute paths.
(The live sensor is not a setting: each packet names it, see payload.py.)

    DRIPGRID_ROOT          the testbed's mount root (/ubotica)
    DRIPGRID_NBIOT_INPUT   incoming payloads         } relative to ROOT
    DRIPGRID_OUTPUT        results (sent back)       } (an absolute path is used as is)
    DRIPGRID_CSA           Ubotica's csa             }
    DRIPGRID_WORK          ours: csa's folder, debug logs   } relative to app/
    DRIPGRID_CSA_CONFIG    csa's config template            }
    DRIPGRID_LOG_STEPS     true | false: debug logs in WORK/runs/<name>/logs/

All are required (no defaults): the docker compose file sets them. Two optional settings:

    DRIPGRID_KEEP_REQUESTS true | false (default false): keep the response requests
                           (frames.REQUEST_PREFIX) in nbiot_input/ instead of removing them,
                           e.g. while debugging
    DRIPGRID_WRITE_EO      true | false (default true): write the cells' EO, taken from the EO
                           pool, to WORK/runs/<name>/eo.csv (step 05); false keeps it in memory
A missing or invalid one is a setup failure (exit 2).
"""

import os
from dataclasses import dataclass
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]           # app/ (/app in the image)
PREFIX = "DRIPGRID_"
KEYS = ("ROOT", "NBIOT_INPUT", "OUTPUT", "WORK", "CSA", "CSA_CONFIG", "LOG_STEPS")


class SetupError(Exception):
    """The app can't run at all (settings, folders, csa): exit 2. `output` is the output folder
    when it is known, so the error output can still be written; else None."""

    def __init__(self, message, output=None):
        super().__init__(message)
        self.output = output


@dataclass(frozen=True)
class Config:
    nbiot_input: Path
    output: Path
    work: Path
    csa: Path
    csa_config: Path
    log_steps: bool
    keep_requests: bool = False
    write_eo: bool = True


def under(p, start):
    """An absolute path stays; a relative one joins `start`."""
    return (start / Path(p)).resolve()


def load(environ=None):
    """Config from the DRIPGRID_* variables; SetupError names every missing or invalid one."""
    env = os.environ if environ is None else environ
    values = {k: env.get(PREFIX + k, "").strip() for k in KEYS}
    problems = [f"{PREFIX}{k} is not set" for k, v in values.items() if not v]

    root = under(values["ROOT"], Path.cwd()) if values["ROOT"] else None
    output = under(values["OUTPUT"], root) if root and values["OUTPUT"] else None
    log_steps = values["LOG_STEPS"].lower()
    if log_steps and log_steps not in ("true", "false"):
        problems.append(f"{PREFIX}LOG_STEPS must be true or false, got {values['LOG_STEPS']!r}")
    keep_requests = env.get(PREFIX + "KEEP_REQUESTS", "").strip().lower() or "false"
    if keep_requests not in ("true", "false"):
        problems.append(f"{PREFIX}KEEP_REQUESTS must be true or false, got {env.get(PREFIX + 'KEEP_REQUESTS')!r}")
    write_eo = env.get(PREFIX + "WRITE_EO", "").strip().lower() or "true"
    if write_eo not in ("true", "false"):
        problems.append(f"{PREFIX}WRITE_EO must be true or false, got {env.get(PREFIX + 'WRITE_EO')!r}")
    if problems:
        raise SetupError("; ".join(problems), output)

    return Config(
        nbiot_input=under(values["NBIOT_INPUT"], root),
        output=output,
        work=under(values["WORK"], APP_DIR),
        csa=under(values["CSA"], root),
        csa_config=under(values["CSA_CONFIG"], APP_DIR),
        log_steps=log_steps == "true",
        keep_requests=keep_requests == "true",
        write_eo=write_eo == "true",
    )


def check(cfg):
    """The folders and csa are there: at startup, and before each run in watch mode."""
    problems = [f"{what} folder not found: {path}"
                for what, path in (("payload", cfg.nbiot_input), ("output", cfg.output)) if not path.is_dir()]
    if not (cfg.csa.is_file() and os.access(cfg.csa, os.X_OK)):
        problems.append(f"csa not found or not executable: {cfg.csa}")
    if not cfg.csa_config.is_file():
        problems.append(f"csa config not found: {cfg.csa_config}")
    if problems:
        raise SetupError("; ".join(problems), cfg.output if cfg.output.is_dir() else None)
