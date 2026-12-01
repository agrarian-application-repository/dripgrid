#!/usr/bin/env bash
# The container's entry point: DripGrid on the payloads in $DRIPGRID_ROOT/$DRIPGRID_NBIOT_INPUT.
#
#   run.sh             process the newest payload once, then exit
#   run.sh <payload>   process that payload once (a name in nbiot_input/, ".json" optional, or a path)
#   run.sh --watch     stay up: the newest payload once, then each new one as it lands
#
# Settings: the 7 DRIPGRID_* environment variables, all required (dripgrid/config.py; the docker
# compose file sets them). Python 3.11+ with numpy: $PYTHON, default python3.
set -euo pipefail

APP="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-python3}"
case "$PYTHON" in */*) PYTHON="$(cd "$(dirname "$PYTHON")" && pwd)/$(basename "$PYTHON")" ;; esac
export PYTHON                                 # absolute; read by the test csa stand-in
PYTHONPATH="$APP${PYTHONPATH:+:$PYTHONPATH}" exec "$PYTHON" -m dripgrid "$@"
