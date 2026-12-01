# DripGrid container: technical description

This document describes how the DripGrid container works in detail: how it is run, what it reads
and writes, how it handles failures, and what it needs from the device. `README.md` has the short
version and the build instructions.

Each message carries the last 10 days of one soil sensor's readings (soil moisture, temperature,
EC), sent in one satellite pass as a few UDP datagrams of at most 200 ASCII bytes (**frames**). The
receiving side saves each datagram as a file in `/ubotica/data/nbiot_input/`. Once all frames of a
message are there, the container rebuilds the message, turns it into the model's input, runs the
model on the CogniSAT-XE2 with `/ubotica/bin/csa`, and writes the estimated moisture of the 3 other
grid cells to `/ubotica/data/output/`.

The image follows the Testbed 3 container guide: Debian (glibc) base `python:3.12-slim`,
`libusb-1.0-0`, `iputils-ping`, `can-utils`, `linux/arm64`. The model (`model_single.unn`) and its
csa configuration (`csa.json`) are inside the image.

## Pipeline

One run processes one message, in numbered steps (`src/dripgrid/pipeline.py`). A step that refuses
its input ends the run with an error result naming that step.

| Step | Name | What it does |
|---|---|---|
| 00 | `frames` | joins the message's frames in order, decodes and decompresses them into the readable message (frames only) |
| 01 | `raw` | reads the message, checks its structure and the 2×2 grid, identifies the cell with the sensor, takes each cell's soil properties |
| 02 | `cleaned` | drops zero and missing readings, as in training |
| 03 | `binned` | places the readings in 30-minute bins (UTC) and joins the three measurements |
| 04 | `window` | takes the 480 bins ending at the newest one (t); fills gaps of up to 2 bins linearly; refuses longer gaps |
| 05 | `context` | takes the 4 geohashes' rows from the EO pool (refuses the message if one has none) and builds the 14 contextual values per cell: 5 soil properties, 7 EO features as of t, and the grid offset (dx, dy) from the sensor's cell |
| 06 | `scaled` | normalises everything with `input_spec.json` and joins it into 1,510 values |
| 07 | `input_bin` | writes them as one FP16 file without header (3,020 bytes) |
| 08 | `csa` | runs csa on that file; csa runs `model_single.unn` on the Myriad X |
| 09 | `mxo` | reads csa's output tensor: 4 FP16 values, one per cell, still normalised |
| 10 | `moisture` | converts them back to soil moisture with `input_spec.json`; drops the sensor's own cell |
| 11 | `output` | writes the result JSON, keyed by geohash |

**EO pool and features (step 05).** The EO pool, `src/data/pool.eo.csv` (`/app/data/` in the image),
holds one row per image per location, keyed by geohash (`geohash,timestamp,ndmi,ndre,nirv`); it may
hold any number of locations. Step 05 looks up the message's 4 geohashes there (exact match, same
precision). If any of them has no row, the message is refused (`no EO data in pool.eo.csv for
<cell> <geohash>, ...; inference stopped`) and no inference runs. Otherwise their rows become the
message's `eo.csv`, the same rows with each geohash replaced by its cell's name (`nw`, `ne`, `sw`,
`se`), written to `/app/work/runs/<name>/eo.csv` (with `DRIPGRID_WRITE_EO=false`: kept in memory)
and read from there. For each cell, the newest image taken at or before t and at most 10 days old
is used: the latest value of each index (NDMI, NDRE, NIRv), its change from
the cell's previous image (0 if there is none), and the image's age as a fraction of 10 days. If no
image is that recent, the latest values and changes take neutral values (0 after normalisation)
and the age is 1, as in training.

**Debug logs.** With `DRIPGRID_LOG_STEPS=true`, each run writes one log file per step and a run log
to `/app/work/runs/<name>/logs/` inside the container.

## Run

```bash
docker compose up -d                 # watch mode (the default): stays up, processes each payload
docker compose logs -f dripgrid      # one line per processed payload
```

One-shot instead (process one payload and exit):

```bash
docker compose run --rm --entrypoint /app/run.sh dripgrid   # the newest payload in nbiot_input/
docker compose run --rm dripgrid T4A2                       # the message with that id
```

`--rm` deletes the stopped container afterwards (the result is in `/ubotica/data/output/` on the
host, so it stays). For the newest payload, `--entrypoint /app/run.sh` is needed: without it and
without a payload name, `compose run` uses the compose file's `command: ["--watch"]` and the
container stays up in watch mode.

Without compose, the same as the compose file:

```bash
docker run -d --name dripgrid --restart unless-stopped \
  -e DRIPGRID_ROOT=/ubotica \
  -e DRIPGRID_NBIOT_INPUT=data/nbiot_input -e DRIPGRID_OUTPUT=data/output \
  -e DRIPGRID_CSA=bin/csa -e DRIPGRID_WORK=work \
  -e DRIPGRID_CSA_CONFIG=config/csa.json -e DRIPGRID_LOG_STEPS=false \
  -v /ubotica/bin/csa:/ubotica/bin/csa:ro \
  -v /ubotica/data/nbiot_input:/ubotica/data/nbiot_input \
  -v /ubotica/data/output:/ubotica/data/output \
  -v /dev/bus/usb:/dev/bus/usb --device-cgroup-rule='c 189:* rmw' \
  dripgrid:2.0.0 --watch
```

(For one-shot: `docker run --rm` with the same `-e`/`-v` options, no `-d`/`--restart`, and
`dripgrid:2.0.0` followed by nothing or a payload name.)

**Without Docker.** The application needs only Python 3.11+ and numpy, so it can also be run from
`src/` directly, with the same settings as environment variables and `DRIPGRID_ROOT` pointing to a
folder laid out like `/ubotica` (`bin/csa`, `data/nbiot_input/`, `data/output/`):

```bash
cd src
DRIPGRID_ROOT=/path/to/root DRIPGRID_NBIOT_INPUT=data/nbiot_input DRIPGRID_OUTPUT=data/output \
DRIPGRID_CSA=bin/csa DRIPGRID_WORK=work DRIPGRID_CSA_CONFIG=config/csa.json DRIPGRID_LOG_STEPS=false \
./run.sh example_packet
```

`$PYTHON` selects the interpreter (default `python3`). Running the model still needs csa and the
CogniSAT-XE2.

## Two modes

The entry point is `/app/run.sh`. A **payload** is a complete message: all its frame files (see
[Input and output](#input-and-output)). A JSON file with the whole message is also accepted.

- `run.sh --watch`: stays up. Processes the newest payload once at startup, then each new payload
  as it becomes complete in `nbiot_input/`. **This is the compose file's default**
  (`command: ["--watch"]`, `restart: unless-stopped`).
- `run.sh`: processes the newest payload in `nbiot_input/` once, then exits.
- `run.sh <payload>`: processes that payload once, then exits: a message id (e.g. `T4A2`), the
  name of one of its frame files (the whole message must be complete), or a JSON file's name.

Both modes are in the same image, so the device can either start the container once (watch mode)
or start it per message: change `command:` in the compose file (`[]` for the newest payload, or the
payload's name) and drop `restart:`.

### Watch mode in detail

1. **Startup:** the newest payload already in `nbiot_input/` (latest modification time) is
   processed once. Older files already there are left alone.
2. **Polling:** every 5 seconds `nbiot_input/` is listed and each file is recognised by its
   content (see [Input and output](#input-and-output)). A message is a payload only once **all**
   its frames are there; until then it waits and its files are left alone (the log says
   `frames T4A2: 3 of 5 received, waiting for 4, 5`).
3. **Complete files only:** a new payload is processed once its files are unchanged at two polls
   in a row, so a file still being written is not read half-way.
4. **Order:** several new payloads are processed one at a time, oldest first.
5. **Failures:**
   - A payload that can't be processed (a corrupted frame, invalid, too short, csa failure on
     it) gets an error result (below), and watching goes on.
   - **A lost frame:** a message that never becomes complete is given up as soon as a newer
     complete message has been processed: its frame files are moved to `nbiot_input/rejected/`
     and it gets an error result (`"frame(s) 3 of 5 never arrived; superseded by T4B7"`). A lost
     frame therefore never holds up later messages.
   - A setup failure (a missing or invalid setting, a missing `/ubotica` folder, `csa` not found,
     a missing or invalid data file such as an empty `pool.eo.csv`) ends the container with exit
     code 2; the message is kept. With `restart: unless-stopped`,
     Docker starts it again with its usual growing delay, so the failure stays visible in
     `docker ps` / `docker logs` until it is fixed.
6. What has been seen is kept in memory only: after a restart, step 1 applies again. Processed
   payloads are deleted (below), so after a restart the folder holds only unprocessed ones.
7. `docker stop` (SIGTERM) ends it cleanly, after the payload in progress if there is one.

### One-shot mode

- No payload argument: the newest complete payload in `nbiot_input/` (latest modification time).
  If it already has a result (e.g. a payload kept after an internal failure), the result is
  overwritten. Afterwards, older incomplete messages are given up as in watch mode.
- `nbiot_input/` holds no complete payload: a message on stderr (naming any incomplete message
  and its missing frames), nothing written, nothing deleted, exit code 1.

## Input and output

- **Input:** `/ubotica/data/nbiot_input/`, **one file per UDP datagram, its bytes exactly as
  received** (no line terminator or header added). **File names don't matter** (any name, any
  extension, even `.json`): each file is recognised by its content only. Hidden and temporary
  files (`.x`, `*.tmp`, `*.part`) are skipped.
  - A **frame** is one datagram of at most 200 ASCII bytes: an 8-character header, then part of
    the compressed message (base64url, `A-Z a-z 0-9 - _`). Header `T4A20205` = message `T4A2`,
    frame `02` of `05`. The frames of a message may arrive in any order. Frames carry the message
    in format version 2; a version 1 message is refused (error result, step `frames`).
  - A file starting with `{` is a JSON payload: the same message as the frames carry, as plain
    JSON (for testing; see `examples/example_packet.json` and `README.md`).
  - The message names the grid cells by **geohash** (any precision, the same for all 4): the
    sensor it comes from (`source`) and each of the 4 cells in `locations`. The container stores
    no geohash: it checks that the 4 form a **2×2 grid** with the same rules as the sender (on the
    geohash grid of their precision: a north pair above a south pair, a west pair left of an east
    pair, each pair at most one geohash cell out of line, one location per corner) and names the
    cells by their corner (`nw`, `ne`, `sw`, `se`, the names used in the model's rows, the
    message's `eo.csv` and `cells.json`). Each geohash's EO comes from the EO pool (step 05); a
    geohash the pool doesn't hold refuses the message. The scaling in `input_spec.json` is the
    training run's and the same for every location.
  - A file starting with `RESPONSE-REQUEST` (e.g. `RESPONSE-REQUEST 2026-09-15T12:00:00Z`) is a
    **response request**: the ground side sends it after a packet only so that the waiting
    response is sent back. It is not a payload, gets no result, and is **removed** from
    `nbiot_input/` (kept with `DRIPGRID_KEEP_REQUESTS=true`).
  - Any other file is left alone and logged once.
- **Consumed payloads are deleted.** Once a payload's result or error result is written, its
  files are deleted from `nbiot_input/` (a message's frame files all together), so the folder
  holds only messages not yet processed (and nothing piles up). Exception: after an internal or
  setup failure (exit code 2) they are kept, so they are processed again once the problem is
  fixed. A file that can't be deleted is reported on stderr; the run still counts as done.
- **Given-up messages** (a frame never arrived, see watch mode) are moved to
  `nbiot_input/rejected/`, never deleted.
- **Result:** `/ubotica/data/output/<name>.json`, `<name>` = the message id (e.g. `T4A2.json`;
  for a JSON payload: its file name):
  `{"t": "2026-09-15T12:00Z", "ezs42e45n": 17.69, "ezs42e45p": 20.0, "ezs42e44z": 16.51}`.
  `t` is the time the estimate is for (UTC); one value per grid cell other than the one the
  message came from, keyed by the cell's geohash, in the sensor's moisture units, 2 decimals.
- **Error result:** `{"status": "error", "step": "<step>", "reason": "<text>"}` in the same place;
  `<step>` is a step name from the [pipeline](#pipeline) table, or `setup`.
- **Exit codes** (one-shot; watch mode exits only on setup failures or `docker stop`): 0 done;
  1 the payload was refused (or there was no payload); 2 internal or setup failure.
- **Logs:** one line per processed payload on stdout (`docker logs`):
  `<UTC time>  <name>  ok  <result>  <seconds>s` or `<UTC time>  <name>  error  <NN> <step>: <reason>  <seconds>s`.

Under `/ubotica` the container writes nothing else (the results, and given-up messages moved to
`nbiot_input/rejected/`), and deletes nothing but consumed payloads.

**What the receiving side must do.** A message can only be rebuilt if:

1. each UDP datagram is saved as **its own file, under a unique name** (not appended to one file,
   and not overwriting the previous one);
2. the file holds **exactly the bytes received**, nothing added;
3. a file appears complete, or is written within a few seconds (the container waits until it is
   unchanged for one poll of 5 s);
4. files get their **modification time when they are written** (used to tell older messages from
   newer ones).

## Settings

The first 7 are required (no defaults), the last 2 optional; a missing or invalid one is a setup
failure (exit 2). The compose file sets them all.

- `DRIPGRID_ROOT` = `/ubotica`: the mount root of the container guide.
- `DRIPGRID_NBIOT_INPUT` = `data/nbiot_input`, `DRIPGRID_OUTPUT` = `data/output`,
  `DRIPGRID_CSA` = `bin/csa`: relative to `DRIPGRID_ROOT` (an absolute path is used as is).
- `DRIPGRID_WORK` = `work`, `DRIPGRID_CSA_CONFIG` = `config/csa.json`: inside the image, relative
  to `/app`. Don't change them.
- `DRIPGRID_LOG_STEPS` = `false`: `true` writes per-step debug logs to `/app/work/runs/` (inside
  the container).
- `DRIPGRID_KEEP_REQUESTS` = `false` (optional; `false` when not set): `true` keeps the response
  requests in `nbiot_input/` instead of removing them.
- `DRIPGRID_WRITE_EO` = `true` (optional; `true` when not set): writes each message's EO, taken
  from the pool, to `/app/work/runs/<name>/eo.csv` (inside the container); `false` keeps it in
  memory.

## Requirements, and why

- **A writable container filesystem; runs as root; don't use `--read-only`.** The run-time files
  (csa's input `.bin`, its output tensor, the `.unn` copy, `csa.log`, the message's `eo.csv`) are written inside the
  container, in `/app/work/`, so that nothing is written under `/ubotica` except the result (and
  consumed payloads are deleted from `nbiot_input/`, given-up ones moved to its `rejected/`). The
  image has no `USER`, so it runs as root (Docker's default). `/app/work` has mode `1777`, so it
  also works when started with `--user <uid>`; that user then needs write access to the host's
  `output/` folder (including results written earlier by another user) and to `nbiot_input/` (to
  delete consumed payloads and create `rejected/`).
- **csa's configuration.** Each run writes `/app/work/csa/csa.json`: the bundled
  `/app/config/csa.json` (`nnInputName` `model_single.unn`) with `folderStructure` set to absolute
  folders in `/app/work/csa/`, and runs `/ubotica/bin/csa -j /app/work/csa/csa.json` from
  `/app/work/csa/`.
- **The `Rupia` block in `csa.json`** has an **empty token**. If csa on the device needs one, fill
  it in locally; never commit it.

## USB access

csa reaches the CogniSAT-XE2 (Myriad X) over USB through libusb, and a container sees no USB
devices unless given them. The compose file:

- mounts the whole USB bus: `/dev/bus/usb:/dev/bus/usb`, and
- allows USB devices: `device_cgroup_rules: ["c 189:* rmw"]` (189 = USB device major number).

Why the whole bus rather than one device: a Myriad X typically disconnects and reappears under a
new address when its firmware is loaded, so a single device path (`/dev/bus/usb/001/004`) breaks
mid-run. `privileged: true` would also work but grants far more than needed. If the device gives
containers USB access another way, replace these two entries with that setting.
