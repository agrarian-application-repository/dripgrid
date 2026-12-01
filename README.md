## DripGrid

DripGrid is an AI-powered precision irrigation solution developed under AGRARIAN Open Call 2 for olive
orchards in Crete, Greece. Its lightweight Temporal Convolutional Network (TCN) model combines soil
moisture measurements from a reference sensor with Earth Observation, soil, and spatial features to
estimate moisture at locations without physical sensors.
The application is designed for Testbed 3 – LEO-Based NB-IoT Testbed for Onboard Edge AI Data Processing
and for the precision irrigation in olive orchards use case. It was developed by ExTech.

### Node Type

**Satellite.** DripGrid is a Docker container (`linux/arm64`) for the satellite node of Testbed 3
(Raspberry Pi 5 with the Ubotica CogniSAT-XE2). The model runs on the CogniSAT-XE2 through
Ubotica's `csa` (`/ubotica/bin/csa`), which is provided by the testbed and is not part of this
repository.

### Application Objective

From the last 10 days of readings of one soil sensor in a 2×2 grid of orchard cells, estimate the
current soil moisture of the other 3 cells. For each message the container:

1. rebuilds the sensor message from the NB-IoT datagrams (frames) saved in
   `/ubotica/data/nbiot_input/`;
2. checks that the 4 locations it names (geohashes) form a 2×2 grid;
3. builds the model input: the sensor's soil moisture, temperature and EC every 30 minutes, the
   soil properties of the 4 cells, and Earth-observation indices (NDMI, NDRE, NIRv) of each cell,
   looked up by geohash in the EO pool bundled in the image;
4. runs the model (`model_single.unn`) on the CogniSAT-XE2 with `csa`;
5. writes the estimated moisture of the 3 other cells as a small JSON file to
   `/ubotica/data/output/`, small enough to be sent back over NB-IoT.

### Use Case Description

DripGrid estimates soil moisture across a small olive-orchard grid from one field sensor, so that
irrigation can be planned for the parts of the field that have no sensor. Within AGRARIAN it shows
how a small AI model, run on board a satellite node, turns sparse sensor data sent over satellite
NB-IoT into moisture estimates for the whole grid.

### Use instructions

**Repository**

- `src/`: the application, copied to `/app` in the image.
  - `run.sh`: the entry point; `dripgrid/`: the pipeline (Python 3.11+, standard library and numpy).
  - `models/model_single.unn`: the trained model, compiled for the Myriad X (FP16 input).
  - `config/csa.json`: the `csa` configuration.
  - `data/cells.json`: the positions of the 4 grid cells, as in training.
  - `data/pool.eo.csv.template`, `data/input_spec.json.template`: templates for the two data files
    you provide (below).
- `Dockerfile`, `docker-compose.yml`, `requirements.txt`: build and run the container.
- `examples/example_packet.json`: a synthetic message (made-up geohashes and readings).
- `docs/DEVELOPMENT.md`: the full technical description (pipeline steps, both modes in detail,
  input formats, failure handling, requirements, USB access).

**Before building: the two data files**

The Earth-observation data and the model's scaling values are not published. Create both files
from their templates before building the image:

1. `src/data/pool.eo.csv` (from `src/data/pool.eo.csv.template`), the **EO pool**: one row per
   satellite image and location, keyed by the location's geohash.

   ```csv
   geohash,timestamp,ndmi,ndre,nirv
   ezs42e45n,2026-09-10T09:11:15Z,0.1463,0.3552,0.1746
   ezs42e45p,2026-09-10T09:11:15Z,0.1298,0.3728,0.1690
   ```

   - `geohash`: the location, exactly as the messages name it (same characters, same precision).
     The pool may hold any number of locations; each message's 4 geohashes must all be in it, or
     the message is refused.
   - `timestamp`: the acquisition time of the image (UTC, ISO 8601).
   - `ndmi`, `ndre`, `nirv`: the mean of each index over the valid pixels of the location's image.
   - For each estimate the newest image taken at or before its time, and at most 10 days old, is
     used; if there is none, the location's EO features take neutral values. To add images or
     locations, update the file and rebuild the image.
   - To try `examples/example_packet.json`, the pool needs rows for its 4 geohashes
     (`ezs42e45n`, `ezs42e45p`, `ezs42e44y`, `ezs42e44z`).
2. `src/data/input_spec.json` (from `src/data/input_spec.json.template`): replace every `null`
   under `scaling` with the values of the training run the model comes from.
   - Each feature is normalised as `(x − m) / s` (EO changes as `x / s`), and the model's output is
     converted back with `moisture = output · s + m`, using the `moisture` pair.
   - Groups: `temporal` (moisture, temperature, ec), `soil` (the 5 soil properties), `eo`
     (ndmi, ndre, nirv).
   - Leave `input` and `output` unchanged: they describe the layout `model_single.unn` expects.

Without them the container processes no message:

- a missing or empty file, or a pool without its header line: a setup error (`"step": "setup"`,
  exit code 2); the message is kept in `nbiot_input/` and processed again once the file is fixed;
- a message whose geohashes are not all in the pool (e.g. a pool with only the header line): an
  error result at step `context`, `no EO data in pool.eo.csv for <cell> <geohash>, ...; inference
  stopped`, and the message is deleted, like any refused message.

**Build**

```bash
docker buildx build --platform linux/arm64 --load -t dripgrid:2.0.0 .   # or: docker compose build
```

On an amd64 machine this needs arm64 emulation (`sudo apt install qemu-user-static`). To move the
image to the device: `docker save dripgrid:2.0.0 | gzip > dripgrid_2.0.0_arm64.tar.gz`, then
`docker load < dripgrid_2.0.0_arm64.tar.gz` on the device.

**Execution**

```bash
docker compose up -d                 # watch mode (default): stays up, processes each new message
docker compose logs -f dripgrid      # one line per processed message
```

One-shot instead (process one message and exit):

```bash
docker compose run --rm --entrypoint /app/run.sh dripgrid   # the newest message in nbiot_input/
docker compose run --rm dripgrid T4A2                       # the message with id T4A2
```

To try the example, copy `examples/example_packet.json` into `/ubotica/data/nbiot_input/` and run
`docker compose run --rm dripgrid example_packet`.

**Inputs**

- `/ubotica/data/nbiot_input/`: one file per received UDP datagram, its bytes exactly as received
  (file names don't matter). A message is a few frames of at most 200 ASCII bytes each; it is
  processed once all its frames are there, in any order. A file holding the whole message as JSON
  is also accepted (for testing; see `examples/example_packet.json`):
  - `source`: the geohash of the cell with the sensor;
  - `t0`: the start of the newest 30-minute bin (seconds since 1970, UTC); `step`: 1800;
  - `moisture_soil_30`, `temperature_soil_30`, `ec_soil_30`: 480 values each, newest first
    (`null` for a missing reading);
  - `locations`: the 4 cells, each with its `geohash` and `sand_percent`, `clay_percent`,
    `organic_matter`, `ec`, `elevation`.
- `/ubotica/bin/csa`: Ubotica's csa, mounted read-only.
- `/dev/bus/usb`: USB access to the CogniSAT-XE2 (below).
- The model, its csa configuration and the EO pool are inside the image.

**Parameters**

- Command (`/app/run.sh`): `--watch` (the compose default; stays up), nothing (the newest message
  once), or a message id / file name (that message once).
- Environment variables, all set by the compose file and all required except the last two:

  | Variable | Value | Meaning |
  |---|---|---|
  | `DRIPGRID_ROOT` | `/ubotica` | mount root |
  | `DRIPGRID_NBIOT_INPUT` | `data/nbiot_input` | input folder, relative to the root |
  | `DRIPGRID_OUTPUT` | `data/output` | output folder, relative to the root |
  | `DRIPGRID_CSA` | `bin/csa` | csa, relative to the root |
  | `DRIPGRID_WORK` | `work` | working folder inside the image (don't change) |
  | `DRIPGRID_CSA_CONFIG` | `config/csa.json` | csa configuration inside the image (don't change) |
  | `DRIPGRID_LOG_STEPS` | `false` | `true`: per-step debug logs inside the container |
  | `DRIPGRID_KEEP_REQUESTS` | `false` | optional; `true`: keep response requests in the input folder |
  | `DRIPGRID_WRITE_EO` | `true` | optional; `true`: write the message's EO, taken from the pool, to `/app/work/runs/<name>/eo.csv`; `false`: keep it in memory |

**Outputs**

- `/ubotica/data/output/<message id>.json`, e.g. `T4A2.json`:
  `{"t": "2026-09-15T12:00Z", "ezs42e45n": 17.69, "ezs42e45p": 20.0, "ezs42e44z": 16.51}`:
  the time of the estimate (UTC) and the estimated soil moisture of each of the 3 other cells,
  keyed by the cell's geohash, in the sensor's moisture units.
- If a message can't be processed, an error result in the same place, e.g.
  `{"status": "error", "step": "window", "reason": "<text>"}`.
- Processed messages are deleted from `nbiot_input/`; messages that never became complete (a lost
  frame) are moved to `nbiot_input/rejected/`.
- Logs on stdout (`docker logs`), one line per message, e.g.:

  ```text
  2026-09-15T12:03:41Z  T4A2  ok  {"t": "2026-09-15T12:00Z", "ezs42e45n": 17.69, "ezs42e45p": 20.0, "ezs42e44z": 16.51}  1.2s
  2026-09-15T12:33:52Z  T4B7  error  04 window: <reason>  0.1s
  ```

- Exit codes (one-shot mode): 0 done, 1 message refused or none found, 2 setup or internal failure.
  Watch mode exits only on a setup failure (code 2) or `docker stop`.

**USB access**

csa reaches the CogniSAT-XE2 over USB, and a container sees no USB devices unless given them. The
compose file mounts the whole USB bus (`/dev/bus/usb`) and allows USB devices
(`device_cgroup_rules: ["c 189:* rmw"]`), because the device can reappear under a new address when
its firmware is loaded. Replace both with the device's usual setting if it has one.

**Requirements**

A writable container filesystem (no `--read-only`): run-time files are written to `/app/work/`
inside the container, and nothing under `/ubotica` except the results (and the moving or deleting
of consumed messages). The image runs as root by default; with `--user`, that user needs write
access to `nbiot_input/` and `output/`.

---

<p align="center">
  <a href="https://european-union.europa.eu/">
    <img src="https://rea.ec.europa.eu/sites/default/files/styles/embed_medium/public/2026-10/eu_funded_en_0.jpg?itok=fI6Otcjw" width="280">
  </a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://agrarian-project.eu/">
    <img src="https://agrarian-project.eu/wp-content/uploads/2024/02/agrarian1-80x80.png" alt="AGRARIAN Project" width="80">
  </a>
</p>

---

*This project has indirectly received funding from the European Union’s
Horizon Europe research and innovation programme under project AGRARIAN
(grant agreement No 101134128).*

*Funded by the European Union. Views and opinions expressed are however
those of the author(s) only and do not necessarily reflect those of the
European Union or European Commission. Neither the European Union nor
the granting authority can be held responsible for them.*
