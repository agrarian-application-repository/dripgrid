"""Frames -> packet: the receiving side of the compact packet.

The scheduler sends one packet per pass as a few ASCII frames of up to FRAME_SIZE (200) bytes,
each arriving here as its own file, with no line terminator:

    K3F90205eNqtV9uO2yAQ_ReeB8QM4...
    └──┘││└┘└ up to FRAME_SIZE - 8 characters of the packed text (base64url, A-Z a-z 0-9 - _)
     id │└ number of frames (2 digits)
        └ frame number, from 01 (2 digits)

The frames of one message (same id), joined in frame order, are the packed text: zlib (deflate)
of a short-key JSON, in base64url without padding. Unpacked, it gives the readable packet, the
same JSON the scheduler logged as observations/..._packet.json before packing:

    {"source": "<geohash>", "t0": <start of the newest 30-min bin, s>, "step": 1800,
     "moisture_soil_30": [480 values, newest first], "temperature_soil_30": [...], "ec_soil_30": [...],
     "locations": [{"geohash": "<geohash>", "sand_percent": ..., "clay_percent": ...,
                    "organic_matter": ..., "ec": ..., "elevation": ...}, ...]}

Value i belongs to the bin starting at t0 - i * step; null = no value (none after gap filling).
Cells are named only by geohash (precision 9): `source` is the live sensor's. Step 01 (payload.py)
reads this packet as it is.

The short-key JSON, format version 2 (FORMAT_VERSION; version 1, which carried the cell names, is
refused):

    {"v": 2, "s": "<source geohash>", "t0": ..., "d": [2, 2, 0], "k": "mte",
     "m": [first value * 10^d, then the differences to the previous value, ...], "t": [...], "e": [...],
     "l": [["<geohash>", sand_percent, clay_percent, organic_matter, ec, elevation], ...]}

`k` lists the metric keys in order (m moisture_soil_30, t temperature_soil_30, e ec_soil_30), `d`
their decimals; a null value stays null and does not move the running value.

In the pipeline (step 00 frames, see pipeline.py and watch.py), files in nbiot_input/ are told
apart by their content only, whatever their names (Ubotica saves each UDP datagram as it comes):
content starting with "{" is a JSON payload, a file holding exactly one frame is a frame file,
a file starting with REQUEST_PREFIX is a response request (below), anything else is left alone
(hidden and temporary files, .x, *.tmp, *.part, are skipped). A
message is taken only once all its frames are there; its frame files are then consumed together
(deleted after exit 0 or 1, like a payload). An incomplete message waits.

By hand (standard library only):

    python -m dripgrid.frames FRAME_FILE_OR_DIR... [--out DIR]     (from app/)

writes <id>.readable.json in DIR (default: the current folder) for each
complete message among the frame files (a folder: its frame files), and says which frames are
missing. Nothing is deleted.
"""

import argparse
import base64
import json
import re
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from .steplog import StepError

FORMAT_VERSION = 2
STEP_SECONDS = 1800
HEADER_LENGTH = 8
METRICS = (("moisture_soil_30", "m"), ("temperature_soil_30", "t"), ("ec_soil_30", "e"))
SOIL_PROPERTIES = ("sand_percent", "clay_percent", "organic_matter", "ec", "elevation")

_FRAME = re.compile(r"([0-9A-Z]{4})(\d{2})(\d{2})([A-Za-z0-9_-]*)")


MAX_FRAME_FILE_BYTES = 4096            # a bigger file is not a frame (frames are ~200 bytes)

# A response request: a datagram the ground side sends after a packet,
# "RESPONSE-REQUEST <time>", only so that the testbed sends back the response waiting for it. It
# is not a payload: the watch removes it from nbiot_input/ (kept with DRIPGRID_KEEP_REQUESTS=true).
REQUEST_PREFIX = b"RESPONSE-REQUEST"


class FrameError(StepError):
    """A frame or message that cannot be used; the message says why (step 00 refuses it)."""


def parse_frame(frame):
    """'K3F90205...' -> (id, frame number, number of frames, body)."""
    match = _FRAME.fullmatch(frame)
    if not match:
        raise FrameError(f"not a frame: {frame[:20]!r}")
    msg_id, index, total, body = match.group(1), int(match.group(2)), int(match.group(3)), match.group(4)
    if total < 1 or not 1 <= index <= total:
        raise FrameError(f"frame {frame[:HEADER_LENGTH]}: number out of range")
    return msg_id, index, total, body


def assemble(frames):
    """Frames of one message, in any order -> the packed text."""
    if not frames:
        raise FrameError("no frames")
    parsed = [parse_frame(f) for f in frames]
    msg_id, _, total, _ = parsed[0]
    bodies = {}
    for fid, index, ftotal, body in parsed:
        if (fid, ftotal) != (msg_id, total):
            raise FrameError(f"frames of different messages: {msg_id} of {total} and {fid} of {ftotal}")
        if bodies.get(index, body) != body:
            raise FrameError(f"frame {index} of {msg_id} received twice with different content")
        bodies[index] = body
    missing = [i for i in range(1, total + 1) if i not in bodies]
    if missing:
        raise FrameError(f"message {msg_id}: missing frame(s) {', '.join(map(str, missing))} of {total}")
    return "".join(bodies[i] for i in range(1, total + 1))


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _number(whole, decimals):
    """whole * 10^-decimals, exactly as written in decimal (an int when it is whole)."""
    if decimals == 0:
        return whole
    digits = str(abs(whole)).rjust(decimals + 1, "0")
    value = float(f"{'-' if whole < 0 else ''}{digits[:-decimals]}.{digits[-decimals:]}")
    return int(value) if value.is_integer() else value


def unpack(text):
    """Packed text -> the readable packet (a dict)."""
    if not re.fullmatch(r"[A-Za-z0-9_-]*", text):
        raise FrameError("the text has characters that are not base64url")
    try:
        raw = zlib.decompress(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)))
        compact = json.loads(raw.decode("utf-8"))
    except (ValueError, zlib.error) as e:
        raise FrameError(f"the text is not a packet (corrupted or incomplete?): {e}")
    version = compact.get("v") if isinstance(compact, dict) else None
    if version != FORMAT_VERSION:
        raise FrameError(f"packet format v{version}, this container reads v{FORMAT_VERSION}"
                         if _is_int(version) else f"unknown packet version {version!r}")

    packet = {"source": compact["s"], "t0": compact["t0"], "step": STEP_SECONDS}
    by_key = {key: metric for metric, key in METRICS}
    for j, key in enumerate(compact.get("k", "")):
        if key not in by_key:
            raise FrameError(f"unknown metric key {key!r}")
        decimals, whole, values = compact["d"][j], 0, []
        for delta in compact[key]:
            if delta is None:
                values.append(None)
            else:
                whole += delta
                values.append(_number(whole, decimals))
        packet[by_key[key]] = values
    packet["locations"] = []
    for row in compact["l"]:
        entry = {"geohash": row[0] if row else None}
        for i, prop in enumerate(SOIL_PROPERTIES):
            entry[prop] = row[1 + i] if 1 + i < len(row) else None
        packet["locations"].append(entry)
    return packet


# ---- frame files in a folder ----------------------------------------------------------------

@dataclass
class Message:
    """The frame files of one message found in a folder."""
    id: str
    total: int
    files: dict = field(default_factory=dict)       # frame number -> [Path, ...] (a frame may come twice)
    mtime_ns: int = 0                                # the newest file's
    signature: tuple = ()                            # (name, mtime_ns, size) of every file, sorted

    @property
    def paths(self):
        return sorted(p for ps in self.files.values() for p in ps)

    @property
    def missing(self):
        return [i for i in range(1, self.total + 1) if i not in self.files]

    @property
    def complete(self):
        return not self.missing

    def __str__(self):
        return f"frames {self.id} ({len(self.files)} of {self.total}, {len(self.paths)} file(s))"


def is_candidate(path):
    """Every file but hidden and temporary ones (.x, *.tmp, *.part); the name says nothing else."""
    return not (path.name.startswith(".") or path.name.endswith((".tmp", ".part")))


def classify(path):
    """What a file holds, by its content only (the name is not used):
        ("json", None, stat)    it starts with "{" (after spaces / a UTF-8 BOM): a JSON payload
        ("frame", frame, stat)  it is exactly one frame
        ("request", None, stat) it starts with REQUEST_PREFIX: a response request
        ("other", None, stat)   anything else
    None for a folder, or a file gone meanwhile."""
    try:
        st = path.stat()
        if not path.is_file():
            return None
        with open(path, "rb") as f:
            head = f.read(MAX_FRAME_FILE_BYTES + 1)
    except OSError:
        return None
    if head.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"{"):
        return "json", None, st
    if head.startswith(REQUEST_PREFIX) and len(head) <= MAX_FRAME_FILE_BYTES:
        return "request", None, st
    if len(head) <= MAX_FRAME_FILE_BYTES:
        try:
            frame = head.decode("ascii")
            parse_frame(frame)
            return "frame", frame, st
        except (UnicodeDecodeError, FrameError):
            pass
    return "other", None, st


def read_frame_file(path):
    """(the frame, os.stat) when `path` is a file holding one frame, else None."""
    found = classify(Path(path))
    return (found[1], found[2]) if found and found[0] == "frame" else None


def scan(folder):
    """The files in `folder`, by content -> ({(id, total): Message} of the frame files,
    {name: (mtime_ns, size)} of the JSON payloads, [names of the other files],
    [names of the response requests])."""
    messages, jsons, others, requests = {}, {}, [], []
    for path in sorted(Path(folder).iterdir()):
        if not is_candidate(path):
            continue
        found = classify(path)
        if found is None:
            continue
        kind, frame, st = found
        if kind == "json":
            jsons[path.name] = (st.st_mtime_ns, st.st_size)
            continue
        if kind == "other":
            others.append(path.name)
            continue
        if kind == "request":
            requests.append(path.name)
            continue
        msg_id, index, total, _ = parse_frame(frame)
        m = messages.setdefault((msg_id, total), Message(msg_id, total))
        m.files.setdefault(index, []).append(path)
        m.mtime_ns = max(m.mtime_ns, st.st_mtime_ns)
        m.signature = tuple(sorted(m.signature + ((path.name, st.st_mtime_ns, st.st_size),)))
    return messages, jsons, others, requests


def find(folder, msg_id):
    """The complete message `msg_id` in `folder`, or None."""
    for (fid, _), m in scan(folder)[0].items():
        if fid == msg_id and m.complete:
            return m
    return None


# ---- step 00 --------------------------------------------------------------------------------

@dataclass
class Rebuilt:
    message: Message
    text_length: int
    packet: dict                                     # the readable packet
    payload_path: Path                               # the readable packet, written for step 01


def rebuild(message, folder):
    """00: the message's frame files -> the readable packet, written to <folder>/<id>.json for
    step 01. Refuses a message with a missing, mixed or corrupted frame, or of another version."""
    if not message.complete:
        raise FrameError(f"message {message.id}: missing frame(s) "
                         f"{', '.join(map(str, message.missing))} of {message.total}")
    try:
        frames = [p.read_bytes().decode("ascii") for p in message.paths]
    except (OSError, UnicodeDecodeError) as e:
        raise FrameError(f"message {message.id}: a frame file can't be read: {e}")
    text = assemble(frames)
    packet = unpack(text)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    payload_path = folder / f"{message.id}.json"
    payload_path.write_text(readable_json(packet))
    return Rebuilt(message, len(text), packet, payload_path)


def readable_json(packet):
    """The readable packet as the scheduler saves it (observations/..._packet.json): compare them."""
    return json.dumps(packet, separators=(",", ":")) + "\n"


def rebuilt_summary(r):
    n = max((len(r.packet.get(metric, [])) for metric, _ in METRICS), default=0)
    return (f"message {r.message.id}: {r.message.total} frame(s), {r.text_length} characters -> "
            f"{n} bins from {r.packet['source']}, {len(r.packet['locations'])} locations")


def rebuilt_text(r):
    """The log: exactly the readable packet (diff it with the scheduler's ..._packet.json)."""
    return readable_json(r.packet)


def read_frames(paths):
    """Frame files (a folder: its frame files) -> {message id: [frames]}."""
    frames = []
    for p in map(Path, paths):
        if p.is_dir():                               # a folder: its frame files, others skipped
            found = (read_frame_file(f) for f in sorted(p.iterdir()) if is_candidate(f))
            frames += [x[0] for x in found if x is not None]
        else:                                        # a file named explicitly must be a frame
            found = read_frame_file(p)
            if found is None:
                raise FrameError(f"{p} is not a frame file")
            frames.append(found[0])
    messages = {}
    for frame in frames:
        messages.setdefault(parse_frame(frame)[0], []).append(frame)
    return messages


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m dripgrid.frames", description=__doc__.split("\n\n")[0])
    parser.add_argument("frames", nargs="+", help="frame files, or folders of *.txt frame files")
    parser.add_argument("--out", default=".", help="folder for <id>.readable.json")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    status = 0
    try:
        messages = read_frames(args.frames)
    except (OSError, UnicodeDecodeError, FrameError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for msg_id, frames in sorted(messages.items()):
        try:
            packet = unpack(assemble(frames))
        except FrameError as e:
            print(f"{msg_id}: {e}", file=sys.stderr)
            status = 1
            continue
        (out / f"{msg_id}.readable.json").write_text(readable_json(packet))
        print(f"{msg_id}: {len(frames)} frame(s) -> {out / f'{msg_id}.readable.json'}")
    return status


if __name__ == "__main__":
    sys.exit(main())
