"""Reader for Crazyflie microSD-deck logs (the `usdlog` binary format).

The format is small: a header byte 0xBC, a version and the number of event
types, then one block per event type (id, name, and `name(t)` variable entries
where `t` is a struct format character), then a stream of records
`<event id, timestamp, values...>` and a CRC32 over everything before it.
Version 1 timestamps are uint32 milliseconds, version 2 are uint64 microseconds.

Written from the format description in Bitcraze's crazyflie-firmware
(tools/usdlog), so the project does not depend on that GPL tool.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

MAGIC = 0xBC


class UsdLogError(ValueError):
    pass


def _cstring(buf: bytes, i: int) -> tuple[str, int]:
    end = buf.index(b"\x00", i)
    return buf[i:end].decode("ascii"), end + 1


def read_usdlog(path: str | Path, event: str = "fixedFrequency") -> pd.DataFrame:
    """Decode one log and return the records of one event type.

    The frame has a `t_s` column (seconds from the first record) and one
    column per logged variable, named as in the firmware (`motor.m1`, ...).
    A CRC mismatch or a record cut off at the end of the file raises.
    """
    buf = Path(path).read_bytes()
    if len(buf) < 9 or buf[0] != MAGIC:
        raise UsdLogError(f"{path}: not a usdlog file")
    (crc,) = struct.unpack("<I", buf[-4:])
    if zlib.crc32(buf[:-4]) != crc:
        raise UsdLogError(f"{path}: CRC mismatch")
    version, n_types = struct.unpack("<HH", buf[1:5])
    if version not in (1, 2):
        raise UsdLogError(f"{path}: unsupported version {version}")

    i = 5
    types: dict[int, tuple[str, list[str], struct.Struct]] = {}
    for _ in range(n_types):
        (eid,) = struct.unpack("<H", buf[i : i + 2])
        name, i = _cstring(buf, i + 2)
        (n_vars,) = struct.unpack("<H", buf[i : i + 2])
        i += 2
        names, fmt = [], "<"
        for _ in range(n_vars):
            entry, i = _cstring(buf, i)
            # entries look like "motor.m1(H)"
            if len(entry) < 4 or entry[-3] != "(" or entry[-1] != ")":
                raise UsdLogError(f"{path}: bad variable entry {entry!r}")
            names.append(entry[:-3])
            fmt += entry[-2]
        types[eid] = (name, names, struct.Struct(fmt))

    head = struct.Struct("<HI" if version == 1 else "<HQ")
    scale = 1e-3 if version == 1 else 1e-6
    end = len(buf) - 4
    want = [k for k, v in types.items() if v[0] == event]
    if not want:
        raise UsdLogError(f"{path}: no {event!r} event in the log")
    rows, stamps = [], []
    while i < end:
        if i + head.size > end:
            raise UsdLogError(f"{path}: record header cut off at byte {i}")
        eid, ts = head.unpack_from(buf, i)
        i += head.size
        if eid not in types:
            raise UsdLogError(f"{path}: unknown event id {eid} at byte {i}")
        rec = types[eid][2]
        if i + rec.size > end:
            raise UsdLogError(f"{path}: record cut off at byte {i}")
        if eid == want[0]:
            rows.append(rec.unpack_from(buf, i))
            stamps.append(ts * scale)
        i += rec.size

    names = types[want[0]][1]
    df = pd.DataFrame(np.asarray(rows, dtype=float), columns=names)
    t = np.asarray(stamps)
    df.insert(0, "t_s", t - t[0] if len(t) else t)
    return df
