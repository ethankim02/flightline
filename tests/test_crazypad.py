import struct
import zlib

import numpy as np
import pandas as pd
import pytest

from flightline.io.crazyflie import UsdLogError, read_usdlog
from flightline.real.crazypad import parse_condition, score


def _usdlog(path, rows, version=1, corrupt=False):
    """Write a minimal usdlog file: one fixedFrequency event with two floats."""
    head = bytes([0xBC]) + struct.pack("<HH", version, 2)
    head += struct.pack("<H", 0) + b"fixedFrequency\x00" + struct.pack("<H", 2)
    head += b"motor.m1(f)\x00pm.vbatMV(H)\x00"
    head += struct.pack("<H", 1) + b"other\x00" + struct.pack("<H", 1) + b"x(f)\x00"
    body = b""
    for k, (m1, v) in enumerate(rows):
        ts = struct.pack("<I", 1000 + 10 * k) if version == 1 else struct.pack("<Q", (1000 + 10 * k) * 1000)
        body += struct.pack("<H", 0) + ts + struct.pack("<fH", m1, v)
        ts2 = struct.pack("<I", 1005) if version == 1 else struct.pack("<Q", 1005000)
        body += struct.pack("<H", 1) + ts2 + struct.pack("<f", 9.0)
    data = head + body
    crc = zlib.crc32(data) ^ (1 if corrupt else 0)
    path.write_bytes(data + struct.pack("<I", crc))


@pytest.mark.parametrize("version", [1, 2])
def test_reads_records_of_one_event(tmp_path, version):
    f = tmp_path / "log"
    _usdlog(f, [(1.5, 3700), (2.5, 3690), (3.5, 3680)], version=version)
    df = read_usdlog(f)
    assert list(df.columns) == ["t_s", "motor.m1", "pm.vbatMV"]
    assert df["motor.m1"].tolist() == [1.5, 2.5, 3.5]
    assert df["pm.vbatMV"].tolist() == [3700, 3690, 3680]
    assert np.allclose(df["t_s"], [0, 0.01, 0.02])


def test_bad_crc_and_wrong_magic_raise(tmp_path):
    f = tmp_path / "log"
    _usdlog(f, [(1.0, 3700)], corrupt=True)
    with pytest.raises(UsdLogError, match="CRC"):
        read_usdlog(f)
    f.write_bytes(b"\x00" * 20)
    with pytest.raises(UsdLogError, match="not a usdlog"):
        read_usdlog(f)


def test_condition_names():
    c = parse_condition("cut_propeller_M3_2mm_1.5mm_43.5mm")
    assert c["motors"] == (3,) and c["cut_mm"] == {3: 3.5} and c["cut_exact"]
    c = parse_condition("cut_propeller_M3_1mm_46mm")  # one blade cut by 1 mm
    assert c["cut_mm"] == {3: 1.0} and c["cut_exact"]
    c = parse_condition("cut_propeller_M3_2mm")  # size given, split not
    assert c["cut_mm"] == {3: 2.0} and not c["cut_exact"]
    c = parse_condition("cut_M2_1мм_0.5мм_45.5мм_M1_1мм_1мм_45мм")
    assert c["motors"] == (1, 2) and c["cut_mm"] == {1: 2.0, 2: 1.5}
    assert parse_condition("tape_on_propeller_M1_M3")["motors"] == (1, 3)
    assert parse_condition("normal_flight")["family"] == "normal"
    with pytest.raises(ValueError):
        parse_condition("something_else")


def test_normal_flights_are_scored_leave_one_out():
    rng = np.random.default_rng(0)
    rows = []
    for af, base in (("A", 0.0), ("B", 0.1)):
        for _ in range(6):
            r = base + rng.normal(0, 0.01, 4)
            rows.append(
                {
                    "airframe": af,
                    "family": "normal",
                    "defect_motors": "",
                    **{f"cmd_diff{j}": r[j - 1] for j in range(1, 5)},
                }
            )
    bad = [0.0, 0.0, 0.2, 0.0]
    rows.append(
        {
            "airframe": "A",
            "family": "cut",
            "defect_motors": "3",
            **{f"cmd_diff{j}": bad[j - 1] for j in range(1, 5)},
        }
    )
    s = score(pd.DataFrame(rows))
    assert not s.loc[s["family"].eq("normal"), "alarm"].any()
    cut = s.iloc[-1]
    assert cut["alarm"] and cut["suspect"] == 3
    # an airframe's own offset is removed: B sits 0.1 above A on every motor
    assert s.loc[s["airframe"].eq("B"), "z_max"].max() < 4
