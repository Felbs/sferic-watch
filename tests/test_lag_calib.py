"""tools/lag_calib.py on synthetic days: no network, no real station file."""
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = (35.0, -80.0)                                  # made up


@pytest.fixture(scope="module")
def lc():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    spec = importlib.util.spec_from_file_location("lag_calib_t", os.path.join(ROOT, "tools", "lag_calib.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


T0 = 1_797_000_000.0                                  # a whole minute


def minutes(n, trusted=True, start=T0):
    return [{"t": start + 60 * i, "trusted": trusted} for i in range(n)]


class Src:
    """Lists one file per 20 s; ``decode`` is stubbed, so get() returns the slot time."""

    def __init__(self):
        self.lists = 0

    def list(self, sat, w0, w1):
        self.lists += 1
        ts = np.arange(np.ceil(w0 / 20) * 20, w1, 20)
        return [(f"k{int(t)}", float(t)) for t in ts]

    def get(self, sat, key):
        return key[1:].encode()


def stub_decode(lc, monkeypatch, lag_s):
    """Every 20 s file holds 4 flashes at 600 km; the clicks (made by ``clicks_for``) come lag_s after them."""
    def fake(data, sat, home=None, cap_km=2000.0, sats=None):
        t = float(data.decode())
        ft = t + np.array([2.0, 7.0, 11.0, 16.0])
        return {"flash": {}, "group": {"t": ft, "dist_km": np.full(4, 600.0), "flash": np.arange(4)}}
    monkeypatch.setattr(lc.sp, "decode_glm", fake)


def clicks_for(lc, t0, t1, lag_s):
    out = []
    for slot in np.arange(t0, t1, 20):
        for dt in (2.0, 7.0, 11.0, 16.0):
            out.append({"t": slot + dt + lag_s + 600.0 / lc.sp.V_KM_S, "conf": True, "hum": False})
    return out


def test_no_trusted_minutes_downloads_nothing(lc):
    src = Src()
    row = lc.day_row("20261210", minutes(60, trusted=False), clicks_for(lc, T0, T0 + 3600, 0.0), src, HOME)
    assert row["status"] == "no_trusted_clicks" and src.lists == 0 and row["n_clicks"] == 0


def test_blocks_are_capped_and_hum_clicks_ignored(lc):
    ev = clicks_for(lc, T0, T0 + 3600, 0.0) + [{"t": T0 + 5, "conf": True, "hum": True}]
    b = lc.trusted_blocks(minutes(60), ev, max_blocks=2)
    assert len(b) == 2 and all(t1 - t0 <= lc.MAX_BLOCK_MIN * 60 for t0, t1, _ in b)
    assert lc.trusted_blocks(minutes(3), ev, 6) == []                  # shorter than 5 minutes


def test_days_find_the_offset_and_lock_after_three(lc, tmp_path, monkeypatch):
    stub_decode(lc, monkeypatch, -0.010)
    arch = tmp_path / "archive"
    arch.mkdir()
    for k, day in enumerate(("20261210", "20261211", "20261212")):
        start = T0 + k * 86400
        (arch / f"minutes-{day}.jsonl").write_text("".join(json.dumps(m) + "\n" for m in minutes(10, start=start)))
        (arch / f"events-{day}.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in clicks_for(lc, start, start + 600, -0.010)))
    a = type("A", (), {"state_dir": str(tmp_path), "days": 14, "max_blocks": 6})()
    assert lc.cmd_run(a, source=Src(), home=HOME, today="20261213") == 0
    rows = [json.loads(x) for x in (tmp_path / "lag_calib.jsonl").read_text().splitlines()]
    assert [r["day"] for r in rows] == ["20261210", "20261211", "20261212"]
    assert all(r["fitted"] and abs(r["lag_ms"] + 10) < 1.0 for r in rows)
    p = json.loads((tmp_path / "lag_calib.json").read_text())
    assert p["locked"] and abs(p["lag_ms"] + 10) < 1.0 and p["days_with_clicks"] == 3
    lag, info = lc.load_locked(str(tmp_path))
    assert abs(lag + 0.010) < 0.001 and info["locked"]
    text = (tmp_path / "lag_calib.jsonl").read_text() + json.dumps(p)
    assert "35.0" not in text and "-80.0" not in text
    # a second run does nothing new
    assert lc.cmd_run(a, source=Src(), home=HOME, today="20261213") == 0
    assert len((tmp_path / "lag_calib.jsonl").read_text().splitlines()) == 3


def test_two_days_are_not_enough_to_lock(lc):
    h = np.zeros(101, int)
    h[40] = 50
    h += 2
    rows = [{"day": d, "n_clicks": 100, "hist": {"counts": h.tolist()}} for d in ("a", "b")]
    p = lc.pooled(rows)
    assert p["fitted"] and not p["locked"]
