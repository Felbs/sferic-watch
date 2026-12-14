"""Tests for sferic_watch/glm_check.py on CANNED satellite files built in memory: no network, no real station file,
no real alert history. The "home" used here is a made-up point."""
import io
import json

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from sferic_watch import glm_check as gc  # noqa: E402

HOME = (10.0, -70.0)                        # made up
T = 1_796_400_000.0                         # an alert time (a whole 20 s)
DEG_KM = 111.195


def glm_bytes(lats, lons, packed=False):
    """A minimal GLM L2 LCFA file: flash_lat / flash_lon (float32, or packed int16 with scale and offset)."""
    bio = io.BytesIO()
    with h5py.File(bio, "w") as f:
        if packed:
            for name, v in (("flash_lat", lats), ("flash_lon", lons)):
                d = f.create_dataset(name, data=np.round((np.asarray(v) + 200.0) / 0.01).astype(np.int16))
                d.attrs["scale_factor"] = np.float32(0.01)
                d.attrs["add_offset"] = np.float32(-200.0)
        else:
            f.create_dataset("flash_lat", data=np.asarray(lats, np.float32))
            f.create_dataset("flash_lon", data=np.asarray(lons, np.float32))
    return bio.getvalue()


def key_for(ts):
    import datetime as dt
    d = dt.datetime.fromtimestamp(ts, dt.timezone.utc)
    return f"GLM-L2-LCFA/{d:%Y/%j/%H}/OR_GLM-L2-LCFA_G19_s{d:%Y%j%H%M%S}0_e{d:%Y%j%H%M%S}0_c0.nc"


class FakeSource:
    """Serves one canned file per 20 s slot. ``per_file(ts)`` -> list of distances (km, due north of HOME) of the
    flashes in the file that starts at ts; ``missing(ts)`` -> True when the bucket does not have that file."""

    def __init__(self, per_file, missing=lambda ts: False, broken=lambda ts: False, down=False):
        self.per_file, self.missing, self.broken, self.down = per_file, missing, broken, down
        self.gets, self.sats = 0, set()

    def list(self, sat, w0, w1):
        if self.down:
            raise gc.SourceError("NOAA bucket not reachable (test)")
        self.sats.add(sat)
        ts = np.arange(np.ceil(w0 / 20) * 20, w1, 20)
        return [(key_for(t), float(t)) for t in ts if not self.missing(t)]

    def get(self, sat, key):
        self.gets += 1
        ts = gc.key_start(key)
        if self.broken(ts):
            return b"not an hdf5 file"
        km = np.asarray(self.per_file(ts), float)
        return glm_bytes(HOME[0] + km / DEG_KM, np.full(km.size, HOME[1]))


def rise(t=T, frm="quiet", to="storm"):
    return {"utc": gc.iso(t), "t": t, "from": frm, "to": to, "ratio": 8.0}


def storm_source(near_km=300.0, per_file_alert=4, per_file_ref=0, **kw):
    """Far lightning (3000 km) all the time; near lightning only in the 20 minutes round the alert."""
    def per_file(ts):
        n = per_file_alert if T - gc.PRE_S <= ts < T + gc.POST_S else per_file_ref
        return [3000.0] * 5 + [near_km] * n
    return FakeSource(per_file, **kw)


# ---------------------------------------------------------------- pieces

def test_key_time_and_window_slots():
    assert gc.key_start("GLM-L2-LCFA/2026/338/21/OR_GLM-L2-LCFA_G19_s20263382100200_e20263382100400_c1.nc") == \
        1796418020.0                                                     # 2026-12-04 21:00:20 UTC
    assert gc.key_start(key_for(T)) == T and gc.key_start("something else") is None
    assert gc.window_slots(T - 900, T + 300) == (T - 900, T + 300, 60)
    assert gc.window_slots(T - 900 + 3, T + 300 + 3) == (T - 900, T + 320, 61)


def test_flash_positions_plain_packed_and_broken():
    lat, lon = gc.flash_positions(glm_bytes([1.0, 2.0], [-70.0, -71.0]))
    assert np.allclose(lat, [1, 2]) and np.allclose(lon, [-70, -71])
    lat, lon = gc.flash_positions(glm_bytes([12.34], [-70.5], packed=True))
    assert abs(lat[0] - 12.34) < 0.011 and abs(lon[0] + 70.5) < 0.011
    assert gc.flash_positions(glm_bytes([], []))[0].size == 0
    with pytest.raises(OSError):
        gc.flash_positions(b"junk")


def test_distance_rings_and_nearest_bucket():
    d = gc.dist_km(HOME, [HOME[0] + 1.0, HOME[0], -HOME[0]], [HOME[1], HOME[1] + 180.0, HOME[1] + 180.0])
    assert abs(d[0] - DEG_KM) < 0.5 and abs(d[1] - (180 - 2 * HOME[0]) * DEG_KM) < 5 and abs(d[2] - 180 * DEG_KM) < 5
    assert [gc.nearest_bucket(x) for x in (None, 3.0, 249.9, 250.0, 999.0, 3999.0, 9000.0)] == \
        [None, "0-250 km", "0-250 km", "250-500 km", "500-1000 km", "2000-4000 km", "over 4000 km"]


def test_satellite_choice_by_view():
    assert gc.pick_satellite((35.0, -90.0)) == 19 and gc.pick_satellite((40.0, -125.0)) == 18
    assert gc.pick_satellite((48.0, 11.0)) is None and gc.pick_satellite((70.0, -75.0)) is None


def test_load_home_from_private_file(tmp_path, monkeypatch):
    p = tmp_path / "station.json"
    p.write_text(json.dumps({"lat": 10.0, "lon": -70.0, "note": "made up"}))
    assert gc.load_home(str(p)) == (10.0, -70.0)
    monkeypatch.setenv("SFERIC_STATION", str(p))
    assert gc.load_home() == (10.0, -70.0)
    p.write_text("{}")
    assert gc.load_home() is None and gc.load_home(str(tmp_path / "none.json")) is None


def test_reference_window_avoids_other_episodes():
    rows = [rise(T)]
    w = gc.windows_for(rows[0], rows)
    assert w["alert"] == (T - 900, T + 300) and w["reference"] == (T - 3600 - 1200, T - 3600) and w["reference_quiet"]
    # an earlier episode exactly where the reference would be: the reference moves in front of it
    rows = [rise(T - 5400, to="active"), {**rise(T - 3000, "active", "quiet")}, rise(T)]
    w = gc.windows_for(rows[2], rows)
    assert w["reference"][1] <= T - 5400 - 900 and w["reference_quiet"]
    # a second step of the same episode uses the time before the episode began, not before the step
    rows = [rise(T - 1000, to="active"), rise(T, "active", "severe")]
    assert gc.windows_for(rows[1], rows)["reference"][1] == T - 1000 - 3600
    # nothing quiet in reach: said so
    rows = [rise(T - 86400, to="active"), {**rise(T - 600, "active", "quiet")}, rise(T)]
    assert gc.windows_for(rows[2], rows)["reference_quiet"] is False


# ---------------------------------------------------------------- verdicts

def test_confirmed_with_counts_by_ring_and_no_position_in_the_row():
    src = storm_source(near_km=300.0, per_file_alert=4)
    row = rise()
    res = gc.check_alert(row, [row], src, HOME, now=T + 3600)
    assert res["status"] == "done"
    r = res["row"]
    assert r["verdict"] == "confirmed" and r["confirmed_ring_km"] == 500 and r["satellite"] == "GOES-19 + GOES-18"
    assert r["alert"]["within_km"] == {"500": 240, "1000": 240, "2000": 240, "4000": 540}
    assert r["reference"]["within_km"] == {"500": 0, "1000": 0, "2000": 0, "4000": 300}
    assert r["alert"]["files"] == r["alert"]["files_expected"] == 120 and r["nearest_flash"] == "250-500 km"
    assert r["per_min_within_1000km"] == [12.0, 0.0] and src.sats == {19, 18}
    text = json.dumps(r)
    assert "nearest_km" not in text and "lat" not in text and "lon" not in text
    assert str(HOME[0]) not in text and str(HOME[1]) not in text


def test_confirmed_in_the_outer_ring_needs_more_flashes():
    row = rise()
    r = gc.check_alert(row, [row], storm_source(near_km=1500.0, per_file_alert=1), HOME, now=T + 3600)["row"]
    assert r["verdict"] == "not_confirmed" and r["why"] == "no_rise_within_2000km"     # 3 per minute at 1500 km
    r = gc.check_alert(row, [row], storm_source(near_km=1500.0, per_file_alert=2), HOME, now=T + 3600)["row"]
    assert r["verdict"] == "confirmed" and r["confirmed_ring_km"] == 2000 and r["nearest_flash"] == "1000-2000 km"


def test_not_confirmed_when_lightning_was_there_before_too():
    row = rise()
    src = storm_source(near_km=800.0, per_file_alert=3, per_file_ref=2)
    r = gc.check_alert(row, [row], src, HOME, now=T + 3600)["row"]
    assert r["verdict"] == "not_confirmed" and r["why"] == "lightning_present_no_rise"
    assert r["alert"]["within_km"]["1000"] == 180 and r["reference"]["within_km"]["1000"] == 120


def test_not_confirmed_when_only_far_lightning():
    row = rise()
    r = gc.check_alert(row, [row], storm_source(per_file_alert=0), HOME, now=T + 3600)["row"]
    assert r["verdict"] == "not_confirmed" and r["why"] == "no_rise_within_2000km"
    assert r["nearest_flash"] == "2000-4000 km"


def test_pending_before_the_window_is_over_and_while_files_are_missing():
    row = rise()
    src = storm_source()
    res = gc.check_alert(row, [row], src, HOME, now=T + gc.POST_S + 30)
    assert res["status"] == "pending" and src.gets == 0                 # did not even ask
    late = storm_source(missing=lambda ts: ts >= T)                     # the last 5 minutes are not published yet
    res = gc.check_alert(row, [row], late, HOME, now=T + 600)
    assert res["status"] == "pending" and "90 of 120" in res["why"]


def test_unknown_when_files_never_came_or_home_is_not_covered():
    row = rise()
    gone = storm_source(missing=lambda ts: ts >= T - 600)
    r = gc.check_alert(row, [row], gone, HOME, now=T + 7 * 3600)["row"]
    assert r["verdict"] == "unknown" and r["why"] == "no_satellite_data" and r["alert"]["files"] == 30
    noref = storm_source(missing=lambda ts: ts < T - 3000)
    r = gc.check_alert(row, [row], noref, HOME, now=T + 3600)["row"]
    assert r["verdict"] == "unknown" and r["why"] == "no_reference_data"
    r = gc.check_alert(row, [row], storm_source(), (48.0, 11.0), now=T + 3600)["row"]
    assert r["verdict"] == "unknown" and r["why"] == "outside_coverage"
    r = gc.check_alert(row, [row], storm_source(), None, now=T + 3600)["row"]
    assert r["verdict"] == "unknown" and r["why"] == "no_home_position"


def test_a_few_broken_files_are_tolerated_as_missing():
    row = rise()
    src = storm_source(broken=lambda ts: T - 100 <= ts < T)             # 5 of 60
    r = gc.check_alert(row, [row], src, HOME, now=T + 3600)["row"]
    assert r["verdict"] == "confirmed" and r["alert"]["files"] == 110 and r["alert"]["within_km"]["500"] == 220


def test_unreachable_source_raises_and_writes_nothing(tmp_path):
    row = rise()
    with pytest.raises(gc.SourceError):
        gc.check_and_store(row, [row], str(tmp_path), FakeSource(lambda ts: [], down=True), HOME, now=T + 3600)
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- the verdict file

def test_verdicts_are_stored_once_and_reused_without_downloads(tmp_path):
    row = rise()
    src = storm_source()
    res = gc.check_and_store(row, [row], str(tmp_path), src, HOME, now=T + 3600)
    assert res["row"]["verdict"] == "confirmed" and src.gets == 240
    lines = (tmp_path / gc.CHECKED_NAME).read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["verdict"] == "confirmed"
    again = gc.check_and_store(row, [row], str(tmp_path), src, HOME, now=T + 7200)
    assert again.get("stored") and again["row"] == res["row"] and src.gets == 240
    gc.check_and_store(row, [row], str(tmp_path), src, HOME, now=T + 7200, recheck=True)
    assert len((tmp_path / gc.CHECKED_NAME).read_text().splitlines()) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == [gc.CHECKED_NAME]          # no cache, no temp files


def test_pending_and_missing_home_are_not_stored(tmp_path):
    row = rise()
    assert gc.check_and_store(row, [row], str(tmp_path), storm_source(), HOME, now=T + 60)["status"] == "pending"
    assert gc.check_and_store(row, [row], str(tmp_path), storm_source(), None, now=T + 3600)["row"]["why"] == \
        "no_home_position"
    assert list(tmp_path.iterdir()) == []


def test_overlapping_windows_share_downloads():
    rows = [rise(T, to="active"), rise(T + 360, "active", "storm")]
    src, cache = storm_source(), {}
    gc.check_alert(rows[0], rows, src, HOME, now=T + 3600, cache=cache)
    first = src.gets
    gc.check_alert(rows[1], rows, src, HOME, now=T + 3600, cache=cache)
    assert first == 240 and src.gets - first == 36                       # 6 new minutes; the reference is the same


# ---------------------------------------------------------------- report and command line

def test_report_lines_and_summary():
    row = rise()
    a = gc.check_alert(row, [row], storm_source(), HOME, now=T + 3600)["row"]
    b = gc.check_alert(row, [row], storm_source(per_file_alert=0), HOME, now=T + 3600)["row"]
    c = gc.check_alert({**row, "to": "severe"}, [row], storm_source(), (48.0, 11.0), now=T + 3600)["row"]
    assert "CONFIRMED within 500 km" in gc.describe(a) and "500 km: 240 (before: 0)" in gc.describe(a)
    assert "NOT CONFIRMED" in gc.describe(b) and "UNKNOWN (outside coverage)" in gc.describe(c)
    s = "\n".join(gc.summarize([a, b, c]))
    assert "rises checked: 3" in s and "confirmed by satellite: 1" in s and "not confirmed: 1" in s
    assert "storm   2 rises: 1 confirmed, 1 not confirmed, 0 unknown" in s
    assert "severe  1 rises: 0 confirmed, 0 not confirmed, 1 unknown" in s


def test_find_row_and_check_command_without_a_match(tmp_path, capsys):
    rows = [rise(T), {**rise(T + 900, "storm", "quiet")}]
    assert gc.find_row(rows, T + 40)["t"] == T and gc.find_row(rows, T + 900) is None
    assert gc.main(["check", "--t", str(T), "--state-dir", str(tmp_path)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "error"


def test_history_command_on_canned_files(tmp_path, monkeypatch, capsys):
    (tmp_path / "archive").mkdir()
    rows = [rise(T - 86400 + 40, to="active"), {**rise(T - 80000, "active", "quiet")}, rise(T)]
    (tmp_path / "archive" / "alerts-20261203.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:2]))
    (tmp_path / "alerts.jsonl").write_text(json.dumps(rows[2]) + "\n")
    monkeypatch.setattr(gc, "NoaaSource", lambda: storm_source())
    monkeypatch.setattr(gc, "load_home", lambda: HOME)
    assert gc.main(["history", "--state-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "alert rows: 3, of which rises: 2" in out and "confirmed by satellite: 1" in out
    assert "not confirmed: 1" in out and str(HOME[0]) not in out and str(HOME[1]) not in out
    assert len((tmp_path / gc.CHECKED_NAME).read_text().splitlines()) == 2
    monkeypatch.setattr(gc, "NoaaSource", lambda: FakeSource(lambda ts: [], down=True))
    assert gc.main(["history", "--state-dir", str(tmp_path)]) == 0       # all stored: no network needed
    assert gc.main(["history", "--state-dir", str(tmp_path), "--recheck", "--no-write"]) == 3
    assert "STOPPED: NOAA bucket not reachable" in capsys.readouterr().out


# ---------------------------------------------------------------- two satellites

def test_both_satellites_are_used_and_a_flash_seen_by_both_counts_once():
    assert gc.sats_for((35.0, -90.0)) == [19, 18] and gc.sats_for((40.0, -125.0)) == [18, 19]
    assert gc.sats_for((48.0, 11.0)) == []
    lon = np.array([-70.0, -100.0, -110.0, -130.0])
    m19, m18 = gc.owner_mask(19, lon, [19, 18]), gc.owner_mask(18, lon, [19, 18])
    assert m19.tolist() == [True, True, False, False] and (m19 ^ m18).all()      # every flash has one owner
    assert gc.owner_mask(18, lon, [18]).all()                                      # alone it keeps everything


class TwoSatSource(FakeSource):
    """GOES-19 sees the near storm (east), GOES-18 a western one; ``gone18`` = GOES-18 never publishes."""

    def __init__(self, gone18=False, **kw):
        super().__init__(lambda ts: [], **kw)
        self.gone18 = gone18

    def list(self, sat, w0, w1):
        if sat == 18 and self.gone18:
            self.sats.add(sat)
            return []
        return [(k.replace("_G19_", f"_G{sat}_"), t) for k, t in super().list(sat, w0, w1)]

    def get(self, sat, key):
        self.gets += 1
        ts = gc.key_start(key)
        alert = T - gc.PRE_S <= ts < T + gc.POST_S
        near = [300.0] * (4 if alert else 0)
        lat = HOME[0] + np.asarray(near, float) / DEG_KM
        lon = np.full(len(near), HOME[1])
        west = 3 if alert else 0                       # a storm far west that only GOES-18 counts
        lat = np.concatenate([lat, np.full(west, HOME[0])])
        lon = np.concatenate([lon, np.full(west, -120.0)])
        return glm_bytes(lat, lon)


def test_two_satellites_add_the_west_without_double_counting():
    row = rise()
    r = gc.check_alert(row, [row], TwoSatSource(), HOME, now=T + 3600)["row"]
    # 60 alert files per satellite; each serves 4 near + 3 western flashes, each kept by one satellite only
    assert r["verdict"] == "confirmed" and r["alert"]["within_km"]["500"] == 240
    assert r["alert"]["flashes_in_view"] == 60 * 7 and r["satellite"] == "GOES-19 + GOES-18"


def test_a_satellite_that_never_publishes_is_left_out():
    row = rise()
    src = TwoSatSource(gone18=True)
    res = gc.check_alert(row, [row], src, HOME, now=T + 600)
    assert res["status"] == "pending"                                   # still hoping for GOES-18
    r = gc.check_alert(row, [row], src, HOME, now=T + gc.POST_S + gc.SECONDARY_WAIT_S + 1)["row"]
    assert r["verdict"] == "confirmed" and r["satellite"] == "GOES-19" and r["satellites_missing"] == ["GOES-18"]
    assert r["alert"]["flashes_in_view"] == 60 * 7                      # alone, GOES-19 keeps the western flashes
