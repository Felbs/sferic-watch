"""The live lightning page's server side (tools/storm_panel.py): the click <-> flash matcher and its chance rate, the
GLM ring summary and distance bins, the events tail, privacy of every JSON response, and a real server on a free
port serving the page and each endpoint from a temporary state dir. No network: the GLM source and the map outline
fetch are stand-ins. All positions here are synthetic."""
import importlib.util
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def sp():
    spec = importlib.util.spec_from_file_location("storm_panel_t", os.path.join(ROOT, "tools", "storm_panel.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------ matcher

def test_matcher_finds_true_pairs_and_measures_chance(sp):
    """Clicks made from flashes with the lag model line up; random clicks only at the chance rate the control
    shifts measure; the corrected share recovers the true share."""
    rng = np.random.default_rng(1)
    T = 1800.0
    grp_t = np.sort(rng.uniform(0, T, 600))                  # 600 groups in 30 min (0.33/s)
    grp_d = rng.uniform(200, 2000, len(grp_t))
    grp_f = np.arange(len(grp_t))
    true = rng.choice(len(grp_t), 60, replace=False)
    lag = 0.004
    ev_true = grp_t[true] + lag + grp_d[true] / sp.V_KM_S + rng.normal(0, 0.002, len(true))
    ev_noise = rng.uniform(0, T, 140)
    ev = np.sort(np.concatenate([ev_true, ev_noise]))
    m = sp.match_clicks(ev, grp_t, grp_d, grp_f, lag=lag)
    assert m["n"] == 200
    expect_chance = 140 * 2 * sp.MATCH_W_S * len(grp_t) / T    # about 1.6 for the noise clicks
    assert m["obs"] >= 58 and m["obs"] <= 60 + 3 * expect_chance + 3
    assert 0 <= m["chance"] < 3 * expect_chance + 3              # the shifted controls see only luck
    assert m["excess"] == pytest.approx(m["obs"] - m["chance"], abs=0.02)
    assert m["share_corrected"] == pytest.approx(0.3, abs=0.04)
    # the matched flash of a true click is its own group's flash, within the window
    hit = {round(float(ev[i]), 6): int(f) for i, f in zip(m["idx"], m["flash"])}
    k = int(true[0])
    t0 = round(float(ev_true[0]), 6)
    assert hit.get(t0) == grp_f[k] and np.all(np.abs(m["resid_s"]) <= sp.MATCH_W_S)


def test_matcher_pure_noise_is_all_chance(sp):
    rng = np.random.default_rng(5)
    grp_t = np.sort(rng.uniform(0, 1800, 3000))
    ev = np.sort(rng.uniform(100, 1700, 300))
    m = sp.match_clicks(ev, grp_t, np.full(3000, 1000.0), np.arange(3000))
    assert m["obs"] > 0 and abs(m["obs"] - m["chance"]) < 4 * np.sqrt(m["chance"] + 1)
    assert abs(m["share_corrected"]) < 0.1


def test_matcher_eligible_and_empty(sp):
    m = sp.match_clicks([10.0, 20.0], [10.0], [0.0], [7], lag=0.0, eligible=[False, True])
    assert m["n"] == 1 and m["obs"] == 0 and list(m["idx"]) == [0] and list(m["flash"]) == [7]   # provisional
    e = sp.match_clicks([], [1.0], [1.0], [1])
    assert e["n"] == 0 and e["share"] is None


def test_lag_histogram_and_fit(sp):
    rng = np.random.default_rng(3)
    grp_t = np.sort(rng.uniform(0, 1800, 800))
    grp_d = rng.uniform(0, 2000, 800)
    pick = rng.choice(800, 120, replace=False)
    ev = np.concatenate([grp_t[pick] - 0.011 + grp_d[pick] / sp.V_KM_S + rng.normal(0, 0.001, 120),
                         rng.uniform(0, 1800, 200)])
    h = sp.lag_histogram(ev, grp_t, grp_d)
    assert len(h) == 101 and h.sum() > 120
    lag, z, used = sp.fit_lag(h)
    assert used and lag == pytest.approx(-0.011, abs=0.0015) and z > 6
    lag0, _, used0 = sp.fit_lag(np.ones(101, int))                  # flat: keep the prior
    assert not used0 and lag0 == sp.LAG_PRIOR_S
    assert sp.make_shifts().tolist() == sp.make_shifts().tolist() and (np.abs(sp.make_shifts()) >= 5).all()


def test_fit_lag_ignores_the_edge_of_a_one_sided_plateau(sp):
    """Live data once gave ~6 per bin from -50 to -9 ms and ~2 from -8 to +50 ms (a flash's later groups pair with
    the click). The edge of that step is not a timing peak: the fit must keep the prior."""
    rng = np.random.default_rng(11)
    lags = np.arange(-50, 51)
    h = rng.poisson(np.where(lags <= -9, 6.0, 2.0))
    lag, z, used = sp.fit_lag(h)
    assert not used and lag == sp.LAG_PRIOR_S
    h2 = h.copy()
    h2[48:53] += 25                                                  # a real spike on top still counts
    lag2, _, used2 = sp.fit_lag(h2)
    assert used2 and lag2 == pytest.approx(0.0, abs=0.0015)


def test_first_groups_keeps_one_group_per_flash(sp):
    t, d = sp.first_groups([5.0, 1.0, 3.0, 2.0, 9.0], [10.0, 11.0, 12.0, 13.0, 14.0], [7, 7, 7, 8, 9])
    assert sorted(zip(t.tolist(), d.tolist())) == [(1.0, 11.0), (2.0, 13.0), (9.0, 14.0)]
    t0, d0 = sp.first_groups([], [], [])
    assert len(t0) == 0 and len(d0) == 0


# ------------------------------------------------------------------------------------------------ GLM summary

def _flashes(dist, n=None):
    d = np.asarray(dist, float)
    n = len(d)
    return {"id": np.arange(1, n + 1), "t": np.linspace(1000, 1500, n), "t_last": np.linspace(1000, 1500, n) + 0.3,
            "lat": np.zeros(n), "lon": np.zeros(n), "energy_J": np.full(n, 1e-13), "area_km2": np.full(n, 400.0),
            "quality": np.zeros(n, int), "n_groups": np.full(n, 10), "span_km": np.full(n, 20.0), "dist_km": d}


def test_ring_counts_and_bins(sp):
    r = sp.ring_counts([100, 499, 500, 900, 1500, 2500, 3999, 4000, 9000], minutes=3.0)
    assert [x["ring"] for x in r] == ["0-500 km", "500-1000 km", "1000-2000 km", "2000-4000 km", "over 4000 km"]
    assert [x["n"] for x in r] == [2, 2, 1, 2, 2]
    assert r[0]["per_min"] == pytest.approx(0.67, abs=0.01) and r[0]["heard_share"] == 0.87
    assert sp.dist_bin(120) == "0-250 km" and sp.dist_bin(260) == "250-500 km" and sp.dist_bin(1999) == "1000-2000 km"
    assert sp.dist_bin(4500) == "over 4000 km" and sp.dist_bin(float("nan")) is None


def test_glm_summary_biggest_and_mega(sp):
    fl = _flashes([300, 800, 1200, 5000])
    fl["area_km2"][2] = 5000.0
    fl["t_last"][1] = fl["t"][1] + 2.5
    fl["span_km"][3] = 180.0
    fl["quality"][0] = 5
    s = sp.glm_summary(fl, now=1500.0, minutes=10.0, home_known=True)
    assert s["n_flashes"] == 4 and s["nearest"] == "250-500 km"
    assert s["biggest"]["area"]["id"] == 3 and s["biggest"]["area"]["bin"] == "1000-2000 km"
    assert s["biggest"]["duration"]["id"] == 2 and s["biggest"]["span"]["id"] == 4
    assert {m["id"] for m in s["mega"]} == {1, 4} and s["n_mega"] == 2
    no_home = sp.glm_summary(fl, now=1500.0, minutes=10.0, home_known=False)
    assert no_home["rings"] is None and no_home["biggest"]["area"]["bin"] is None
    assert "dist_km" not in json.dumps(sp._clean(s))


# ------------------------------------------------------------------------------------------------ events tail

def test_event_tail_follows_appends_and_rotation(sp, tmp_path):
    p = tmp_path / "events.jsonl"
    row = lambda t, **k: json.dumps({"t": t, "peak_db": 12.0, "width_us": 50.0, "conf": True, "coinc_hi": False,
                                     "hum": False, **k}) + "\n"
    p.write_text(row(100.0) + row(101.0))
    tail = sp.EventTail(p)
    assert [r[0] for r in tail.poll()] == [100.0, 101.0] and tail.poll()[0][3] == sp.F_CONF
    with open(p, "a") as f:
        f.write(row(102.0, coinc_hi=True, hum=True) + '{"t": 103')          # a torn last line waits
    rows = tail.poll()
    assert [r[0] for r in rows] == [100.0, 101.0, 102.0] and rows[-1][3] == sp.F_CONF | sp.F_COINC | sp.F_HUM
    with open(p, "a") as f:
        f.write('.0, "peak_db": 11}\n')
    assert tail.poll()[-1][0] == 103.0
    os.replace(p, tmp_path / "old.jsonl")                                  # midnight rotation
    p.write_text(row(200.0))
    assert tail.poll()[-1][0] == 200.0
    pl = sp.events_payload(tail.poll(), since=101.5, state={"chain": {"delay_s_median": 68.4}}, now=210.0)
    assert [r[0] for r in pl["ev"]] == [102.0, 103.0, 200.0] and pl["delay_s"] == pytest.approx(138.4)


# ------------------------------------------------------------------------------------------------ a real server

HOME = (41.2345, -87.6543)          # synthetic station for the tests


class FakeSource:
    """Stands in for glm_check.NoaaSource: no files (no network)."""

    def list(self, sat, w0, w1):
        return []

    def get(self, sat, key):
        raise AssertionError("no fetch expected")


class FakeBasemap:
    def get(self):
        return json.dumps({"status": "ok", "land": [[0, 0, 1, 0, 1, 1, 0, 0]], "states": []}).encode()


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _state_dir(tmp_path):
    sd = tmp_path / "state"
    sd.mkdir()
    now = time.time()
    mins = []
    for k in range(5):
        t = now - 400 + 60 * k
        mins.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)), "t": t, "dur_s": 60.0,
                     "n_events": 30, "rate_per_min": 30.0 + k, "rate_open_per_min": 40.0, "conf_per_min": 5.0,
                     "v2_per_min": 4.0, "v2_chance_per_min": 0.01, "hum_frac": 1.0, "gated_frac": 0.3,
                     "comb_share": 0.2, "comb_chance": 0.144, "periodic_share": 0.03, "periodic_z": 1.0,
                     "trusted": False, "untrusted_because": ["gated_frac"],
                     "health": {"floor_dbfs": -74.0, "naa_db": 21.0, "naa_dbfs": -61.0}})
    (sd / "minutes.jsonl").write_text("".join(json.dumps(m) + "\n" for m in mins))
    ev = [{"utc": "x", "t": now - 200 + 0.5 * i, "peak_db": 12.0 + i % 5, "conf": i % 3 == 0, "coinc_hi": i % 4 == 0,
           "hum": True, "width_us": 48.0, "floor_dbfs": -75.0} for i in range(50)]
    (sd / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
    state = {"status": "running", "heartbeat_t": now, "heartbeat_utc": "x", "uptime_s": 100.0,
             "radio": {"stats": {"state": "streaming"}, "ring_fill": 0.0},
             "chain": {"delay_s_median": 68.0, "minutes": 5},
             "alert": {"level": 0, "name": "quiet", "stat_per_min": 3.0, "baseline_per_min": 8.0, "ratio": 0.37,
                       "baseline_source": "rolling_6h"},
             "last_minute": mins[-1], "disk": {"free_gb": 10.0}}
    (sd / "state.json").write_text(json.dumps(state))
    station = tmp_path / "station.json"
    station.write_text(json.dumps({"lat": HOME[0], "lon": HOME[1]}))
    return sd, station


def _numbers(o):
    """Every number anywhere in a JSON document (strings are scanned for decimals too)."""
    if isinstance(o, bool) or o is None:
        return []
    if isinstance(o, (int, float)):
        return [float(o)]
    if isinstance(o, str):
        import re
        return [float(x) for x in re.findall(r"-?\d+\.\d+", o)]
    if isinstance(o, dict):
        return [v for k, x in o.items() for v in _numbers(k) + _numbers(x)]
    if isinstance(o, list):
        return [v for x in o for v in _numbers(x)]
    return []


def _get(port, path):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_server_serves_page_and_every_endpoint_without_leaking_home(sp, tmp_path):
    sd, station = _state_dir(tmp_path)
    port = _free_port()
    srv = sp.make_server(port, sd, live=str(sd), source=FakeSource(), basemap=FakeBasemap(),
                         home_path=str(station))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        assert srv.server_address[0] == "127.0.0.1"
        code, page = _get(port, "/")
        assert code == 200 and page.count(b"sw-trust") == 1 and b"learn-data" in page
        code, body = _get(port, "/storm.json")
        storm = json.loads(body)
        assert code == 200 and storm["session"] == "live" and len(storm["legs"]) == 5
        assert storm["live"]["replay_delay_s"] == pytest.approx(138.0) and storm["legs"][-1]["naa_dbfs"] == -61.0
        code, body = _get(port, "/events.json")
        evs = json.loads(body)
        assert code == 200 and evs["available"] and len(evs["ev"]) == 50
        code, body = _get(port, "/glm.json?after=0")
        glm = json.loads(body)
        assert code == 200 and glm["home_known"] and glm["sat"] == "GOES-19" and glm["flashes"] == []
        code, body = _get(port, "/basemap.json")
        assert code == 200 and json.loads(body)["status"] == "ok"
        code, body = _get(port, "/snip.json?kind=0")
        assert code == 200 and json.loads(body)["available"] is False
        assert _get(port, "/nope")[0] == 404 and _get(port, "/storm.json?x=1")[0] == 404
        # privacy: no response but /home.json carries the station position, in any rounding
        assert b"41.23" not in page and b"87.65" not in page
        for p in ("/storm.json", "/events.json", "/glm.json", "/basemap.json", "/snip.json"):
            for v in _numbers(json.loads(_get(port, p)[1])):
                assert abs(abs(v) - HOME[0]) > 0.05 and abs(abs(v) - abs(HOME[1])) > 0.05, (p, v)
        code, body = _get(port, "/home.json")
        assert json.loads(body)["home"] == {"lat": 41.23, "lon": -87.65}
    finally:
        srv.shutdown()
        srv.server_close()
        if srv.glm_feed:
            srv.glm_feed.stop()


def test_server_hide_home_and_session_mode(sp, tmp_path):
    sd, station = _state_dir(tmp_path)
    port = _free_port()
    srv = sp.make_server(port, sd, live=str(sd), show_home=False, glm=False, basemap=FakeBasemap(),
                         home_path=str(station))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert json.loads(_get(port, "/home.json")[1])["home"] is None
        assert json.loads(_get(port, "/glm.json")[1])["status"] == "off"
    finally:
        srv.shutdown()
        srv.server_close()
    port = _free_port()
    srv = sp.make_server(port, tmp_path, live=None, basemap=FakeBasemap())       # session mode: an empty folder
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        d = json.loads(_get(port, "/storm.json")[1])
        assert d["legs"] == [] and d["alert"] is None
        assert json.loads(_get(port, "/events.json")[1])["available"] is False
        assert json.loads(_get(port, "/home.json")[1])["home"] is None
    finally:
        srv.shutdown()
        srv.server_close()


def test_feed_step_with_a_stand_in_source(sp, tmp_path, monkeypatch):
    """GlmFeed.step fetches listed files, decodes them (decode stubbed), and the payload carries flashes without
    distances, the ring summary, and a matcher result for the clicks."""
    now = 10_000.0

    class Src:
        def list(self, sat, w0, w1):
            if sat != 19:
                return []                                   # the second satellite has nothing here
            return [(f"k{i}", now - 20 * (i + 1)) for i in range(5)]

        def get(self, sat, key):
            return key.encode()

    def fake_decode(data, sat, home=None, cap_km=2000.0, sats=None):
        i = int(data.decode()[1:])
        t0 = now - 20 * (i + 1)
        fl = _flashes([600.0 + 100 * i, 3000.0])
        fl["t"] = np.array([t0 + 1, t0 + 5])
        fl["t_last"] = fl["t"] + 0.2
        del fl["id"]
        return {"flash": fl, "group": {"t": fl["t"].copy(), "dist_km": np.array([600.0 + 100 * i, 1900.0]),
                                       "flash": np.array([0, 1])}}
    monkeypatch.setattr(sp, "decode_glm", fake_decode)
    tail = sp.EventTail(tmp_path / "events.jsonl")
    (tmp_path / "events.jsonl").write_text(json.dumps({"t": now - 20 * 3 + 1 + 800 / sp.V_KM_S, "peak_db": 15,
                                                       "conf": True, "coinc_hi": True, "hum": False}) + "\n")
    feed = sp.GlmFeed(source=Src(), home=HOME, events=tail)
    feed.step(now=now)
    p = sp._clean(feed.payload(after=0, now=now))
    assert p["status"] == "ok" and p["files"] == 5 and len(p["flashes"]) == 10 and p["sats"] == "GOES-19 + GOES-18"
    assert p["summary"]["rings"][1]["n"] == 4 and p["summary"]["rings"][2]["n"] == 1 and p["summary"]["nearest"] == "500-1000 km"
    assert p["match"]["recent"] and p["match"]["recent"][0]["bin"] == "500-1000 km"
    assert "41.23" not in json.dumps(p) and "dist_km" not in json.dumps(p)
    assert feed.payload(after=p["seq"], now=now)["flashes"] == []


ALLOWED_BINS = {None, "0-250 km", "250-500 km", "500-1000 km", "1000-2000 km", "2000-4000 km", "over 4000 km"}


def _populated_server(sp, tmp_path, monkeypatch, show_home):
    """A live server whose GLM feed holds one synthetic file: flashes a few hundred km from HOME, one of them lined
    up with a click in events.jsonl."""
    sd, station = _state_dir(tmp_path)
    now = time.time()
    t0 = now - 200.0
    lat = np.array([HOME[0] + 2.7, HOME[0] - 3.1, HOME[0] + 0.4])           # ~300, ~345 and ~560 km away
    lon = np.array([HOME[1] + 0.3, HOME[1] + 0.5, HOME[1] + 6.7])
    d = np.array([300.0, 345.0, 560.0])

    def fake_decode(data, sat, home=None, cap_km=2000.0, sats=None):
        n = 3
        ft = t0 + np.array([1.0, 3.0, 6.0])
        fl = {"t": ft, "t_last": ft + 0.4, "lat": lat, "lon": lon, "energy_J": np.full(n, 2e-13),
              "area_km2": np.array([300.0, 900.0, 5000.0]), "quality": np.array([0, 0, 5]),
              "n_groups": np.full(n, 4), "span_km": np.array([20.0, 40.0, 150.0]), "dist_km": d}
        return {"flash": fl, "group": {"t": ft.copy(), "dist_km": d.copy(), "flash": np.arange(n)}}

    class Src:
        def list(self, sat, w0, w1):
            return [(f"f{k}", now - 20 * k) for k in range(1, 15)] if sat == 19 else []

        def get(self, sat, key):
            return b"x"
    monkeypatch.setattr(sp, "decode_glm", fake_decode)
    with open(sd / "events.jsonl", "a") as f:
        f.write(json.dumps({"t": t0 + 1.0 + 300.0 / sp.V_KM_S, "peak_db": 18.0, "conf": True, "coinc_hi": True,
                            "hum": False}) + "\n")
    port = _free_port()
    srv = sp.make_server(port, sd, live=str(sd), source=Src(), basemap=FakeBasemap(), home_path=str(station),
                         show_home=show_home)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    srv.glm_feed.step(now=now)
    srv.glm_feed.last_poll = time.time()                  # the feed thread need not fetch again
    return srv, port


def _check_no_home_in_glm(glm):
    """No number in /glm.json near the station, no distance key, and only wide bins."""
    for v in _numbers(glm):
        assert abs(abs(v) - HOME[0]) > 0.05 and abs(abs(v) - abs(HOME[1])) > 0.05, v
    text = json.dumps(glm)
    assert "dist_km" not in text and "dist" not in [k for k in glm]
    s = glm["summary"] or {}
    bins = [x.get("bin") for x in list((s.get("biggest") or {}).values()) + list(s.get("mega") or [])]
    bins += [r.get("bin") for r in ((glm.get("match") or {}).get("recent") or [])]
    assert set(bins) <= ALLOWED_BINS


def test_server_glm_populated_never_leaks_home(sp, tmp_path, monkeypatch):
    srv, port = _populated_server(sp, tmp_path, monkeypatch, show_home=True)
    try:
        glm = json.loads(_get(port, "/glm.json?after=0")[1])
        assert glm["flashes"] and glm["summary"]["rings"] and glm["match"]["recent"]
        assert glm["match"]["recent"][0]["bin"] == "250-500 km"
        _check_no_home_in_glm(glm)
        assert _get(port, "/glm.json?after=nan")[0] == 200 and _get(port, "/glm.json?after=inf")[0] == 200
        assert _get(port, "/snip.json?kind=inf")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()
        srv.glm_feed.stop()


def test_server_hide_home_redacts_glm(sp, tmp_path, monkeypatch):
    srv, port = _populated_server(sp, tmp_path, monkeypatch, show_home=False)
    try:
        assert json.loads(_get(port, "/home.json")[1])["home"] is None
        glm = json.loads(_get(port, "/glm.json?after=0")[1])
        assert glm["flashes"] and glm["sun_at_home"] is None and glm["home_hidden"] is True
        s = glm["summary"]
        assert s["rings"] is None and s["nearest"] is None and s["nearest_10min"] is None
        assert all(v["bin"] is None for v in s["biggest"].values()) and all(v["bin"] is None for v in s["mega"])
        assert glm["match"]["recent"] and all("flash_id" not in r and "bin" not in r for r in glm["match"]["recent"])
        _check_no_home_in_glm(glm)
    finally:
        srv.shutdown()
        srv.server_close()
        srv.glm_feed.stop()


def test_decode_keeps_only_the_flashes_this_satellite_owns(sp):
    """With both satellites in use, a file keeps only the flashes nearer to its own satellite (and their groups)."""
    import io as _io
    h5py = pytest.importorskip("h5py")
    gf = sp._glm_fetch()
    f = {"t": np.array([1.0, 2.0]), "t_last": np.array([1.1, 2.1]), "lat": np.array([30.0, 30.0]),
         "lon": np.array([-80.0, -120.0]), "energy_J": np.ones(2), "area_m2": np.ones(2), "quality": np.zeros(2, int),
         "uid": np.array([5, 6])}
    g = {"t": np.array([1.0, 2.0, 2.01]), "lat": np.array([30.0, 30.0, 30.0]), "lon": np.array([-80.0, -120.0, -120.0]),
         "energy_J": np.ones(3), "area_m2": np.ones(3), "quality": np.zeros(3, int), "parent_uid": np.array([5, 6, 6])}

    def fake_read(_buf, _sat):
        return {"flash": dict(f), "group": dict(g), "cov0": 0.0, "cov1": 20.0}
    old = gf.read_glm
    gf.read_glm = fake_read
    try:
        e = sp.decode_glm(b"", 19, home=(30.0, -85.0), cap_km=5000.0, sats=[19, 18])
        w = sp.decode_glm(b"", 18, home=(30.0, -85.0), cap_km=5000.0, sats=[19, 18])
        alone = sp.decode_glm(b"", 18, home=(30.0, -85.0), cap_km=5000.0, sats=[18])
    finally:
        gf.read_glm = old
    assert e["flash"]["lon"].tolist() == [-80.0] and len(e["group"]["t"]) == 1
    assert w["flash"]["lon"].tolist() == [-120.0] and len(w["group"]["t"]) == 2
    assert len(alone["flash"]["t"]) == 2


def test_feed_uses_a_locked_night_calibration_as_its_default(sp, tmp_path):
    (tmp_path / "events.jsonl").write_text("")
    feed = sp.GlmFeed(source=FakeSource(), home=HOME, events=sp.EventTail(tmp_path / "events.jsonl"))
    assert feed._calibration() == (sp.LAG_PRIOR_S, None)
    (tmp_path / "lag_calib.json").write_text(json.dumps({"lag_ms": -9.6, "z": 12.0, "locked": False,
                                                         "days_with_clicks": 2, "n_clicks": 300}))
    assert feed._calibration()[0] == sp.LAG_PRIOR_S                 # not locked: still the default
    import os as _os
    (tmp_path / "lag_calib.json").write_text(json.dumps({"lag_ms": -9.6, "z": 12.0, "locked": True,
                                                         "days_with_clicks": 4, "n_clicks": 900}))
    _os.utime(tmp_path / "lag_calib.json", (1, 2))
    lag, info = feed._calibration()
    assert lag == pytest.approx(-0.0096) and info["days_with_clicks"] == 4
