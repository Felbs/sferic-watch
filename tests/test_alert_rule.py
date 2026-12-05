"""The storm level of live-2: two-band statistic, periodic-train veto, front-end step, segment hold (synthetic
rows and synthetic IQ only; no radio, no recorded data)."""
import json
import os

import numpy as np
import pytest

from sferic_watch import io as sio
from sferic_watch import live as lv
from sferic_watch import periodic as pdc
from sferic_watch import radio as rd

import inject as inj                      # bench/inject.py (on the test path via conftest)

T0 = 1_794_621_600.0                      # 2026-11-14T02:00:00Z


# ----------------------------------------------------------------------------- periodic trains

def poisson(rng, n):
    return np.sort(rng.uniform(0.0, 60.0, n))


def merged(t, dead=0.0006):
    """The detector merges impulses under about 0.5 ms apart."""
    t = np.sort(t)
    return t[np.r_[True, np.diff(t) > dead]]


def clustered(rng, n, mean_k=4, gap_s=0.004):
    """Bursts: every parent brings a geometric number of followers a few ms apart (multi-stroke flashes)."""
    out = []
    for p in rng.uniform(0.0, 60.0, n // mean_k):
        out += list(p + np.cumsum(rng.exponential(gap_s, rng.geometric(1.0 / mean_k))))
    return np.sort(np.array(out)[:n])


def machine(rng, t0, t1, cycle_s=0.0321, pulses=4, spacing_s=0.008, jitter_s=150e-6, seen=0.9):
    """The 2026-12-04 machine: groups of four pulses about 8 ms apart (each with its own jitter), the group
    repeating exactly."""
    starts = np.arange(t0, t1, cycle_s)
    t = (starts[:, None] + (np.arange(pulses) * spacing_s + rng.normal(0, jitter_s, pulses))[None, :]
         + rng.normal(0, 30e-6, (starts.size, pulses))).ravel()
    return t[rng.random(t.size) < seen]


@pytest.mark.parametrize("n", [60, 300, 3000, 12000])
def test_poisson_and_clustered_sferics_are_not_periodic(n):
    """The null is the minute's own lag histogram next to each tooth: thousands of random events a minute put
    hundreds of chance pairs at every lag, and bursts pile pairs up at short lags, without a tooth."""
    rng = np.random.default_rng(n)
    for make in (poisson, clustered, lambda r, k: clustered(r, k, 5, 0.012)):
        for _ in range(12 if n <= 3000 else 4):
            res = pdc.train(merged(make(rng, n)))
            assert not pdc.is_periodic(res), (n, res)
            assert res["z"] < pdc.Z_MIN, (n, res)
            if n >= 1000:
                assert res["share"] < 0.06, (n, res)


def test_the_machine_is_periodic_also_under_a_busy_sky():
    rng = np.random.default_rng(1)
    for sky in (0, 200, 1500):
        res = pdc.train(merged(np.r_[machine(rng, 0.0, 60.0), poisson(rng, sky)]))
        assert pdc.is_periodic(res), (sky, res)
        assert res["share"] > 0.25 and res["z"] > 30
        assert res["period_ms"] == pytest.approx(32.1, abs=0.3) or res["period_ms"] == pytest.approx(8.0, abs=0.3)


def test_the_machines_six_ms_tail_and_a_part_minute_are_caught():
    """30 s of a plain 6.0 ms train and nothing but sparse sky in the rest of the minute."""
    rng = np.random.default_rng(2)
    tail = np.arange(10.0, 40.0, 0.006) + rng.normal(0, 40e-6, 5000)
    res = pdc.train(merged(np.r_[tail[rng.random(5000) < 0.85], poisson(rng, 150)]))
    assert pdc.is_periodic(res) and res["period_ms"] == pytest.approx(6.0, abs=0.15)
    part = pdc.train(merged(np.r_[machine(rng, 0.0, 20.0), poisson(rng, 400)]))     # the plateau's first minute
    assert pdc.is_periodic(part)


def test_mains_trains_that_survived_the_gate_are_caught():
    """120 Hz: two trains at different phases of the half cycle, each pulse seen 8 times in 10."""
    rng = np.random.default_rng(3)
    k = np.arange(0.0, 60.0, 1 / 120.0)
    t = np.r_[k + 0.0011 + rng.normal(0, 50e-6, k.size), k + 0.0048 + rng.normal(0, 50e-6, k.size)]
    res = pdc.train(merged(np.r_[t[rng.random(t.size) < 0.8], poisson(rng, 300)]))
    assert pdc.is_periodic(res) and res["period_ms"] == pytest.approx(8.33, abs=0.15)


def test_any_period_from_2_to_40_ms():
    rng = np.random.default_rng(4)
    for p_ms in (2.1, 3.7, 11.0, 25.0, 39.9):
        tr = np.arange(0.0, 60.0, p_ms / 1e3)
        tr = tr + rng.normal(0, 40e-6, tr.size)
        res = pdc.train(merged(np.r_[tr[rng.random(tr.size) < 0.9], poisson(rng, tr.size // 2)]))
        assert pdc.is_periodic(res) and res["period_ms"] == pytest.approx(p_ms, abs=0.15), (p_ms, res)


def test_a_small_train_in_a_busy_minute_and_a_sparse_minute_are_left_alone():
    rng = np.random.default_rng(5)
    tr = np.arange(0.0, 60.0, 0.008)[:300] + rng.normal(0, 40e-6, 300)             # 10 % of 3000 events
    assert not pdc.is_periodic(pdc.train(merged(np.r_[tr, poisson(rng, 2700)])))
    few = np.arange(0.0, 0.4, 0.008)                                               # 50 events: under N_MIN
    assert not pdc.is_periodic(pdc.train(few))
    assert pdc.train(np.array([1.0])) is None and pdc.train(np.zeros(0)) is None


def test_epoch_times_keep_their_resolution():
    rng = np.random.default_rng(6)
    t = merged(machine(rng, 0.0, 60.0))
    a, b = pdc.train(t), pdc.train(t + 1_796_394_000.0)
    assert a["period_ms"] == b["period_ms"] and a["share"] == pytest.approx(b["share"], abs=0.02)


def test_periodic_fields_mark_the_row():
    rng = np.random.default_rng(7)
    row = {"trusted": False, "untrusted_because": ["gated_frac"]}
    assert lv.periodic_fields(row, merged(machine(rng, 0.0, 60.0))) is True
    assert row["untrusted_because"] == ["gated_frac", "periodic"] and row["trusted"] is False
    assert row["periodic_ms"] > 2 and row["periodic_share"] >= pdc.SHARE_MIN and row["periodic_z"] >= pdc.Z_MIN
    sky = {"trusted": True, "untrusted_because": []}
    assert lv.periodic_fields(sky, poisson(rng, 2000)) is False
    assert sky["trusted"] is True and sky["untrusted_because"] == [] and sky["periodic_share"] < 0.06
    empty = {"trusted": True, "untrusted_because": []}
    assert lv.periodic_fields(empty, np.zeros(0)) is False and empty["periodic_ms"] is None


def test_chain_flags_a_machine_minute_and_the_daemon_writes_it(tmp_path):
    """Synthetic IQ: 20 s of sparse sferics, then 20 s with a strong 8 ms pulse train (not mains: the gate lets it
    through), then sferics again. The middle minute must come out untrusted for "periodic", with its period."""
    secs, min_s = 60.0, 20.0
    rng = np.random.default_rng(8)
    x = inj.synthetic_host(secs, seed=9)
    t = np.arange(len(x[:400])) / lv.FS
    pulse = np.exp(-t[:200] / 0.15e-3) * np.exp(2j * np.pi * (6000.0 - inj.FC) * t[:200])
    g0 = np.sqrt(inj.host_floor(x) / inj.snip_peak_power(pulse))
    ts = inj.poisson_starts(3.0, secs, seed=10, guard=0.5)
    tm = np.arange(20.3, 39.7, 0.008) + rng.normal(0, 30e-6, len(np.arange(20.3, 39.7, 0.008)))
    y = inj.inject(x, [pulse] * (ts.size + tm.size), np.r_[ts, tm],
                   np.r_[np.full(ts.size, g0 * 10 ** (24 / 20)), np.full(tm.size, g0 * 10 ** (26 / 20))])
    iq = sio.to_cs16(y)
    radio = rd.MockRadio(arrays=[iq], speed=0, t_start=T0 + 0.5, settle=False, chunk=8192)
    d = lv.Daemon(radio, lv.Store(str(tmp_path / "state")), align="start", minute_s=min_s, inline=True,
                  history_min=1, lookahead_min=1, log=lambda m: None)
    assert d.run() == 0
    mins = [json.loads(l) for l in open(tmp_path / "state" / "minutes.jsonl")]
    assert len(mins) == 3 and all(m["live"] == "live-2" for m in mins)
    assert all(k in m for m in mins for k in ("periodic_ms", "periodic_share", "periodic_z"))
    mid = mins[1]
    assert mid["n_events"] > 1000, mid
    assert "periodic" in mid["untrusted_because"] and mid["trusted"] is False
    assert mid["periodic_ms"] == pytest.approx(8.0, abs=0.15) and mid["periodic_share"] > 0.5
    assert lv.alert_rate(mid) is None
    for m in (mins[0], mins[2]):
        assert "periodic" not in m["untrusted_because"], m


# ----------------------------------------------------------------------------- the level

def mrow(v2, conf=None, naa=-63.0, snr=20.0, trusted=True, why=(), chance=0.5, gated=0.0):
    return {"trusted": trusted, "untrusted_because": list(why), "v2_per_min": v2 + chance, "v2_chance_per_min": chance,
            "conf_per_min": 4 * v2 if conf is None else conf, "gated_frac": gated,
            "health": {"naa_dbfs": naa, "naa_db": snr, "floor_dbfs": -74.0}}


def run(al, t, rows):
    recs = []
    for r in rows:
        a = al.feed(t, r)
        if a:
            recs.append(a)
        t += 60.0
    return t, recs


def test_the_confirmed_rate_alone_no_longer_raises_the_level():
    """Dense weak events: the confirmed rate up 14x for an hour, the two-band rate flat (2026-11-27, 11-29, 11-30).
    live-1 called "severe"; the level now counts two-band coincidences above chance."""
    al = lv.Alert()
    t, _ = run(al, T0, [mrow(12.0, conf=60.0)] * 240)
    t, recs = run(al, t, [mrow(13.0, conf=850.0)] * 60)
    assert recs == [] and al.level == 0
    assert al.last["statistic"] == "two_band_excess" and al.last["stat_per_min"] == pytest.approx(13.0)
    t, recs = run(al, t, [mrow(110.0, conf=300.0)] * 20)                 # the two-band rate itself rises 9x
    assert [r["to"] for r in recs] == ["storm"] and recs[0]["ratio"] == pytest.approx(110.0 / 12.0, abs=0.1)


def test_periodic_minutes_never_count():
    """The machine's plateau: two-band rate 1000 a minute for 7 minutes, three times, every minute flagged."""
    al = lv.Alert()
    t, _ = run(al, T0, [mrow(30.0)] * 240)
    for _ in range(3):
        t, recs = run(al, t, [mrow(1000.0, trusted=False, why=["periodic"])] * 8 + [mrow(30.0)] * 120)
        assert recs == [] and al.level == 0
    assert max(al.hv) < 100                                               # and they never entered the baseline
    t, recs = run(al, t, [mrow(1000.0)] * 8)                              # the same numbers unflagged would be "severe"
    assert [r["to"] for r in recs] == ["severe"]


def test_front_end_step_restarts_the_baseline_instead_of_raising():
    """2026-11-15 16:09Z: the feed goes from its weak to its strong state, NAA up 14 dB, every rate up 15x."""
    al = lv.Alert()
    t, _ = run(al, T0, [mrow(5.0, naa=-88.0, snr=3.3)] * 300)
    assert al.last["status"] == "ok" and al.last["frontend_step"] is None
    t_step = t
    t, recs = run(al, t, [mrow(80.0, naa=-73.8, snr=13.4)] * 60)
    assert recs == [] and al.level == 0
    assert al.step["t"] == pytest.approx(t_step, abs=0.5) and al.step["naa_step_db"] == pytest.approx(14.2, abs=0.2)
    assert al.last["hold"] == "frontend_step" and al.last["baseline_source"] == "learning"
    assert al.last["frontend_step"]["utc"] == lv.iso(t_step)
    assert min(al.ht) >= t_step                                           # nothing of the old receiver is left
    t, recs = run(al, t, [mrow(80.0, naa=-73.8, snr=13.4)] * 60)
    assert recs == [] and al.last["hold"] is None and al.last["baseline_per_min"] == pytest.approx(80.0)
    t, recs = run(al, t, [mrow(600.0, naa=-73.8, snr=13.4)] * 10)         # a storm on the new baseline is seen
    assert [r["to"] for r in recs] == ["storm"]


def test_naa_fades_and_off_air_do_not_restart_the_baseline():
    """Sunrise on the NAA path: 62 -> 86 -> 77 dBFS within 20 minutes; a slow 13 dB day/night change; NAA off the
    air for an hour (the line gone: level of the noise, no signal-to-noise) is not a step while it is off."""
    al = lv.Alert()
    t, _ = run(al, T0, [mrow(20.0, naa=-62.0)] * 200)
    fade = [-62 - 2.0 * i for i in range(12)] + [-86.0] * 4 + [-86 + 1.5 * i for i in range(7)] + [-77.0] * 60
    t, recs = run(al, t, [mrow(20.0, naa=x, snr=x + 86.0) for x in fade])
    assert al.step is None and recs == []
    slow = list(np.linspace(-77.0, -62.0, 90))                            # sunset: 1 dB in 6 minutes
    t, _ = run(al, t, [mrow(20.0, naa=x) for x in slow])
    assert al.step is None
    t, _ = run(al, t, [mrow(20.0, naa=(-300.0 if i % 3 else -105.0), snr=0.0) for i in range(60)])
    assert al.step is None and al.last["baseline_per_min"] == pytest.approx(20.0)
    t, _ = run(al, t, [mrow(20.0, naa=-63.0, snr=20.0)] * 5)              # back on the air: that is called a step
    assert al.step is not None and al.last["hold"] == "frontend_step"


def test_a_level_above_quiet_decays_after_a_front_end_step():
    al = lv.Alert()
    t, _ = run(al, T0, [mrow(10.0, naa=-76.0, snr=12.0)] * 300)
    t, recs = run(al, t, [mrow(70.0, naa=-76.0, snr=12.0)] * 10)
    assert al.level == 2
    t, recs = run(al, t, [mrow(400.0, naa=-63.0, snr=22.0)] * 200)        # the feed jumps during the storm
    assert [(r["to"], r["reason"]) for r in recs] == [("active", "no_baseline"), ("quiet", "no_baseline")]
    assert al.last["hold"] is None and al.last["baseline_per_min"] == pytest.approx(400.0)   # learned, not frozen out


def test_no_rise_in_the_first_minutes_of_a_segment():
    al = lv.Alert()
    t, _ = run(al, T0, [mrow(10.0)] * 300)
    t += 20 * 60                                                          # a hole: the stream was gone 20 minutes
    t_seg = t
    t, recs = run(al, t, [mrow(200.0)] * 30)
    assert [r["to"] for r in recs] == ["severe"]
    assert recs[0]["t"] - t_seg == pytest.approx((lv.SEG_HOLD_MIN + lv.UP_HOLD - 1) * 60)
    b = lv.Alert()                                                        # without a hole it rises as soon as it can
    t, _ = run(b, T0, [mrow(10.0)] * 300)
    t_seg = t
    t, recs = run(b, t, [mrow(200.0)] * 30)
    assert recs[0]["t"] - t_seg < lv.SEG_HOLD_MIN * 60
    c = lv.Alert()
    c.feed(T0, mrow(10.0))
    assert c.last["hold"] == "new_segment" and c.last["segment_min"] == 0


def test_restore_reads_rows_written_by_live_1(tmp_path):
    """A restart on the old files: the baseline comes back at once in the new statistic (live-1 rows carry the
    two-band numbers), and the first minutes after the restart are held as a new segment."""
    sd = tmp_path / "s"
    sd.mkdir()
    old = [{"utc": lv.iso(T0 - 28800 + 60 * i), "t": T0 - 28800 + 60 * i, "dur_s": 60.0, "trusted": False,
            "untrusted_because": ["gated_frac"], "gated_frac": 0.34, "conf_per_min": 90.0, "v2_per_min": 14.0,
            "v2_chance_per_min": 0.8, "health": {"naa_dbfs": -63.0, "naa_db": 21.0}, "engine": "v2-gate-3",
            "live": "live-1"} for i in range(470)]
    (sd / "minutes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in old))
    al = lv.Alert()
    assert al.restore(lv.Store(str(sd)).recent_minutes(lv.BAND_DAYS + 1)) == 470
    assert al.last["status"] == "ok" and al.last["baseline_source"] == "rolling_6h"
    assert al.last["baseline_per_min"] == pytest.approx((14.0 - 0.8) / (1 - 0.34), abs=0.01)
    al.feed(T0 + 600.0, {**old[-1], "t": T0 + 600.0})
    assert al.last["hold"] == "new_segment"


def test_schema_documents_the_new_fields():
    with open(os.path.join(os.path.dirname(lv.__file__), "schema.json")) as f:
        doc = json.load(f)
    text = json.dumps(doc)
    for k in ("periodic_ms", "periodic_share", "periodic_z", "stat_per_min", "baseline_per_min", "frontend_step",
              "two_band_excess", "new_segment"):
        assert k in text, k
    enum = doc["$defs"]["live_minute"]["properties"]["untrusted_because"]["items"]["enum"]
    assert "periodic" in enum and "gated_frac" in enum and "frontend_dead" in enum


def test_notifier_and_satellite_checker_read_live_2_alert_rows(tmp_path):
    """notify.py and glm_check.py only read alerts.jsonl: the rows of the new rule must still give them what they
    use (from, to, t, ratio, baseline_source), also for the new step-down reason."""
    from sferic_watch import glm_check as gc
    from sferic_watch import notify as nt
    al = lv.Alert()
    t, _ = run(al, T0, [mrow(10.0, naa=-76.0, snr=12.0)] * 300)
    t, up = run(al, t, [mrow(70.0, naa=-76.0, snr=12.0)] * 10)
    t, down = run(al, t, [mrow(400.0, naa=-63.0, snr=22.0)] * 60)
    recs = up + down
    assert [r["to"] for r in recs] == ["storm", "active", "quiet"] and down[0]["reason"] == "no_baseline"
    (tmp_path / "alerts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    rows = nt.read_alerts(str(tmp_path))
    assert [r["to"] for r in rows] == ["storm", "active", "quiet"]
    assert [nt.is_rise(r) for r in rows] == [True, False, False]
    msg = nt.level_message(rows[0])
    assert msg["title"] == "Lightning activity is STORM (7x the level of the last 6 hours)" and msg["urgency"] == "critical"
    assert nt.level_message(rows[2])["title"] == "Lightning activity is back to quiet"
    w = gc.windows_for(rows[0], rows)
    assert w["alert"] == (rows[0]["t"] - gc.PRE_S, rows[0]["t"] + gc.POST_S) and w["reference"][1] < rows[0]["t"]
    assert gc.find_row(rows, rows[0]["t"] + 20) == rows[0]
