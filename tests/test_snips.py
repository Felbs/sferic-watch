"""Raw snippets around a sample of each minute's events (sferic_watch.snips), on synthetic IQ only."""
import os

import numpy as np

from sferic_watch import live as lv
from sferic_watch import snips as sn

import test_live as tl
from test_live import scene, full_window  # noqa: F401  (fixtures)

FS = lv.FS


def pulse_at(rec_iq) -> int:
    """Sample of a snippet where test_live's planted pulse starts: the host's strong tone (0 Hz on the air, -15 kHz
    at baseband) is mixed to DC and removed with the mean, then the pulse shape is correlated against it."""
    z = rec_iq.astype(np.float64)
    z = z[0::2] + 1j * z[1::2]
    lo = np.exp(2j * np.pi * 15000.0 / FS * np.arange(len(z)))
    z = z * lo
    z -= z.mean()
    ref = tl.damped(n=24) * lo[:24]
    return int(np.argmax(np.abs(np.correlate(z, ref, "valid"))))


def test_rawkeep_cuts_across_pieces_and_forgets():
    rng = np.random.default_rng(1)
    raw = rng.integers(-3000, 3000, 2 * 5000).astype(np.int16)
    k = sn.RawKeep()
    pos = 0
    for size in (700, 1, 1299, 2000, 1000):
        k.add(pos, raw[2 * pos:2 * (pos + size)])
        pos += size
    for a, b in ((0, 256), (650, 906), (699, 702), (1990, 4100), (4744, 5000)):
        assert np.array_equal(k.cut(a, b), raw[2 * a:2 * b])
    assert k.cut(-1, 100) is None and k.cut(4900, 5001) is None and k.cut(10, 10) is None
    k.drop_before(2000)                                    # the first three pieces end at or before 2000
    assert k.starts[0] == 2000 and k.samples == 3000
    assert k.cut(1999, 2100) is None and np.array_equal(k.cut(2000, 2100), raw[4000:4200])


def test_choose_is_capped_per_kind_fills_up_and_repeats():
    rng = np.random.default_rng(2)
    coinc = rng.random(400) < 0.1
    conf = coinc | (rng.random(400) < 0.4)
    idx = sn.choose(coinc, conf, seed=7)
    assert len(idx) == sn.PER_MIN and np.all(np.diff(idx) > 0)
    kind = sn.kinds(coinc, conf)[idx]
    assert [int((kind == k).sum()) for k in range(3)] == [sn.PER_KIND] * 3
    assert np.array_equal(idx, sn.choose(coinc, conf, seed=7))
    assert not np.array_equal(idx, sn.choose(coinc, conf, seed=8))
    # a kind with few events: all of them, and the places left over go to the others
    coinc2 = np.zeros(400, bool)
    coinc2[:3] = True
    idx2 = sn.choose(coinc2, conf, seed=7)
    assert len(idx2) == sn.PER_MIN and set(range(3)) <= set(idx2.tolist())
    assert np.array_equal(sn.choose(coinc[:20], conf[:20], seed=1), np.arange(20))      # under the cap: every event


def test_chain_snippets_are_the_raw_samples_at_the_events_and_change_nothing_else(scene, full_window):
    iq, _ = scene
    out = tl.run_chain(iq, [8190, 65536, 100], history_min=5, lookahead_min=5, snips=True)
    assert len(out) == len(full_window)
    n_snips, where = 0, []
    for r, ref in zip(out, full_window):
        for k in ref["events"]:                            # the events are those of a chain without snippets
            assert np.array_equal(r["events"][k], ref["events"][k]), k
        assert r["row"] == ref["row"]
        sp = r["snips"]
        assert len(sp["idx"]) <= sn.PER_MIN and sp["iq"].shape == (len(sp["idx"]), 2 * sn.LEN)
        for j, i in enumerate(sp["idx"]):
            c = int(round(float(r["events"]["t_peak"][i]) * FS))
            assert np.array_equal(sp["iq"][j], iq[2 * (c - sn.PRE):2 * (c + sn.POST)])
            where.append(pulse_at(sp["iq"][j]) - sn.PRE)
        n_snips += len(sp["idx"])
    assert n_snips >= 2 * sn.PER_KIND
    # the planted pulse sits just before the sample the record calls the peak (the detector's filters rise for a
    # few samples), in nearly every snippet
    where = np.array(where)
    assert -8 <= np.median(where) <= 0 and np.mean(np.abs(where - np.median(where)) <= 3) > 0.9


def test_chain_holds_the_raw_stream_only_until_the_commit(scene):
    iq, _ = scene
    ch = lv.Chain(minute_s=10.0, history_min=1, lookahead_min=1, snips=True)
    most = 0
    for k in range(0, len(iq) // 2, 65536):
        ch.push(iq[2 * k:2 * (k + 65536)])
        most = max(most, ch.keep.samples)
    # warm-up holds the first window (3 minutes of 10 s) plus the guard and the piece being filled; never the lot
    assert most <= (3 * 10.0 + lv.GUARD_S) * FS + 2 * 65536 < len(iq) // 2


def test_daemon_writes_day_files_that_join_to_the_events(tmp_path, scene):
    iq, _ = scene
    d, mins, evs, state = tl.run_daemon(tmp_path, iq, history_min=5, lookahead_min=5, snips=True)
    folder = tmp_path / "state" / "snips"
    files = sorted(f for f in os.listdir(folder) if f.endswith(".bin"))
    assert files == ["snips-20261114.bin"] and (folder / "snips.json").exists()
    recs = sn.load(str(folder / files[0]))
    assert len(recs) == state["disk"]["snips"]["saved"] > 0 and state["disk"]["snips"]["errors"] == 0
    by_t = {e["t"]: e for e in evs}
    for r in recs:
        e = by_t[float(r["t"])]                            # exact join on the event's time
        assert bool(r["flags"] & sn.F_CONF) == e["conf"] and bool(r["flags"] & sn.F_HUM) == e["hum"]
        assert bool(r["flags"] & sn.F_COINC) == e["coinc_hi"]
        assert r["kind"] == (sn.KIND_COINC if e["coinc_hi"] else sn.KIND_CONF if e["conf"] else sn.KIND_PLAIN)
        assert abs(float(r["peak_db"]) - e["peak_db"]) < 0.006 and 0 <= r["t_peak"] - r["t"] < 0.01
        assert r["n_kind"] >= 1
    x = sn.iq_complex(recs)
    assert x.shape == (len(recs), sn.LEN) and x.dtype == np.complex64
    assert -8 <= np.median([pulse_at(r["iq"]) - sn.PRE for r in recs]) <= 0
    # the snippet is the stream at that UTC time: the mock radio's first sample is at T0 + 0.5
    c = int(round((float(recs[0]["t_peak"]) - (tl.T0 + 0.5)) * FS))
    assert np.array_equal(recs[0]["iq"], iq[2 * (c - sn.PRE):2 * (c + sn.POST)])
    # off by default in the class: nothing written, nothing in the state
    d2, _, evs2, state2 = tl.run_daemon(tmp_path / "plain", iq, history_min=5, lookahead_min=5)
    assert not (tmp_path / "plain" / "state" / "snips").exists() and state2["disk"]["snips"] is None
    assert [e["t"] for e in evs2] == [e["t"] for e in evs]


def test_snipstore_survives_a_torn_record_prunes_old_days_and_counts_failures(tmp_path):
    st = sn.SnipStore(str(tmp_path), FS, 15000.0, keep_days=3)
    recs = np.zeros(5, sn.DTYPE)
    recs["t"] = np.arange(5)
    day = 86400.0
    t0 = 1_794_621_600.0
    assert st.write(recs, t0)
    path = os.path.join(st.dir, "snips-20261114.bin")
    with open(path, "ab") as f:
        f.write(b"\x01" * 100)                             # a torn record at the end
    assert len(sn.load(path)) == 5
    assert st.write(recs[:2], t0 + 60)                     # written over the torn piece
    assert os.path.getsize(path) == 7 * sn.DTYPE.itemsize and np.array_equal(sn.load(path)["t"], [0, 1, 2, 3, 4, 0, 1])
    for k in (1, 2, 3, 4, 5):
        assert st.write(recs[:1], t0 + k * day)
    left = sorted(f for f in os.listdir(st.dir) if f.endswith(".bin"))
    assert left == ["snips-20261116.bin", "snips-20261117.bin", "snips-20261118.bin", "snips-20261119.bin"]
    assert st.write(recs[:1], t0 + 400 * day)              # a clock far ahead would delete every day: keep them
    assert len([f for f in os.listdir(st.dir) if f.endswith(".bin")]) == 5
    assert st.write(np.zeros(0, sn.DTYPE), t0) and st.saved == 5 + 2 + 5 + 1
    bad = sn.SnipStore(str(tmp_path / "file-not-dir"), FS, 15000.0)
    (tmp_path / "file-not-dir").write_text("x")
    assert bad.write(recs, t0) is False and bad.errors == 1 and bad.last_error
