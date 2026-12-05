"""Regression tests for the live watcher's failure paths (verifier findings of the stress round), on SYNTHETIC data and
the MockRadio only; the real SDR is never opened."""
import json
import os
import signal
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

from sferic_watch import live as lv
from sferic_watch import radio as rd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FS = rd.FS
T0 = 1_794_621_600.0


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _run_py(code: str, timeout: float):
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True,
                          timeout=timeout, cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT})


# ----------------------------------------------------------------------------- the chain worker process

KILL_PARENT = """
    import os, signal, sys, time, threading
    import numpy as np
    from sferic_watch import live as lv
    w = lv.ProcessWorker({"fs": 62500.0, "minute_s": 20.0, "history_min": 1, "lookahead_min": 0}, maxsize=50)
    print(w.proc.pid, flush=True)
    w.put(("start", 0))
    x = (np.random.default_rng(0).standard_normal(2 * 65536 * 4) * 300).astype(np.int16)   # 1 MB messages
    def killer():
        time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 2.5)
        os.kill(os.getpid(), signal.SIGKILL)
    threading.Thread(target=killer, daemon=True).start()
    while True:
        try:
            w.put(("data", 0, x), timeout=0.2)
        except Exception:
            pass
"""


@pytest.mark.parametrize("trial", range(3))
def test_worker_exits_when_the_daemon_is_killed_mid_message(trial):
    """SIGKILL of the daemon while its feeder is part-way through a 1 MB message: the worker used to block in that
    pipe read for ever (orphaned with 0.2-0.6 GB). Now its parent watch / parent-death signal / EOF end it."""
    p = subprocess.Popen([sys.executable, "-c", textwrap.dedent(KILL_PARENT)], stdout=subprocess.PIPE, text=True,
                         cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT})
    wpid = int(p.stdout.readline())
    p.wait(30)
    assert p.returncode == -signal.SIGKILL
    t = time.time()
    while _alive(wpid) and time.time() - t < 10:
        time.sleep(0.1)
    alive = _alive(wpid)
    if alive:
        os.kill(wpid, signal.SIGKILL)
    assert not alive, "chain worker outlived its daemon"


KILL_WORKER = """
    import os, signal, sys, threading, time
    import numpy as np
    from sferic_watch import live as lv, radio as rd
    arr = (np.random.default_rng(0).standard_normal(2 * 62500 * 30) * 300).astype(np.int16)
    r = rd.MockRadio(arrays=[arr], speed=0, loop=True, t_start=1.7e9, settle=False)
    d = lv.Daemon(r, lv.Store(sys.argv[1]), align="start", minute_s=20.0, history_min=1, lookahead_min=0,
                  log=lambda m: None, restore=False)
    def killer():
        while d.worker is None:
            time.sleep(0.05)
        time.sleep(float(sys.argv[2]))
        os.kill(d.worker.proc.pid, signal.SIGKILL)
    threading.Thread(target=killer, daemon=True).start()
    rc = d.run()
    print("RC", rc, d.exit_reason, flush=True)
"""


@pytest.mark.parametrize("kill_s", [1.5, 4.0])
def test_daemon_exits_when_its_worker_dies(tmp_path, kill_s):
    """The worker killed (OOM) while the queue is full or a message is part-sent: the daemon used to spin for ever in
    _send, or hang at interpreter exit joining the queue feeder. It must return worker_died and the process exit."""
    sd = tmp_path / "s"
    code = KILL_WORKER.replace("sys.argv[1]", repr(str(sd))).replace("sys.argv[2]", repr(str(kill_s)))
    r = _run_py(code, timeout=90)
    assert "RC 1 worker_died" in r.stdout, r.stdout + r.stderr[-2000:]
    assert r.returncode == 0
    st = json.loads((sd / "state.json").read_text())
    assert st["status"] == "stopped" and st["exit_reason"] == "worker_died"


# ----------------------------------------------------------------------------- the storm level

def row(v, tr=True):
    return {"trusted": tr, "v2_per_min": v, "v2_chance_per_min": 0.0}


def test_alert_needs_new_trusted_minutes_to_rise():
    """4 trusted high minutes in every 10 (STAT_NEED is 5), the rest untrusted: re-checks of the same stale trusted
    values used to count towards UP_HOLD and raised "severe"."""
    a, t = lv.Alert(), T0
    for _ in range(420):
        a.feed(t, row(5))
        t += 60
    ups = []
    for i in range(180):
        r = a.feed(t, row(1000, (i % 10) < 4))
        t += 60
        if r:
            ups.append(r)
    assert ups == [] and a.level == 0


def test_alert_steps_down_when_nothing_can_be_read():
    """A storm level must not stand for ever on untrusted minutes: one level down per BLIND_HOLD minutes."""
    a, t = lv.Alert(), T0
    for _ in range(420):
        a.feed(t, row(5))
        t += 60
    for _ in range(30):
        a.feed(t, row(1000))
        t += 60
    top = a.level
    assert top == 3
    recs = []
    for _ in range(24 * 60):
        r = a.feed(t, row(5, False))
        t += 60
        if r:
            recs.append(r)
    assert a.level == 0
    assert [r["reason"] for r in recs] == ["no_trusted_minutes"] * top
    assert recs[0]["t"] - (T0 + 450 * 60) <= (lv.BLIND_HOLD + lv.STAT_MIN) * 60


def test_alert_restore_equals_a_continuous_run():
    rng = np.random.default_rng(1)
    rows = []
    t = T0
    for i in range(3 * 1440):
        v = float(rng.poisson(8 if (i // 600) % 3 else 400 if 200 < i % 600 < 260 else 8))
        naa = -63.0 if (i // 400) % 2 else -76.0                 # the feed flips between its two states
        rows.append({"t": t, "trusted": bool(rng.random() > 0.1), "v2_per_min": v, "v2_chance_per_min": 0.5,
                     "health": {"naa_dbfs": naa + float(rng.normal(0, 0.3)), "naa_db": 12.0}})
        t += 60
    a = lv.Alert()
    for r in rows:
        a.feed(r["t"], r)
    b = lv.Alert()
    assert b.restore(rows[:2000] + [{"gap": True, "t": 0}]) == 2000
    for r in rows[2000:]:
        b.feed(r["t"], r)
    assert a.step is not None and a.step["naa_step_db"] > 10
    assert (a.level, a.since, a.ht, a.hv, a.last, a.step, a.seg_start) == \
        (b.level, b.since, b.ht, b.hv, b.last, b.step, b.seg_start)


def test_daemon_restores_the_level_and_writes_a_restart_gap_row(tmp_path):
    sd = tmp_path / "s"
    sd.mkdir()
    base = [{"utc": lv.iso(T0 - 7200 + 60 * i), "t": T0 - 7200 + 60 * i, "dur_s": 60.0, "trusted": True,
             "conf_per_min": 30.0, "v2_per_min": 9.5, "v2_chance_per_min": 0.5, "engine": "v2-gate-3",
             "live": "live-1"} for i in range(100)]                 # rows as live-1 wrote them
    (sd / "minutes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in base))
    x = (np.random.default_rng(2).standard_normal(2 * int(62500 * 25)) * 300).astype(np.int16)
    radio = rd.MockRadio(arrays=[x], speed=0, t_start=T0, settle=False)
    d = lv.Daemon(radio, lv.Store(str(sd)), align="start", minute_s=10.0, inline=True, history_min=1,
                  lookahead_min=0, log=lambda m: None)
    assert d.restored_minutes == 100 and len(d.alert.ht) == 100
    assert d.run() == 0
    rows = [json.loads(l) for l in open(sd / "minutes.jsonl")]
    gaps = [r for r in rows if r.get("gap")]
    assert len(gaps) == 1 and gaps[0]["reason"] == ["watcher_not_running"]
    assert gaps[0]["t"] == pytest.approx(base[-1]["t"] + 60) and gaps[0]["t_end"] == pytest.approx(T0)


# ----------------------------------------------------------------------------- files

def test_store_drops_a_nul_block_inside_the_file(tmp_path):
    """ext4 after a power cut: a NUL-filled block, then later complete lines. The corrupt line went unnoticed and the
    rotation day was lost (yesterday's lines then archived under today)."""
    d = tmp_path / "st"
    d.mkdir()
    good = lambda day, t: json.dumps({"utc": f"2026-11-{day}T23:58:00Z", "t": t}) + "\n"
    (d / "minutes.jsonl").write_bytes((good(13, 1.0) + good(13, 2.0)).encode() + b"\0" * 300 + b"\n"
                                      + good(13, 3.0).encode())
    s = lv.Store(str(d))
    assert s.corrupt_dropped == {"minutes.jsonl": 1}
    assert s.day == "20261113"
    lines = (d / "minutes.jsonl").read_text().splitlines()
    assert [json.loads(x)["t"] for x in lines] == [1.0, 2.0, 3.0]
    s.append("minutes", [{"utc": "2026-11-14T00:00:00Z", "t": 4.0}], T0 - 2 * 3600 * 1)   # 2026-11-14 00:00Z
    assert (d / "archive" / "minutes-20261113.jsonl").exists()
    assert [json.loads(x)["t"] for x in (d / "minutes.jsonl").read_text().splitlines()] == [4.0]


# ----------------------------------------------------------------------------- radio

def coded(secs: float) -> np.ndarray:
    n = int(secs * FS)
    pos = np.arange(n)
    a = np.empty(2 * n, np.int16)
    a[0::2] = pos % 30000
    a[1::2] = pos // 30000
    return a


def true_t0(b, t0):
    return t0 + (int(b.iq[1]) * 30000 + int(b.iq[0])) / FS


def drain(r, limit_s=60.0):
    out = []
    r.start()
    t_end = time.time() + limit_s
    while time.time() < t_end:
        b = r.get(0.2)
        if b is None:
            if r.finished or not r.alive:
                break
            continue
        out.append(b)
    r.stop()
    return out


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_gap_anchor_is_refined_on_the_lag_minimum(seed):
    """With read-return jitter (10 ms mean) the anchor after a gap came from one read and was late by its jitter
    (median 8 ms, p90 24 ms). The refinement on the next 16-read lag minimum brings it within a few ms."""
    sig = coded(40.0)
    r = rd.MockRadio(arrays=[sig], speed=0, t_start=T0, settle=False, chunk=4096, jitter_s=0.010, seed=seed,
                     faults=[dict(kind="overflow", at_s=10.0, n=1)])
    bl = drain(r)
    gi = [i for i, b in enumerate(bl) if b.gap_before][1]
    raw_err = bl[gi].t0 - true_t0(bl[gi], T0)
    shift = sum(b.anchor_shift_s for b in bl[gi + 1:])
    assert r.stats.anchor_refines == 1
    assert abs(raw_err + shift) < 0.003, (raw_err, shift)
    assert abs(bl[-1].t0 - true_t0(bl[-1], T0)) < 0.003


def test_slow_walk_reanchor_keeps_the_drift_estimate(monkeypatch):
    """A slow host-vs-sample walk of 1000 ppm (5 ms per 5 s): the re-anchor moves the time line by the walk measured
    on the lag minimum, and clock_drift_ppm keeps reading the walk (it used to fall back toward 0)."""
    monkeypatch.setattr(rd, "DRIFT_MIN_S", 5.0)
    sig = coded(60.0)
    faults = [dict(kind="clock", at_s=5.0 * k, dur_s=0.005) for k in range(1, 12)]
    r = rd.MockRadio(arrays=[sig], speed=0, t_start=T0, settle=False, chunk=4096, faults=faults)
    bl = drain(r)
    assert r.stats.reanchors >= 1 and r.stats.clock_steps == 0
    assert any(b.reanchored for b in bl)
    assert r.stats.clock_drift_ppm == pytest.approx(1000.0, rel=0.25)
    # the time line follows the host clock within the 20 ms re-anchor band
    last = bl[-1]
    host_lead = sum(f["dur_s"] for f in faults if f["at_s"] <= 60.0)
    # (plus what it walks during one 10 s lag window at this unreal 1000 ppm)
    assert abs(last.t0 - true_t0(last, T0) - host_lead) < rd.SLIP_S + 0.010 + 0.002


def test_stop_reports_a_reader_that_does_not_stop():
    class Hung(rd.RadioSource):
        def _open(self):
            pass

        def _read(self, buf):
            time.sleep(3.0)                    # a driver call that does not return in time
            return -1
    r = Hung()
    r.start()
    time.sleep(0.2)
    assert r.stop(timeout=0.5) is False and r.stats.state == "stop_timeout"


def test_empty_looping_mock_ends_instead_of_spinning():
    r = rd.MockRadio(arrays=[np.zeros(0, np.int16)], speed=0, loop=True, t_start=T0)
    t = time.time()
    bl = drain(r, limit_s=10)
    assert bl == [] and r.finished and time.time() - t < 5


def test_mock_reads_live_raw_sidecars_as_sample0(tmp_path):
    x = coded(2.0)
    for name, side in (("rec", {"utc": "2026-11-14T02:00:00+00:00"}),
                       ("live", {"utc": "2026-11-14T02:00:00+00:00", "utc_is_sample0": True})):
        x.tofile(tmp_path / f"{name}.cs16")
        (tmp_path / f"{name}.json").write_text(json.dumps(side))
    rec = rd.MockRadio(files=[str(tmp_path / "rec.cs16")], speed=0)
    live = rd.MockRadio(files=[str(tmp_path / "live.cs16")], speed=0)
    assert live.t_start == pytest.approx(T0) and rec.t_start == pytest.approx(T0 - rd.STAMP_OFFSET_S)


# ----------------------------------------------------------------------------- one radio, one program

@pytest.mark.parametrize("argv,hit", [
    (["python3", "/x/dlayer_run.py"], True), (["python3", "-u", "dlayer_run.py"], True),
    (["python3", "-X", "dev", "-u", "/home/u/dlayer_run/dlayer_run.py", "--x"], True),
    (["/usr/bin/python3.14", "-W", "ignore", "dlayer_run.py"], True), (["./dlayer_run.py"], True),
    (["nvim", "dlayer_run.py"], False), (["less", "/x/dlayer_run.py"], False),
    (["python3", "-c", "print('dlayer_run.py')"], False), (["python3", "other.py", "dlayer_run.py"], False)])
def test_dlayer_run_detection(argv, hit):
    assert lv.runs_script(argv) is hit


def test_watcher_yields_the_radio_to_a_later_dlayer_run(tmp_path, monkeypatch):
    """dlayer_run takes no lock, so one started after the watcher was not noticed. The watcher now looks every
    FOREIGN_CHECK_S, closes the radio and exits 3 (systemd does not restart on 3)."""
    monkeypatch.setattr(lv, "FOREIGN_CHECK_S", 0.2)
    lock = lv.RadioLock(str(tmp_path / "radio.lock"))
    lock.acquire()
    x = (np.random.default_rng(3).standard_normal(2 * 62500 * 30) * 300).astype(np.int16)
    radio = rd.MockRadio(arrays=[x], speed=1.0, loop=True, t_start=T0, settle=False)
    d = lv.Daemon(radio, lv.Store(str(tmp_path / "s")), align="start", minute_s=10.0, inline=True,
                  log=lambda m: None, lock=lock, duration_s=30)
    fake = tmp_path / "dlayer_run.py"
    fake.write_text("import time\ntime.sleep(30)\n")
    proc = subprocess.Popen([sys.executable, "-X", "dev", str(fake)])
    try:
        t = time.time()
        rc = d.run()
        assert rc == 3 and time.time() - t < 10
        assert "yielded the radio" in d.exit_reason and radio.stats.state == "stopped"
        assert lock.fd is None                                  # released
    finally:
        proc.kill()
        proc.wait()


def test_panel_skips_gap_rows(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("storm_panel", os.path.join(ROOT, "tools", "storm_panel.py"))
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    rows = [{"utc": lv.iso(T0), "t": T0, "dur_s": 60.0, "rate_per_min": 5.0, "trusted": True},
            {"gap": True, "utc": lv.iso(T0 + 60), "t": T0 + 60, "t_end": T0 + 300, "reason": ["overflows"]},
            {"utc": lv.iso(T0 + 300), "t": T0 + 300, "dur_s": 60.0, "rate_per_min": 7.0, "trusted": True}]
    (tmp_path / "minutes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    legs, _ = sp.load_live(tmp_path, max_minutes=10)
    assert [g["rate"] for g in legs] == [5.0, 7.0]


def test_failed_append_leaves_no_torn_line(tmp_path, monkeypatch):
    """ENOSPC half way through an append: the file is cut back so the next append starts on a clean line."""
    import builtins
    import json as _json
    s = lv.Store(str(tmp_path))
    s.append("events", [{"a": 1}], 1.7e9)
    real_open = builtins.open

    class Half:
        def __init__(self, f):
            self.f = f
        def __enter__(self):
            return self
        def __exit__(self, *a):
            self.f.close()
        def write(self, text):
            self.f.write(text[: len(text) // 2])
            self.f.flush()
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(builtins, "open", lambda p, m="r", *a, **k: Half(real_open(p, m, *a, **k))
                        if str(p).endswith("events.jsonl") and m == "a" else real_open(p, m, *a, **k))
    with pytest.raises(OSError):
        s.append("events", [{"b": 2}, {"c": 3}], 1.7e9)
    monkeypatch.setattr(builtins, "open", real_open)
    s.append("events", [{"d": 4}], 1.7e9)
    lines = open(s.path("events.jsonl")).read().splitlines()
    assert [_json.loads(x) for x in lines] == [{"a": 1}, {"d": 4}]


# ----------------------------------------------------------------------------- the open items of the verifier round

class Scripted(rd.RadioSource):
    """A radio whose driver calls behave as the test says: ``n_blocks`` reads of noise, then ``after``: "end" (the
    source is finished), "dry" (reads time out, no samples, on every later open too), "error" (reads raise) or
    "wedge_read" (the read never returns). ``wedge_open`` makes the open never return; ``open_s`` / ``first_read_s``
    make them slow. Wedged calls wait on ``release`` so the test can free the thread at its end."""
    settle_s = 0.0

    def __init__(self, n_blocks=0, after="end", open_s=0.0, first_read_s=0.0, wedge_open=False, run_s=None,
                 chunk=65536):
        super().__init__(chunk=chunk)
        self.n_blocks, self.after, self.open_s, self.first_read_s = n_blocks, after, open_s, first_read_s
        self.wedge_open, self.run_s = wedge_open, run_s
        self.release = __import__("threading").Event()
        self.noise = (np.random.default_rng(7).standard_normal(2 * chunk) * 300).astype(np.int16)
        self.reads = self.opens = self.emitted = 0
        self.waits = []
        self.t_open = 0.0

    def now(self):
        return T0 + self.emitted / self.fs + rd.STAMP_OFFSET_S

    def _open(self):
        self.opens += 1
        if self.wedge_open:
            self.release.wait()
        time.sleep(self.open_s)
        self.t_open = time.monotonic()

    def _read(self, buf):
        if self.run_s is not None:                       # a stream that works for run_s, then a driver error
            if time.monotonic() - self.t_open >= self.run_s:
                raise OSError("driver hiccup")
        elif self.reads >= self.n_blocks:
            if self.after == "wedge_read":
                self.release.wait()
                return rd.RET_TIMEOUT
            if self.after == "dry":
                time.sleep(0.05)
                return rd.RET_TIMEOUT
            if self.after == "error":
                raise OSError("driver error")
            self.finished = True
            return 0
        if self.reads == 0:
            time.sleep(self.first_read_s)
        self.reads += 1
        buf[:] = self.noise
        self.emitted += self.chunk
        if self.run_s is not None:
            time.sleep(0.005)
        return self.chunk

    def _backoff(self, fails):
        self.waits.append(super()._backoff(fails))       # what the real radio would wait
        return 0.0


def _rows(sd, name="minutes.jsonl"):
    p = os.path.join(str(sd), name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


# -- 1. a stop signal to the whole process group (systemd's default KillMode) must not lose the backlog

TERM_GROUP = """
    import signal, sys
    import numpy as np
    from sferic_watch import live as lv, radio as rd
    arr = (np.random.default_rng(0).standard_normal(2 * 62500 * 30) * 300).astype(np.int16)
    r = rd.MockRadio(arrays=[arr], speed=5.0, loop=True, t_start=1.7e9, settle=False)
    d = lv.Daemon(r, lv.Store(sys.argv[1]), align="start", minute_s=10.0, history_min=8, lookahead_min=1,
                  log=lambda m: None, restore=False)
    signal.signal(signal.SIGTERM, d.request_stop)
    rc = d.run()
    print("RC", rc, d.exit_reason, d.n_minutes, flush=True)
"""


def test_sigterm_to_the_whole_group_still_flushes_the_backlog(tmp_path):
    """systemd's default stop (KillMode=control-group) signals every process of the unit. The chain worker used to
    die at once and the minutes waiting in the warm-up window (here: all of them, a 10-minute window is never
    full) were lost with rc 0. The worker now ignores SIGTERM and the daemon drains it."""
    sd = tmp_path / "s"
    p = subprocess.Popen([sys.executable, "-c", textwrap.dedent(TERM_GROUP), str(sd)], stdout=subprocess.PIPE,
                         text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT}, start_new_session=True)
    try:
        t = time.time()
        st = {}
        while time.time() - t < 60:
            try:
                st = json.loads((sd / "state.json").read_text())
            except (OSError, ValueError):
                st = {}
            if st and st["radio"]["stats"]["samples"] >= 35 * FS:
                break
            time.sleep(0.2)
        assert st and st["radio"]["stats"]["samples"] >= 35 * FS, "the mock stream did not come up"
        assert st["chain"]["minutes"] == 0                      # everything so far is backlog
        os.killpg(p.pid, signal.SIGTERM)                        # the daemon AND its worker
        out, _ = p.communicate(timeout=120)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    assert p.returncode == 0 and "RC 0 stop requested" in out, out
    mins = [r for r in _rows(sd) if not r.get("gap")]
    assert len(mins) >= 3, f"backlog lost: {len(mins)} minutes written"
    assert [m["seg_minute"] for m in mins] == list(range(len(mins)))
    st = json.loads((sd / "state.json").read_text())
    assert st["status"] == "stopped" and st["chain"]["minutes"] == len(mins) and st["chain"]["open_segments"] == 0


# -- 2. the reopen wait goes back to 1 s after a stream that ran well

def _run_radio(r, secs):
    r.start()
    time.sleep(secs)
    r.stop()


def test_reopen_wait_restarts_at_1s_after_a_good_stream(monkeypatch):
    """Rare, widely spaced driver errors must each cost 1 s. Errors that come faster than BACKOFF_RESET_S of good
    stream still climb 1, 2, 4 ... 60 s."""
    monkeypatch.setattr(rd, "BACKOFF_RESET_S", 0.15)
    good = Scripted(run_s=0.3, chunk=1024)                # every stream delivers for 0.3 s, then a driver error
    _run_radio(good, 2.0)
    assert len(good.waits) >= 4 and set(good.waits) == {1}, good.waits
    assert good.stats.read_errors == len(good.waits)
    bad = Scripted(run_s=0.0, chunk=1024)                 # every stream fails at its first read
    _run_radio(bad, 0.5)
    assert bad.waits[:8] == [1, 2, 4, 8, 16, 32, 60, 60], bad.waits[:8]


# -- 3. a driver call that never returns: give up cleanly, exit non-zero

@pytest.mark.parametrize("where", ["read", "open"])
def test_daemon_gives_up_on_a_driver_call_that_never_returns(tmp_path, monkeypatch, where):
    """A wedged read (or open) sees no stop or restart flag. The daemon stayed "stalled" (or, wedged in an open,
    "running") for ever, so systemd's Restart=on-failure never fired. Now: past CALL_STUCK_S it flushes the backlog
    (2 minutes wait in the warm-up window here), writes state.json with the reason and returns 1."""
    monkeypatch.setattr(rd, "CALL_STUCK_S", {"open": 1.0, "read": 1.0, "close": 1.0})
    radio = Scripted(n_blocks=24, after="wedge_read", wedge_open=where == "open")   # 24 reads = 25.2 s of noise
    stop = radio.stop
    monkeypatch.setattr(radio, "stop", lambda timeout=0.5: stop(0.5))   # do not wait 10 s for the wedged thread
    sd = tmp_path / "s"
    d = lv.Daemon(radio, lv.Store(str(sd)), align="start", minute_s=10.0, inline=True, history_min=1,
                  lookahead_min=1, log=lambda m: None, restore=False, duration_s=20)
    t = time.time()
    try:
        rc = d.run()
    finally:
        radio.release.set()
    assert rc == 1 and time.time() - t < 15
    assert d.exit_reason.startswith(f"radio_wedged: the driver's {where} call has not returned")
    st = json.loads((sd / "state.json").read_text())
    assert st["status"] == "stopped" and st["exit_reason"] == d.exit_reason
    assert st["radio"]["stats"]["state"] == "stop_timeout"
    assert len(_rows(sd)) == (2 if where == "read" else 0)     # the backlog was flushed on the way out


WEDGED_MAIN = """
    import atexit, sys, time
    from sferic_watch import live as lv, radio as rd
    sys.path.insert(0, "tests")
    import test_live_faults as tf
    rd.CALL_STUCK_S = {"open": 1.0, "read": 1.0, "close": 1.0}
    class Wedged(tf.Scripted):
        def stop(self, timeout=10.0):
            return super().stop(0.5)
    rd.MockRadio = lambda **kw: Wedged(n_blocks=3, after="wedge_read")
    atexit.register(lambda: time.sleep(600))     # stands in for a driver teardown that waits on the wedged call
    sys.exit(lv.main(["--radio", "mock", "--mock-files", "x.cs16", "--state-dir", sys.argv[1], "--inline",
                      "--no-restore"]))
"""


def test_wedged_daemon_process_really_exits_non_zero(tmp_path):
    """The whole process must be gone with a failure code (what Restart=on-failure needs), even when the normal
    interpreter exit would wait on the driver: after the flush the daemon leaves with a hard exit."""
    sd = tmp_path / "s"
    r = _run_py(WEDGED_MAIN.replace("sys.argv[1]", repr(str(sd))), timeout=60)
    assert r.returncode == 1, r.stdout + r.stderr[-2000:]
    assert "radio_wedged" in r.stdout and "hard exit" in r.stdout
    st = json.loads((sd / "state.json").read_text())
    assert st["status"] == "stopped" and st["exit_reason"].startswith("radio_wedged")


def test_a_slow_open_is_not_a_stall(tmp_path, monkeypatch):
    """The time before a stream comes up (a slow open at boot: 254 s once on the real radio; a reopen backoff) used
    to count as "no samples": the watchdog asked for a reopen the moment the stream finally started."""
    monkeypatch.setattr(lv, "STALL_S", 1.5)
    monkeypatch.setattr(lv, "RESTART_S", 2.0)
    radio = Scripted(n_blocks=6, open_s=3.0, first_read_s=0.7)
    d = lv.Daemon(radio, lv.Store(str(tmp_path / "s")), align="start", minute_s=10.0, inline=True, history_min=1,
                  lookahead_min=0, log=lambda m: None, restore=False, duration_s=30)
    assert d.run() == 0 and d.exit_reason == "source ended"
    assert radio.stats.restarts == 0 and radio.opens == 1 and radio.stats.blocks == 6


def test_backlog_is_flushed_before_a_reopen_request_and_a_dry_radio_ends_the_daemon(tmp_path, monkeypatch):
    """Reads that return but bring no samples: before the watchdog asks the driver to close and reopen (which has
    aborted the process on the real radio), the minutes the worker holds are committed and written. After
    MAX_DEAD_RESTARTS reopen requests without a block the daemon gives up with exit code 1."""
    monkeypatch.setattr(lv, "STALL_S", 0.5)
    monkeypatch.setattr(lv, "RESTART_S", 1.0)
    radio = Scripted(n_blocks=24, after="dry")
    sd = tmp_path / "s"
    seen = []
    restart = radio.restart
    monkeypatch.setattr(radio, "restart", lambda: (seen.append(len(_rows(sd))), restart()))
    d = lv.Daemon(radio, lv.Store(str(sd)), align="start", minute_s=10.0, history_min=1, lookahead_min=1,
                  log=lambda m: None, restore=False, duration_s=60)
    assert d.run() == 1
    assert seen == [2] * lv.MAX_DEAD_RESTARTS, seen          # both backlog minutes were on disk at the first request
    assert d.exit_reason == "radio_wedged: no samples after repeated reopen requests"
    st = json.loads((sd / "state.json").read_text())
    assert st["status"] == "stopped" and st["exit_reason"] == d.exit_reason and st["chain"]["minutes"] == 2


# -- 4. a full disk in the middle of a write

class _Half:
    """An append handle that writes half the text and then fails like a full disk."""
    def __init__(self, f):
        self.f = f

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.f.close()

    def write(self, text):
        self.f.write(text[: len(text) // 2])
        self.f.flush()
        raise OSError(28, "No space left on device")


def _tear(s, monkeypatch, name="events"):
    """One append to ``name`` that fails half way AND cannot be cut back (a full copy-on-write disk)."""
    import builtins
    real_open = builtins.open

    def no_truncate(*a, **k):
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        m.setattr(builtins, "open", lambda p, mode="r", *a, **k: _Half(real_open(p, mode, *a, **k))
                  if str(p).endswith(f"{name}.jsonl") and mode == "a" else real_open(p, mode, *a, **k))
        m.setattr(os, "truncate", no_truncate)
        with pytest.raises(OSError):
            s.append(name, [{"b": 2, "pad": "x" * 40}], 1.7e9)
    assert not open(s.path(f"{name}.jsonl"), "rb").read().endswith(b"\n")     # a torn line is there


def test_append_after_a_torn_line_starts_on_a_fresh_line(tmp_path, monkeypatch):
    """ENOSPC half way through an append, and the cut-back fails too: the torn piece stayed and the next record was
    glued onto it (one corrupt line, repaired only at the next start). The next append now cuts it off first."""
    s = lv.Store(str(tmp_path))
    s.append("events", [{"a": 1}], 1.7e9)
    _tear(s, monkeypatch)
    s.append("events", [{"d": 4}], 1.7e9)
    assert [json.loads(x) for x in open(s.path("events.jsonl")).read().splitlines()] == [{"a": 1}, {"d": 4}]
    assert s.torn_cut == {"events.jsonl": 1}


def test_append_keeps_the_torn_piece_on_its_own_line_when_it_cannot_be_cut(tmp_path, monkeypatch):
    s = lv.Store(str(tmp_path))
    s.append("events", [{"a": 1}], 1.7e9)
    _tear(s, monkeypatch)

    def cannot(f):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(lv, "_cut_torn_tail", cannot)
    s.append("events", [{"d": 4}], 1.7e9)
    lines = open(s.path("events.jsonl")).read().splitlines()
    assert len(lines) == 3 and json.loads(lines[0]) == {"a": 1} and json.loads(lines[2]) == {"d": 4}
    with pytest.raises(ValueError):
        json.loads(lines[1])                                # the torn piece, alone: readers skip it
    monkeypatch.undo()
    assert lv.Store(str(tmp_path)).recent_minutes(1) == []  # a reader of these files does not trip over it


def test_failed_state_write_leaves_no_temp_file(tmp_path, monkeypatch):
    """A state.json write that fails (disk full at the fsync) left state.json.tmp<pid> behind."""
    st = lv.Store(str(tmp_path))
    st.write_state({"a": 1})

    def full(fd):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(os, "fsync", full)
    with pytest.raises(OSError):
        st.write_state({"a": 2})
    assert sorted(os.listdir(tmp_path)) == ["archive", "state.json"]
    assert json.loads((tmp_path / "state.json").read_text()) == {"a": 1}     # the old one is still whole


def test_store_removes_stale_temp_files_on_start(tmp_path):
    old = time.time() - 3600
    for name in ("state.json.tmp637", "minutes.jsonl.tmp12"):
        (tmp_path / name).write_text("{")
        os.utime(tmp_path / name, (old, old))
    (tmp_path / "state.json.tmp999").write_text("{")        # fresh: another writer may be about to rename it
    (tmp_path / "notes.tmp").write_text("x")                # not one of ours
    os.utime(tmp_path / "notes.tmp", (old, old))
    st = lv.Store(str(tmp_path))
    assert st.tmp_removed == ["minutes.jsonl.tmp12", "state.json.tmp637"]
    assert sorted(os.listdir(tmp_path)) == ["archive", "notes.tmp", "state.json.tmp999"]


def test_daemon_counts_failed_state_writes_and_says_so_later(tmp_path, monkeypatch):
    """state.json could not be written (journal, 2026-12-02: ENOSPC). The watch goes on, and once the disk takes
    writes again state.json says how often it failed."""
    x = (np.random.default_rng(2).standard_normal(2 * int(62500 * 25)) * 300).astype(np.int16)
    radio = rd.MockRadio(arrays=[x], speed=0, t_start=T0, settle=False)
    store = lv.Store(str(tmp_path / "s"))
    orig, calls, logs = store.write_state, {"n": 0}, []

    def flaky(doc):
        calls["n"] += 1
        if calls["n"] in (2, 3):
            raise OSError(28, "No space left on device")
        orig(doc)
    monkeypatch.setattr(store, "write_state", flaky)
    monkeypatch.setattr(lv, "HEARTBEAT_S", 0.0)             # a heartbeat on every loop
    d = lv.Daemon(radio, store, align="start", minute_s=10.0, inline=True, history_min=1, lookahead_min=0,
                  log=logs.append, restore=False)
    assert d.run() == 0
    disk = json.loads((tmp_path / "s" / "state.json").read_text())["disk"]
    assert disk["state_write_errors"] == 2 and "No space" in disk["last_state_write_error"]
    assert len([m for m in logs if "state.json write failed" in m]) == 1     # logged once, not every 5 s
    assert len(_rows(tmp_path / "s")) == 2                  # the minutes were written all the same


# -- 5. the smaller ones

def test_mock_file_that_does_not_exist_fails_at_once(tmp_path):
    """The reader thread took the missing file for a device error and retried for ever."""
    with pytest.raises(FileNotFoundError, match="mock file not found"):
        rd.MockRadio(files=[str(tmp_path / "nope.cs16")], speed=0)
    r = subprocess.run([sys.executable, "-m", "sferic_watch", "live", "--radio", "mock", "--mock-files",
                        str(tmp_path / "nope.cs16"), "--speed", "0", "--state-dir", str(tmp_path / "st"), "--inline"],
                       capture_output=True, text=True, timeout=60, cwd=ROOT)
    assert r.returncode == 2 and "mock file not found" in r.stdout, r.stdout + r.stderr


class _Killed(BaseException):
    pass


def test_kill_during_rotation_does_not_duplicate_rows(tmp_path, monkeypatch):
    """Rotation onto an archive file that exists already (a restart on the same day): killed after the rows were
    copied but before the day file was removed, the next start copied them again."""
    day = 86400.0
    (tmp_path / "archive").mkdir()
    (tmp_path / "archive" / "minutes-20261114.jsonl").write_text(json.dumps({"utc": lv.iso(T0), "x": 0}) + "\n")
    (tmp_path / "minutes.jsonl").write_text(json.dumps({"utc": lv.iso(T0 + 60), "x": 1}) + "\n")
    st = lv.Store(str(tmp_path))
    assert st.day == "20261114"
    remove = os.remove

    def killed(p):
        if str(p).endswith("minutes.jsonl"):
            raise _Killed()
        remove(p)
    monkeypatch.setattr(os, "remove", killed)
    with pytest.raises(_Killed):
        st.append("minutes", [{"utc": lv.iso(T0 + day), "x": 2}], T0 + day)
    monkeypatch.undo()
    st2 = lv.Store(str(tmp_path))                           # the restart
    st2.append("minutes", [{"utc": lv.iso(T0 + day), "x": 2}], T0 + day)
    arch = [json.loads(l)["x"] for l in open(tmp_path / "archive" / "minutes-20261114.jsonl")]
    assert arch == [0, 1]
    assert [json.loads(l)["x"] for l in open(tmp_path / "minutes.jsonl")] == [2]
    assert [f for f in os.listdir(tmp_path / "archive") if ".tmp" in f] == []


def test_far_forward_clock_jump_does_not_prune_the_whole_archive(tmp_path):
    """A host clock more than keep_days ahead made every archived day "too old" at the next rotation."""
    st = lv.Store(str(tmp_path), keep_days=3)
    day = 86400.0
    for k in range(3):
        st.append("minutes", [{"utc": lv.iso(T0 + k * day), "x": k}], T0 + k * day)
    assert sorted(os.listdir(tmp_path / "archive")) == ["minutes-20261114.jsonl", "minutes-20261115.jsonl"]
    st.append("minutes", [{"utc": lv.iso(T0 + 60 * day), "x": 9}], T0 + 60 * day)      # the clock jumps 2 months
    assert sorted(os.listdir(tmp_path / "archive")) == ["minutes-20261114.jsonl", "minutes-20261115.jsonl",
                                                        "minutes-20261116.jsonl"]
    assert "archive not pruned" in st.prune_warning
    st.append("minutes", [{"utc": lv.iso(T0 + 3 * day), "x": 3}], T0 + 3 * day)        # ...and comes back
    assert st.prune_warning is None                         # normal pruning goes on (nothing is older than 3 days)
    assert "minutes-20261114.jsonl" in os.listdir(tmp_path / "archive")


# ----------------------------------------------------------------------------- clock shifts and ring drops on the real radio

def test_daemon_keeps_its_segment_through_a_small_clock_shift(tmp_path):
    """26 gaps on the real radio had the reason clock_steps, each a new segment and a new warm-up. A confirmed shift
    of up to ABSORB_MAX_S now leaves one segment, no gap row, and minute times that follow the re-anchored line."""
    x = (np.random.default_rng(4).standard_normal(2 * int(62500 * 72)) * 300).astype(np.int16)
    radio = rd.MockRadio(arrays=[x], speed=0, t_start=T0, settle=False, chunk=8192,
                         faults=[dict(kind="clock", at_s=12.0, dur_s=0.3)])
    logs = []
    d = lv.Daemon(radio, lv.Store(str(tmp_path / "s")), align="start", minute_s=10.0, inline=True, history_min=1,
                  lookahead_min=0, log=logs.append, restore=False)
    assert d.run() == 0
    rows = _rows(tmp_path / "s")
    assert radio.stats.clock_steps == 1 == radio.stats.clock_absorbed
    assert d.n_segments == 1 and not any(r.get("gap") for r in rows) and len(rows) == 7
    t = [r["t"] - T0 for r in rows]
    assert t[:5] == pytest.approx([0.0, 10.0, 20.0, 30.0, 40.0], abs=1e-6)   # before the re-anchor: the old line
    assert t[5:] == pytest.approx([50.3, 60.3], abs=1e-6)               # after it: the host clock's new time
    assert sum(r["health"]["clock_steps"] for r in rows) == 1           # the minute it happened in says so
    assert any("clock shift +300.0 ms (host_clock)" in m and "segment kept" in m for m in logs), logs


def test_gap_row_after_a_large_clock_jump_says_how_far_the_clock_jumped(tmp_path):
    x = (np.random.default_rng(4).standard_normal(2 * int(62500 * 62)) * 300).astype(np.int16)
    radio = rd.MockRadio(arrays=[x], speed=0, t_start=T0, settle=False, chunk=8192,
                         faults=[dict(kind="clock", at_s=5.0, dur_s=3600.0)])
    d = lv.Daemon(radio, lv.Store(str(tmp_path / "s")), align="start", minute_s=10.0, inline=True, history_min=1,
                  lookahead_min=0, log=lambda m: None, restore=False)
    assert d.run() == 0
    gaps = [r for r in _rows(tmp_path / "s") if r.get("gap")]
    assert len(gaps) == 1 and "clock_steps" in gaps[0]["reason"]
    assert gaps[0]["clock_shift_s"] == pytest.approx(3600.0) and gaps[0]["clock_shift_kind"] == "host_clock"
    assert gaps[0]["dur_s"] == pytest.approx(3600.0, abs=20.0)          # the hole is the jump, not lost signal


class _Recorder:
    """Stands in for the chain worker: keeps what it is sent."""
    def __init__(self):
        self.msgs, self.out = [], []

    def put(self, msg, timeout=None):
        self.msgs.append(msg)
        if msg[0] == "end":
            self.out.append(("ended", msg[1]))
        if msg[0] == "stop":
            self.out.append(("stopped",))

    def get(self, timeout=None):
        if not self.out:
            raise lv.queue.Empty
        return self.out.pop(0)

    def alive(self):
        return True

    def close(self):
        pass


def test_short_reads_are_joined_before_they_go_to_the_worker(tmp_path, monkeypatch):
    """The SDRplay hands out about 8190 samples a read. One queue message per read made the worker's 400-message
    queue 52 s deep instead of 7 minutes."""
    x = (np.random.default_rng(6).standard_normal(2 * 300000) * 300).astype(np.int16)
    radio = rd.MockRadio(arrays=[x], speed=0, t_start=T0, settle=False, chunk=8190)
    rec = _Recorder()
    monkeypatch.setattr(lv, "ProcessWorker", lambda kw: rec)
    d = lv.Daemon(radio, lv.Store(str(tmp_path / "s")), align="start", minute_s=10.0, log=lambda m: None,
                  restore=False)
    assert d.run() == 0
    data = [m[2] for m in rec.msgs if m[0] == "data"]
    assert [m[0] for m in rec.msgs if m[0] != "data"] == ["start", "end", "stop"]
    assert np.array_equal(np.concatenate(data), x)                      # every sample, in order
    assert all(len(a) // 2 >= lv.SEND_MIN for a in data[:-1]) and len(data) == 300000 // (8 * 8190) + 1
    assert lv.QUEUE_MSGS * lv.SEND_MIN / FS >= 600                      # the queue holds 10 minutes or more


class _BusyWorker(_Recorder):
    """A worker that takes nothing for ``busy_s`` after its first data message (a long commit burst) behind a
    bounded queue, like the real one."""
    busy_s = 4.0

    def __init__(self, maxsize):
        super().__init__()
        self.maxsize, self.t_busy, self.held = maxsize, None, 0

    def put(self, msg, timeout=None):
        if msg[0] == "data":
            if self.t_busy is None:
                self.t_busy = time.monotonic()
            if time.monotonic() - self.t_busy < self.busy_s:
                if self.held >= self.maxsize:
                    time.sleep(min(timeout or 0.05, 0.05))
                    raise lv.queue.Full
                self.held += 1
        super().put(("data", msg[1], None) if msg[0] == "data" else msg)


def test_a_worker_busy_for_minutes_does_not_overrun_the_ring(tmp_path, monkeypatch):
    """Paced mock at 50x with SDRplay-sized reads; the worker takes nothing for 4 s of wall time = 200 s of signal
    (a commit burst on a buzz-heavy night took 200-450 s). The old queue (400 reads = 52 s) plus the 120 s ring
    overflowed: ring drops, a gap, a new warm-up, and the same again 12 minutes later."""
    x = (np.random.default_rng(6).standard_normal(2 * 62500 * 20) * 300).astype(np.int16)
    radio = rd.MockRadio(arrays=[x], speed=50.0, loop=True, t_start=T0, settle=False, chunk=8190)
    monkeypatch.setattr(lv, "ProcessWorker", lambda kw: _BusyWorker(getattr(lv, "QUEUE_MSGS", 400)))
    d = lv.Daemon(radio, lv.Store(str(tmp_path / "s")), align="start", minute_s=10.0, log=lambda m: None,
                  restore=False, duration_s=7.0)
    assert d.run() == 0
    assert radio.stats.samples > 250 * FS                               # the stream kept coming all the while
    assert radio.stats.ring_drops == 0 and d.n_segments == 1
