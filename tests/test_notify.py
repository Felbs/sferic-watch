"""Tests for sferic_watch/notify.py: no desktop, no network, no systemd, no satellite (all replaced by fakes), and
only temporary folders."""
import json
import os

import pytest

from sferic_watch import notify as nt

T0 = 1_796_400_000.0


def alert(t, frm, to, ratio=7.5, src="hour_band"):
    return {"utc": "x", "t": t, "from": frm, "to": to, "reason": "rate", "stat_conf_per_min": 100.0,
            "baseline_conf_per_min": 10.0, "baseline_source": src, "ratio": ratio, "trusted_recent": 9}


def put(d, rows, name="alerts.jsonl", tail=""):
    p = d / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
        fh.write(tail)


class Box:
    """A Notifier on a temp folder with every outside call recorded."""

    def __init__(self, d, **over):
        self.d, self.t = d, T0
        self.shown, self.pushed, self.checks = [], [], []
        self.unit_state, self.check_result = "active", {"status": "pending", "why": "not yet"}
        self.cfg = nt.load_config(str(d / "none.toml"))
        self.cfg["satellite"]["enabled"] = False
        for sec, vals in over.items():
            self.cfg[sec].update(vals)
        self.n = self.make()

    def make(self):
        def desktop(title, body, urgency):
            self.shown.append((title, body, urgency))
            return True, "fake"

        def webhook(cfg, msg):
            self.pushed.append(msg)
            return False, "off"

        def checker(state_dir, t, timeout):
            self.checks.append(t)
            return self.check_result
        return nt.Notifier(str(self.d), self.cfg, desktop=desktop, webhook=webhook, unit=lambda u: self.unit_state,
                           checker=checker, now=lambda: self.t, log=lambda s: None)

    def step(self, at=None):
        if at is not None:
            self.t = at
        self.n.step()

    def heartbeat(self, t):
        (self.d / "state.json").write_text(json.dumps({"heartbeat_t": t, "status": "running"}))


@pytest.fixture
def box(tmp_path):
    b = Box(tmp_path)
    b.cfg["watchdog"]["enabled"] = False
    return b


# ---------------------------------------------------------------- reading the alert files

def test_read_alerts_across_rotation_dedupes_and_skips_a_half_line(tmp_path):
    a, b, c = alert(T0, "quiet", "storm"), alert(T0 + 600, "storm", "active"), alert(T0 + 86400, "active", "quiet")
    put(tmp_path, [a, b], "archive/alerts-20261204.jsonl")
    put(tmp_path, [b, c], tail='{"utc":"y","t":')            # b in both (mid-rotation), last line unfinished
    rows = nt.read_alerts(str(tmp_path))
    assert [r["t"] for r in rows] == [T0, T0 + 600, T0 + 86400]
    assert [r["t"] for r in nt.read_alerts(str(tmp_path), since_t=T0 + 600)] == [T0 + 86400]
    assert nt.read_alerts(str(tmp_path / "nowhere")) == []


def test_rows_with_unknown_levels_or_junk_are_ignored(tmp_path):
    put(tmp_path, [{"t": T0, "from": "quiet", "to": "apocalypse"}, {"no": "t"}, alert(T0 + 1, "quiet", "active")],
        tail="not json\n")
    assert [r["to"] for r in nt.read_alerts(str(tmp_path))] == ["active"]


# ---------------------------------------------------------------- what is announced

def test_first_start_replays_nothing_then_announces_new_rows(box):
    put(box.d, [alert(T0 - 5000, "quiet", "severe"), alert(T0 - 60, "severe", "storm")])
    box.step()
    assert box.shown == []
    assert json.loads((box.d / nt.STATE_NAME).read_text())["last_t"] == T0 - 60
    put(box.d, [alert(T0 + 60, "storm", "severe", ratio=17.57)])
    box.step(T0 + 200)
    assert len(box.shown) == 1
    title, body, urgency = box.shown[0]
    assert title == "Lightning activity is SEVERE (18x the usual for this hour)"
    assert urgency == "critical" and "not a distance" in body
    box.step(T0 + 300)                                       # nothing new: nothing more
    assert len(box.shown) == 1


def test_restart_does_not_repeat_and_follows_rotation(box):
    box.step()
    put(box.d, [alert(T0 + 60, "quiet", "storm")])
    box.step(T0 + 120)
    assert len(box.shown) == 1
    os.rename(box.d / "alerts.jsonl", box.d / "alerts.tmp")  # the watcher's daily rotation
    put(box.d, [json.loads(x) for x in (box.d / "alerts.tmp").read_text().splitlines()],
        "archive/alerts-20261204.jsonl")
    os.remove(box.d / "alerts.tmp")
    box.n = box.make()                                       # a restart: state comes from notify_state.json
    box.step(T0 + 180)
    assert len(box.shown) == 1
    put(box.d, [alert(T0 + 2400, "storm", "severe")])
    box.step(T0 + 2500)
    assert [s[0].split(" (")[0] for s in box.shown] == ["Lightning activity is STORM", "Lightning activity is SEVERE"]


def test_default_rules_storm_severe_and_back_to_quiet_only(box):
    box.step()
    seq = [("quiet", "active"), ("active", "storm"), ("storm", "severe"), ("severe", "storm"), ("storm", "active"),
           ("active", "quiet"), ("quiet", "active"), ("active", "quiet")]
    for k, (frm, to) in enumerate(seq):
        put(box.d, [alert(T0 + 3600 * (k + 1), frm, to)])
        box.step(T0 + 3600 * (k + 1) + 120)
    got = [(s[0].split(" (")[0], s[2]) for s in box.shown]
    assert got == [("Lightning activity is STORM", "critical"), ("Lightning activity is SEVERE", "critical"),
                   ("Lightning activity is back to quiet", "normal")]


def test_active_is_announced_only_when_configured(tmp_path):
    b = Box(tmp_path, notify={"announce_active": True}, watchdog={"enabled": False})
    b.step()
    put(b.d, [alert(T0 + 60, "quiet", "active", ratio=3.13, src="rolling_6h")])
    b.step(T0 + 120)
    put(b.d, [alert(T0 + 4000, "active", "quiet")])
    b.step(T0 + 4100)
    assert [(s[0], s[2]) for s in b.shown] == [
        ("Lightning activity is ACTIVE (3.1x the level of the last 6 hours)", "normal"),
        ("Lightning activity is back to quiet", "normal")]


def test_flapping_level_is_announced_once_per_repeat_time(box):
    box.step()
    t = T0
    for k in range(4):                                       # storm, quiet, storm, quiet ... every 5 minutes
        t += 300
        put(box.d, [alert(t, "quiet", "storm")])
        box.step(t + 30)
        t += 300
        put(box.d, [alert(t, "storm", "quiet")])
        box.step(t + 30)
    names = [s[0].split(" (")[0] for s in box.shown]
    assert names == ["Lightning activity is STORM", "Lightning activity is back to quiet",
                     "Lightning activity is STORM", "Lightning activity is back to quiet"]   # 40 min, limit 30 min


def test_old_alerts_after_downtime_are_not_shown(box):
    box.step()
    put(box.d, [alert(T0 + 60, "quiet", "severe"), alert(T0 + 4000, "severe", "quiet"),
                alert(T0 + 20000, "quiet", "storm")])
    box.step(T0 + 20100)                                     # the notifier was away for hours
    assert [s[0].split(" (")[0] for s in box.shown] == ["Lightning activity is STORM"]


def test_a_failing_desktop_does_not_stop_the_notifier(box):
    box.step()

    def boom(*a):
        raise RuntimeError("no bus")
    box.n.desktop = boom
    put(box.d, [alert(T0 + 60, "quiet", "storm")])
    box.step(T0 + 100)
    assert json.loads((box.d / nt.STATE_NAME).read_text())["last_t"] == T0 + 60


def test_state_file_is_the_only_thing_written(box):
    put(box.d, [alert(T0 - 60, "quiet", "storm")])
    before = (box.d / "alerts.jsonl").read_bytes()
    box.step()
    assert sorted(os.listdir(box.d)) == ["alerts.jsonl", nt.STATE_NAME]
    assert (box.d / "alerts.jsonl").read_bytes() == before


# ---------------------------------------------------------------- words

def test_message_words():
    m = nt.level_message(alert(T0, "quiet", "severe", ratio=17.57))
    assert m["text"].startswith("Storm watcher: lightning activity is SEVERE (18x the usual for this hour), ")
    assert "UTC" in m["text"]
    assert nt.level_message(alert(T0, "active", "storm", ratio=None))["title"] == "Lightning activity is STORM"
    assert nt.level_message(alert(T0, "active", "storm", ratio=6.0))["title"].endswith("(6x the usual for this hour)")
    q = nt.level_message(alert(T0, "active", "quiet"))
    assert q["urgency"] == "normal" and "back to quiet" in q["text"]


def test_satellite_words_and_phone_text_has_no_numbers_of_flashes():
    row = {"t": T0, "to": "storm", "verdict": "confirmed", "confirmed_ring_km": 1000, "window_min": 20,
           "alert": {"within_km": {"1000": 137}}, "reference": {"within_km": {"1000": 9}}}
    m = nt.satellite_message({"status": "done", "row": row})
    assert m["title"] == "Confirmed by satellite: 137 flashes within 1000 km"
    assert "137" not in m["text"] and "1000" not in m["text"] and "confirmed by satellite" in m["text"]
    m = nt.satellite_message({"status": "done", "row": {**row, "verdict": "not_confirmed",
                                                        "why": "no_rise_within_2000km"}})
    assert m["title"] == "Not seen by satellite" and "not proof of a false alarm" in m["body"]
    m = nt.satellite_message({"status": "done", "row": {**row, "verdict": "unknown", "why": "no_satellite_data"}})
    assert m["title"] == "Satellite check not possible" and "neither confirmed nor denied" in m["body"]


# ---------------------------------------------------------------- phone push

def test_webhook_is_off_without_a_url_and_payload_is_only_the_sentence():
    msg = nt.level_message(alert(T0, "quiet", "severe", ratio=17.57))
    assert nt.send_webhook({"url": ""}, msg) == (False, "off")
    seen = []

    class Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout):
        seen.append(req)
        return Resp()
    ok, how = nt.send_webhook({"url": "https://push.example/topic", "auth_header": "Authorization: Bearer abc",
                               "format": "text"}, msg, opener=opener)
    assert ok and "push.example" not in how and "abc" not in how
    req = seen[0]
    assert req.get_method() == "POST" and req.data.decode() == msg["text"]
    assert req.get_header("Authorization") == "Bearer abc" and req.get_header("Priority") == "urgent"
    nt.send_webhook({"url": "http://ha.local/api/webhook/x", "format": "json"}, msg, opener=opener)
    body = json.loads(seen[1].data)
    assert body == {"title": "Storm watcher", "message": msg["text"], "level": "severe", "urgency": "critical"}


def test_webhook_failures_and_bad_config_are_reported_not_raised(monkeypatch):
    monkeypatch.setattr(nt.time, "sleep", lambda s: None)
    msg = nt.level_message(alert(T0, "quiet", "storm"))

    def down(req, timeout):
        raise OSError("unreachable")
    assert nt.send_webhook({"url": "https://push.example/t"}, msg, opener=down) == (False, "webhook failed (OSError)")
    assert nt.send_webhook({"url": "ftp://x"}, msg)[0] is False
    assert nt.send_webhook({"url": "https://x", "auth_header": "nocolon"}, msg)[1].startswith("bad webhook config")


def test_config_file_overrides_defaults(tmp_path):
    p = tmp_path / "notify.toml"
    p.write_text('[notify]\nannounce_active = true\nrepeat_minutes = 10\n[webhook]\nurl = "https://x/y"\n[zzz]\na=1\n')
    cfg = nt.load_config(str(p))
    assert cfg["notify"]["announce_active"] is True and cfg["notify"]["repeat_minutes"] == 10
    assert cfg["webhook"]["url"] == "https://x/y" and cfg["watchdog"]["stale_minutes"] == 5.0 and "zzz" not in cfg
    assert nt.load_config(str(tmp_path / "missing.toml"))["webhook"]["url"] == ""


def test_example_config_parses_and_keeps_the_webhook_off():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = nt.load_config(os.path.join(root, "notify.toml.example"))
    assert cfg["webhook"]["url"] == "" and cfg == {k: dict(v) for k, v in nt.DEFAULTS.items()}


# ---------------------------------------------------------------- is the watcher alive

def test_watchdog_notifies_once_when_active_but_silent_and_again_on_recovery(tmp_path):
    b = Box(tmp_path)
    b.heartbeat(T0)
    b.step(T0 + 10)
    assert b.shown == []
    b.step(T0 + 400)                                         # stale for the first time: wait (could be a restart)
    assert b.shown == []
    b.step(T0 + 430)
    assert b.shown == []
    b.step(T0 + 500)
    assert [s[0] for s in b.shown] == ["Storm watcher is not working"] and b.shown[0][2] == "critical"
    assert "has not reported for 8 minutes" in b.shown[0][1]
    for k in range(5):
        b.step(T0 + 600 + 100 * k)
    assert len(b.shown) == 1                                 # once
    b.heartbeat(T0 + 1200)
    b.step(T0 + 1210)
    assert [s[0] for s in b.shown] == ["Storm watcher is not working", "Storm watcher is running again"]


def test_watchdog_is_silent_when_the_service_was_stopped_on_purpose(tmp_path):
    b = Box(tmp_path)
    b.heartbeat(T0)
    b.unit_state = "inactive"
    for k in range(6):
        b.step(T0 + 400 + 100 * k)
    assert b.shown == []
    b.unit_state = "unknown"                                 # systemctl cannot be asked: also silent
    b.step(T0 + 2000)
    b.step(T0 + 2200)
    assert b.shown == []
    b.unit_state = "failed"
    b.step(T0 + 2300)
    b.step(T0 + 2400)
    assert len(b.shown) == 1 and "stopped with an error" in b.shown[0][1]


def test_watchdog_ignores_the_old_heartbeat_of_a_fresh_restart(tmp_path):
    b = Box(tmp_path)
    b.heartbeat(T0)
    b.step(T0 + 4000)                                        # service just started; state.json still the old one
    b.heartbeat(T0 + 4005)
    b.step(T0 + 4010)
    b.step(T0 + 4200)                                        # stale again later, but as a NEW incident
    assert b.shown == []


# ---------------------------------------------------------------- satellite follow-up

def sat_box(tmp_path, gate=False):
    b = Box(tmp_path, satellite={"enabled": True, "gate": gate}, watchdog={"enabled": False})
    b.step()
    return b


def test_satellite_followup_waits_retries_and_reports(tmp_path):
    b = sat_box(tmp_path)
    put(b.d, [alert(T0 + 60, "quiet", "storm")])
    b.step(T0 + 120)
    assert len(b.shown) == 1 and b.checks == []              # not due: 8 minutes after the alert time
    b.step(T0 + 60 + 8 * 60 + 1)
    assert b.checks == [T0 + 60] and len(b.shown) == 1       # checker said "pending"
    b.step(T0 + 60 + 8 * 60 + 100)
    assert len(b.checks) == 1                                # retry only after retry_minutes
    b.check_result = {"status": "done", "row": {
        "t": T0 + 60, "to": "storm", "verdict": "confirmed", "confirmed_ring_km": 1000, "window_min": 20,
        "alert": {"within_km": {"1000": 88}}, "reference": {"within_km": {"1000": 3}}}}
    b.step(T0 + 60 + 8 * 60 + 302)
    assert len(b.checks) == 2
    assert b.shown[-1][0] == "Confirmed by satellite: 88 flashes within 1000 km" and b.shown[-1][2] == "normal"
    b.step(T0 + 5000)
    assert len(b.checks) == 2 and json.loads((b.d / nt.STATE_NAME).read_text())["pending_checks"] == []


def test_satellite_check_runs_for_unannounced_rises_but_stays_silent(tmp_path):
    b = sat_box(tmp_path)
    b.check_result = {"status": "done", "row": {"t": T0 + 60, "to": "active", "verdict": "not_confirmed",
                                                "why": "no_rise_within_2000km"}}
    put(b.d, [alert(T0 + 60, "quiet", "active")])
    b.step(T0 + 1000)
    assert b.checks == [T0 + 60] and b.shown == []


def test_satellite_followup_gives_up_and_survives_a_restart(tmp_path):
    b = sat_box(tmp_path)
    put(b.d, [alert(T0 + 60, "quiet", "severe")])
    b.step(T0 + 120)
    b.n = b.make()                                           # restart: the pending check is in the state file
    b.check_result = {"status": "error", "why": "NOAA bucket not reachable (URLError)"}
    b.step(T0 + 1000)
    assert len(b.checks) == 1 and len(b.shown) == 1
    b.step(T0 + 60 + 6 * 3600 + 400)
    assert len(b.checks) == 2 and b.shown[-1][0] == "Satellite check not possible"
    b.step(T0 + 60 + 7 * 3600)
    assert len(b.checks) == 2


# ---------------------------------------------------------------- satellite-checked alerts (gate)

CONFIRMED = {"status": "done", "row": {"t": T0 + 60, "to": "storm", "verdict": "confirmed", "confirmed_ring_km": 1000,
                                       "window_min": 20, "alert": {"within_km": {"1000": 88}},
                                       "reference": {"within_km": {"1000": 3}}}}


def test_gate_holds_a_rise_and_sends_one_message_with_the_verdict(tmp_path):
    b = sat_box(tmp_path, gate=True)
    put(b.d, [alert(T0 + 60, "quiet", "storm")])
    b.step(T0 + 120)
    assert b.shown == []                                     # held
    b.step(T0 + 60 + 8 * 60 + 1)
    assert b.checks == [T0 + 60] and b.shown == []           # checker said "pending": still held
    b.check_result = CONFIRMED
    b.step(T0 + 60 + 8 * 60 + 302)
    assert len(b.shown) == 1
    title, body, urg = b.shown[0]
    assert title == "Lightning STORM: confirmed by satellite" and urg == "critical" and "88 flashes" in body
    assert "88" not in b.pushed[0]["text"] and "confirmed by satellite" in b.pushed[0]["text"]
    b.step(T0 + 5000)
    assert len(b.shown) == 1


def test_gate_not_seen_nearby_is_low_urgency_and_says_why(tmp_path):
    b = sat_box(tmp_path, gate=True)
    b.check_result = {"status": "done", "row": {"t": T0 + 60, "to": "severe", "verdict": "not_confirmed",
                                                "why": "no_rise_within_2000km"}}
    put(b.d, [alert(T0 + 60, "quiet", "severe")])
    b.step(T0 + 1000)
    title, body, urg = b.shown[0]
    assert title == "Radio says SEVERE, satellite sees no rise nearby" and urg == "low"
    assert "distant storms" in body and "interference" in body


def test_gate_announces_anyway_after_the_wait_and_the_verdict_follows(tmp_path):
    b = sat_box(tmp_path, gate=True)
    put(b.d, [alert(T0 + 60, "quiet", "storm")])
    b.step(T0 + 120)
    b.step(T0 + 60 + 25 * 60 + 1)                            # no verdict in 25 minutes
    assert len(b.shown) == 1 and b.shown[0][0].startswith("Lightning activity is STORM")
    assert "not finished" in b.shown[0][1]
    b.check_result = CONFIRMED
    b.step(T0 + 60 + 40 * 60)
    assert len(b.shown) == 2 and b.shown[1][0] == "Confirmed by satellite: 88 flashes within 1000 km"


def test_gate_keeps_the_order_when_quiet_comes_before_the_verdict(tmp_path):
    b = sat_box(tmp_path, gate=True)
    put(b.d, [alert(T0 + 60, "quiet", "storm"), alert(T0 + 300, "storm", "quiet")])
    b.step(T0 + 400)
    assert b.shown == []                                     # the quiet waits for its rise
    b.check_result = CONFIRMED
    b.step(T0 + 60 + 8 * 60 + 1)
    assert [s[0] for s in b.shown] == ["Lightning STORM: confirmed by satellite", "Lightning activity is back to quiet"]
    assert "held_after" not in json.loads((b.d / nt.STATE_NAME).read_text())


def test_gate_gives_up_with_one_message_and_survives_a_restart(tmp_path):
    b = sat_box(tmp_path, gate=True)
    b.cfg["satellite"]["gate_wait_minutes"] = 24 * 60
    put(b.d, [alert(T0 + 60, "quiet", "severe")])
    b.step(T0 + 120)
    b.n = b.make()
    b.check_result = {"status": "error", "why": "NOAA bucket not reachable (URLError)"}
    b.step(T0 + 60 + 6 * 3600 + 400)
    assert len(b.shown) == 1 and "Satellite check not possible" in b.shown[0][1]
    assert b.shown[0][0].startswith("Lightning activity is SEVERE")
