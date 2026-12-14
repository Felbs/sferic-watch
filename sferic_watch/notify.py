"""Tell the user when the storm level changes: a small program of its own, beside the watcher.

    python -m sferic_watch.notify            # run for ever (systemd/sferic-notify.service)
    python -m sferic_watch.notify --once     # look once, announce what is new, exit
    python -m sferic_watch.notify --test     # fire one sample notification and exit

It only READS the watcher's files (``alerts.jsonl``, ``archive/alerts-*.jsonl``, ``state.json``) and keeps its own
memory in ``notify_state.json`` in the same folder (written whole, then renamed). It never talks to the radio or to
the watcher process, so a bug here cannot hurt the radio chain. See docs/ALERTS.md.

What it announces (defaults; ``~/.config/sferic-watch/notify.toml`` changes them, see notify.toml.example):
  * a RISE to storm or severe (urgency critical), and the return to quiet after one of those was announced;
    "active" only when ``announce_active = true`` (urgency normal);
  * each level at most once per ``repeat_minutes`` (a level that flaps does not nag);
  * nothing from before its first start, and nothing older than ``max_age_minutes`` after it was down;
  * once, that the watcher looks dead: ``state.json`` heartbeat older than ``stale_minutes`` while systemd says the
    service is active (or failed). Silent when the service was stopped on purpose (inactive);
  * satellite-checked alerts (``[satellite] gate = true``, the default): a rise is held until the GOES lightning
    satellites have been asked (sferic_watch/glm_check.py, run as a child process with a time limit, about 8-12
    minutes after the alert) and then announced ONCE with the verdict: "confirmed by satellite", "lightning in range
    but no rise", or "satellite sees no rise nearby: probably distant storms or interference" (that last one at low
    urgency). When no verdict comes within ``gate_wait_minutes`` the plain alert goes out, and the verdict follows
    when it comes. A return to quiet waits for the held rise, so the order stays right. With ``gate = false`` the
    alert goes out at once and the satellite's verdict follows as a second message (the old behaviour).

Phone push: one generic webhook, OFF unless ``[webhook] url`` is set. Only the level/time sentence is sent, never a
position and never the satellite counts.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

LEVELS = ("quiet", "active", "storm", "severe")
RANK = {n: i for i, n in enumerate(LEVELS)}
STATE_DIR = "~/.local/state/sferic-watch"
CONFIG = "~/.config/sferic-watch/notify.toml"
STATE_NAME = "notify_state.json"
STATE_SCHEMA = "sferic-watch/notify-state/1"
APP_NAME = "Storm watcher"

DEFAULTS = {
    "notify": {"desktop": True, "announce_active": False, "repeat_minutes": 30.0, "max_age_minutes": 120.0,
               "poll_seconds": 5.0},
    "watchdog": {"enabled": True, "unit": "sferic-watch.service", "stale_minutes": 5.0},
    "webhook": {"url": "", "auth_header": "", "format": "text", "timeout_seconds": 10.0},
    "satellite": {"enabled": True, "notify": True, "gate": True, "gate_wait_minutes": 25.0, "delay_minutes": 8.0, "retry_minutes": 5.0, "give_up_hours": 6.0,
                  "timeout_seconds": 600.0},
}


# ======================================================================================= config and files

def load_config(path: str | None = None) -> dict:
    """DEFAULTS overlaid with the TOML file (missing file = defaults). Unknown keys are ignored."""
    cfg = {k: dict(v) for k, v in DEFAULTS.items()}
    p = os.path.expanduser(path or CONFIG)
    if os.path.exists(p):
        import tomllib
        with open(p, "rb") as fh:
            user = tomllib.load(fh)
        for sec, vals in user.items():
            if sec in cfg and isinstance(vals, dict):
                for k, v in vals.items():
                    if k in cfg[sec]:
                        cfg[sec][k] = v
    return cfg


def read_alerts(state_dir: str, since_t: float | None = None) -> list[dict]:
    """Every alert row of the watcher, in time order, from ``alerts.jsonl`` and the archived days. Rows are found
    again after the daily rotation (the cursor is the alert's own time, not a file offset). A last line that is still
    being written (no newline yet, or not JSON) is left for the next look. ``since_t`` keeps rows with t > since_t
    and skips archive days that cannot hold any."""
    d = os.path.expanduser(state_dir)
    files = sorted(glob.glob(os.path.join(d, "archive", "alerts-*.jsonl")))
    if since_t is not None:
        day = datetime.fromtimestamp(since_t - 86400, timezone.utc).strftime("%Y%m%d")
        files = [f for f in files if os.path.basename(f)[7:15] >= day]
    files.append(os.path.join(d, "alerts.jsonl"))
    rows = {}
    for f in files:
        try:
            with open(f, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        for line in text.split("\n")[:-1]:                 # the piece after the last newline is unfinished
            try:
                r = json.loads(line)
                t = float(r["t"])
            except (ValueError, KeyError, TypeError):
                continue
            if r.get("to") not in RANK or r.get("from") not in RANK:
                continue
            if since_t is None or t > since_t:
                rows[(t, r["to"])] = r
    return [rows[k] for k in sorted(rows)]


def _alert_core(row: dict) -> dict:
    """What a held alert needs later for its words."""
    return {k: row.get(k) for k in ("utc", "t", "from", "to", "ratio", "baseline_source")}


def is_rise(row: dict) -> bool:
    return RANK[row["to"]] > RANK[row["from"]]


def write_json_atomic(path: str, obj: dict) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_state(path: str) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            s = json.load(fh)
        return s if isinstance(s, dict) and "last_t" in s else None
    except (OSError, ValueError):
        return None


# ======================================================================================= words

def _clock(t: float) -> str:
    """'<local> (21:26 UTC)': local wall time first, UTC after it; just UTC when the machine runs on UTC."""
    loc = time.strftime("%H:%M", time.localtime(t))
    utc = time.strftime("%H:%M", time.gmtime(t))
    return f"{utc} UTC" if loc == utc else f"{loc} ({utc} UTC)"


def _times(ratio) -> str:
    if ratio is None:
        return ""
    r = float(ratio)
    n = f"{r:.0f}" if r >= 10 else f"{r:.1f}".rstrip("0").rstrip(".")
    return f"{n}x"


def level_message(row: dict) -> dict:
    """The words for one alert row: {"title", "body", "urgency", "text"} ("text" is the one-line form for a phone)."""
    to, t = row["to"], float(row["t"])
    if to == "quiet":
        title = "Lightning activity is back to quiet"
        body = f"Since {_clock(t)}."
        urgency = "normal"
    else:
        usual = {"hour_band": "the usual for this hour", "rolling_6h": "the level of the last 6 hours"}.get(
            row.get("baseline_source"), "the usual")
        x = _times(row.get("ratio"))
        title = f"Lightning activity is {to.upper()}"
        if x:
            title += f" ({x} {usual})"
        body = (f"Since {_clock(t)}. Much more lightning than usual is being heard by radio. "
                "This is a level, not a distance.")
        urgency = "normal" if to == "active" else "critical"
    return {"title": title, "body": body, "urgency": urgency, "level": to,
            "text": f"{APP_NAME}: {title[0].lower()}{title[1:]}, {_clock(t)}"}


def satellite_message(result: dict) -> dict:
    """The follow-up words for a glm_check result (``{"status": "done", "row": {...}}`` or a give-up). ``text`` (the
    phone form) carries no counts and no distances."""
    row = result.get("row") or {}
    v = row.get("verdict")
    lvl = str(row.get("to", "")).upper()
    when = _clock(float(row["t"])) if row.get("t") is not None else ""
    head = f"the {lvl} alert of {when}" if lvl and when else "the last alert"
    if v == "confirmed":
        ring = row.get("confirmed_ring_km")
        n = (row.get("alert") or {}).get("within_km", {}).get(str(ring))
        mins = row.get("window_min")
        b = (row.get("reference") or {}).get("within_km", {}).get(str(ring))
        title = f"Confirmed by satellite: {n} flashes within {ring} km"
        body = (f"For {head}: the GOES lightning satellite saw {n} flashes within {ring} km of home in {mins} "
                f"minutes ({b} in a quiet {mins} minutes before).")
        text = f"{APP_NAME}: {head} is confirmed by satellite"
    elif v == "not_confirmed":
        title = "Not seen by satellite"
        if row.get("why") == "lightning_present_no_rise":
            title = "Satellite: lightning in range, but no rise"
            body = (f"For {head}: the satellite sees lightning within 1000 km of home, but no more than before the "
                    "alert.")
        else:
            body = f"For {head}: the satellite saw no rise in lightning within 2000 km of home."
        body += " This is not proof of a false alarm: the satellite misses flashes and the radio hears farther."
        text = f"{APP_NAME}: {head} was not seen by satellite (not proof of a false alarm)"
    else:
        title = "Satellite check not possible"
        why = {"no_satellite_data": "the satellite files for that time are missing",
               "no_reference_data": "the satellite files for the quiet comparison time are missing",
               "outside_coverage": "home is outside the satellite's view",
               "no_home_position": "the private home position file was not found",
               "gave_up": "the satellite data could not be fetched in time"}.get(row.get("why") or result.get("why"),
                                                                                "no usable satellite data")
        body = f"For {head}: {why}. The alert is neither confirmed nor denied."
        text = f"{APP_NAME}: satellite check of {head} was not possible"
    return {"title": title, "body": body, "urgency": "normal", "level": "satellite", "text": text}


def gated_message(alert: dict, result: dict) -> dict:
    """ONE message for a held rise: the radio's level together with the satellite's verdict. ``alert`` is the alert
    row, ``result`` the glm_check answer. ``text`` (the phone form) carries no counts and no distances."""
    base = level_message(alert)
    row = result.get("row") or {}
    v, lvl, when = row.get("verdict"), str(alert["to"]).upper(), _clock(float(alert["t"]))
    x = _times(alert.get("ratio"))
    heard = f"The radio hears much more lightning than usual{f' ({x})' if x else ''} since {when}."
    if v == "confirmed":
        ring = row.get("confirmed_ring_km")
        n = (row.get("alert") or {}).get("within_km", {}).get(str(ring))
        b = (row.get("reference") or {}).get("within_km", {}).get(str(ring))
        mins = row.get("window_min")
        return {"title": f"Lightning {lvl}: confirmed by satellite", "urgency": base["urgency"], "level": alert["to"],
                "body": f"{heard} The GOES lightning satellites saw {n} flashes within {ring} km of home in {mins} "
                        f"minutes ({b} in a quiet {mins} minutes before).",
                "text": f"{APP_NAME}: lightning activity is {lvl}, confirmed by satellite, {when}"}
    if v == "not_confirmed" and row.get("why") == "lightning_present_no_rise":
        return {"title": f"Lightning {lvl} by radio; satellite: lightning in range, no rise", "urgency": "normal",
                "level": alert["to"],
                "body": f"{heard} The satellites see lightning within 1000 km of home, but no more than before "
                        "the alert.",
                "text": f"{APP_NAME}: lightning activity is {lvl} by radio; the satellite sees lightning in range "
                        f"but no rise, {when}"}
    if v == "not_confirmed":
        return {"title": f"Radio says {lvl}, satellite sees no rise nearby", "urgency": "low", "level": alert["to"],
                "body": f"{heard} The GOES satellites saw no rise in lightning within 2000 km of home, so this is "
                        "probably distant storms (the radio hears thousands of km at night) or interference. "
                        "Not proof of a false alarm: the satellites miss some flashes.",
                "text": f"{APP_NAME}: {lvl} by radio only, not seen nearby by satellite (probably distant storms or "
                        f"interference), {when}"}
    why = satellite_message(result)["body"].split(": ", 1)[-1]
    return {**base, "body": base["body"] + f" Satellite check not possible: {why}",
            "text": base["text"] + " (satellite check not possible)"}


# ======================================================================================= senders

def _session_env() -> dict:
    """The environment for a session-bus call; under systemd --user the bus address may be missing from a bare env."""
    env = dict(os.environ)
    rt = env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={rt}/bus")
    return env


def send_desktop(title: str, body: str, urgency: str = "normal") -> tuple[bool, str]:
    """Show a desktop notification. Returns (shown, how). First the freedesktop Notify call over the session bus
    with busctl (what Omarchy's own omarchy-notification-send does; every value is one typed argument, and the
    server's notification id comes back as the receipt), then notify-send."""
    u = {"low": 0, "normal": 1, "critical": 2}.get(urgency, 1)
    env = _session_env()
    if shutil.which("busctl"):
        try:
            p = subprocess.run(
                ["busctl", "--user", "--", "call", "org.freedesktop.Notifications", "/org/freedesktop/Notifications",
                 "org.freedesktop.Notifications", "Notify", "susssasa{sv}i",
                 APP_NAME, "0", "weather-storm", title, body, "0", "1", "urgency", "y", str(u), "-1"],
                capture_output=True, text=True, timeout=15, env=env, check=False)
            if p.returncode == 0 and p.stdout.strip().startswith("u "):
                return True, f"busctl Notify, id {p.stdout.split()[-1]}"
        except (OSError, subprocess.SubprocessError):
            pass
    if shutil.which("notify-send"):
        try:
            p = subprocess.run(["notify-send", "-a", APP_NAME, "-u", urgency if urgency in ("low", "normal", "critical")
                                else "normal", "-i", "weather-storm", "--", title, body],
                               capture_output=True, text=True, timeout=15, env=env, check=False)
            if p.returncode == 0:
                return True, "notify-send"
            return False, f"notify-send exit {p.returncode}"
        except (OSError, subprocess.SubprocessError) as e:
            return False, f"notify-send failed ({type(e).__name__})"
    return False, "no notification server reached (busctl and notify-send both failed or are missing)"


def webhook_request(cfg: dict, msg: dict) -> urllib.request.Request | None:
    """The HTTP request for one message, or None when no webhook is configured. The payload is the level/time
    sentence and its urgency, nothing else."""
    url = str(cfg.get("url") or "").strip()
    if not url:
        return None
    if not url.lower().startswith(("https://", "http://")):
        raise ValueError("webhook url must start with https:// or http://")
    prio = {"low": "low", "normal": "default", "critical": "urgent"}.get(msg["urgency"], "default")
    if str(cfg.get("format", "text")).lower() == "json":
        data = json.dumps({"title": APP_NAME, "message": msg["text"], "level": msg["level"],
                           "urgency": msg["urgency"]}).encode()
        headers = {"Content-Type": "application/json"}
    else:                                              # ntfy-style: the body is the text, title and priority headers
        data = msg["text"].encode("utf-8")
        headers = {"Content-Type": "text/plain; charset=utf-8", "Title": APP_NAME, "Priority": prio}
    auth = str(cfg.get("auth_header") or "").strip()
    if auth:
        name, sep, value = auth.partition(":")
        if not sep or not name.strip() or not value.strip():
            raise ValueError('webhook auth_header must look like "Authorization: Bearer <token>"')
        headers[name.strip()] = value.strip()
    headers["User-Agent"] = "storm-notify/1"
    return urllib.request.Request(url, data=data, headers=headers, method="POST")


def send_webhook(cfg: dict, msg: dict, opener=urllib.request.urlopen) -> tuple[bool, str]:
    """POST the message. (sent, how); (False, "off") when not configured. The URL is never put in the result: it
    may hold a secret."""
    try:
        req = webhook_request(cfg, msg)
    except ValueError as e:
        return False, f"bad webhook config: {e}"
    if req is None:
        return False, "off"
    err = "failed"
    for k in range(2):
        try:
            with opener(req, timeout=float(cfg.get("timeout_seconds", 10.0))) as r:
                code = getattr(r, "status", 200)
            if 200 <= int(code) < 300:
                return True, f"webhook http {code}"
            err = f"webhook http {code}"
        except urllib.error.HTTPError as e:
            err = f"webhook http {e.code}"
        except Exception as e:                         # noqa: BLE001  a push must never stop the notifier
            err = f"webhook failed ({type(e).__name__})"
        if k == 0:
            time.sleep(2)
    return False, err


def unit_state(unit: str) -> str:
    """systemd's word for the watcher service: active, inactive, failed, activating, deactivating; 'unknown' when
    systemctl cannot be asked."""
    try:
        p = subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True, text=True, timeout=10,
                           env=_session_env(), check=False)
        return (p.stdout.strip().splitlines() or ["unknown"])[0]
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_satellite_check(state_dir: str, t: float, timeout: float = 600.0) -> dict:
    """Run sferic_watch.glm_check for the alert at time ``t`` in a child process (its own memory, a time limit).
    Returns its JSON answer: {"status": "done", "row": ...} | {"status": "pending", ...} | {"status": "error", ...}."""
    try:
        p = subprocess.run([sys.executable, "-m", "sferic_watch.glm_check", "check", "--t", repr(float(t)),
                            "--state-dir", state_dir], capture_output=True, text=True, timeout=timeout, check=False,
                           cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        lines = [ln for ln in p.stdout.strip().splitlines() if ln.startswith("{")]
        return json.loads(lines[-1]) if lines else {"status": "error", "why": f"checker exit {p.returncode}"}
    except subprocess.TimeoutExpired:
        return {"status": "error", "why": "checker timed out"}
    except (OSError, ValueError) as e:
        return {"status": "error", "why": f"checker failed ({type(e).__name__})"}


# ======================================================================================= the notifier

class Notifier:
    """One look at a time (``step``). Everything that touches the outside is a replaceable callable, so the tests
    run without a desktop, a network, systemd or a satellite."""

    def __init__(self, state_dir: str = STATE_DIR, cfg: dict | None = None, *, desktop=send_desktop,
                 webhook=send_webhook, unit=unit_state, checker=run_satellite_check, now=time.time, log=None):
        self.dir = os.path.expanduser(state_dir)
        self.cfg = cfg or load_config()
        self.desktop, self.webhook, self.unit, self.checker, self.now = desktop, webhook, unit, checker, now
        self.log = log or (lambda s: print(s, flush=True))
        self.state_path = os.path.join(self.dir, STATE_NAME)
        self.state = load_state(self.state_path)
        self.first_start = self.state is None
        if self.state is None:
            self.state = {"schema": STATE_SCHEMA, "last_t": None, "announced": {}, "told_high": False,
                          "pending_checks": [], "watchdog": {"stale_since": None, "notified": False}}
        self.state.setdefault("announced", {})
        self.state.setdefault("pending_checks", [])
        self.state.setdefault("watchdog", {"stale_since": None, "notified": False})
        self._saved = None

    # ---------------------------------------------------------------- plumbing

    def save(self) -> None:
        s = json.dumps(self.state, sort_keys=True)
        if s != self._saved and os.path.isdir(self.dir):
            write_json_atomic(self.state_path, self.state)
            self._saved = s

    def announce(self, msg: dict) -> bool:
        shown = False
        if self.cfg["notify"].get("desktop", True):
            try:
                shown, how = self.desktop(msg["title"], msg["body"], msg["urgency"])
            except Exception as e:                     # noqa: BLE001
                shown, how = False, f"desktop failed ({type(e).__name__})"
            self.log(f"desktop: {'shown' if shown else 'NOT shown'} [{how}] {msg['title']}")
        try:
            sent, how = self.webhook(self.cfg["webhook"], msg)
        except Exception as e:                         # noqa: BLE001
            sent, how = False, f"webhook failed ({type(e).__name__})"
        if how != "off":
            self.log(f"phone push: {'sent' if sent else 'NOT sent'} [{how}]")
        return shown or sent

    # ---------------------------------------------------------------- alerts

    def decide(self, row: dict) -> str | None:
        """Should this alert row be announced? Returns None for yes, else the reason for staying silent. Updates the
        memory of what the user was told (rate limit, "told about a storm")."""
        st, n = self.state, self.cfg["notify"]
        to, t = row["to"], float(row["t"])
        if to == "quiet":
            if not st.get("told_high"):
                return "no storm was announced before it"
        elif not is_rise(row):
            return "a step down, not a rise"
        elif to == "active" and not n.get("announce_active", False):
            return "active is not announced (announce_active = false)"
        if self.now() - t > float(n["max_age_minutes"]) * 60:
            if to == "quiet":
                st["told_high"] = False
            return "too old"
        last = st["announced"].get(to)
        if last is not None and 0 <= t - float(last) < float(n["repeat_minutes"]) * 60:
            if to == "quiet":
                st["told_high"] = False
            return f"{to} was already announced less than {n['repeat_minutes']:g} minutes before"
        st["announced"][to] = t
        st["told_high"] = to != "quiet"
        return None

    def poll_alerts(self) -> int:
        st = self.state
        if st["last_t"] is None:                       # first start: remember where history ends, replay nothing
            rows = read_alerts(self.dir)
            st["last_t"] = float(rows[-1]["t"]) if rows else self.now()
            self.log(f"first start: {len(rows)} earlier alerts are not replayed")
            return 0
        rows = read_alerts(self.dir, since_t=float(st["last_t"]))
        n = 0
        sat = self.cfg["satellite"]
        for row in rows:
            why = self.decide(row)
            announced = why is None
            check = sat.get("enabled", True) and is_rise(row) \
                and self.now() - float(row["t"]) < float(sat["give_up_hours"]) * 3600
            hold = announced and check and sat.get("gate", True)
            if hold:
                self.log(f"alert {row['from']} -> {row['to']} at {row.get('utc')}: held for the satellite check")
            elif announced and row["to"] == "quiet" and any(j.get("hold") for j in st["pending_checks"]):
                st.setdefault("held_after", []).append(_alert_core(row))
                self.log(f"alert -> quiet at {row.get('utc')}: waits for the held rise")
            elif announced:
                self.announce(level_message(row))
                n += 1
            else:
                self.log(f"alert {row['from']} -> {row['to']} at {row.get('utc')}: not announced ({why})")
            if check:
                st["pending_checks"].append({"t": float(row["t"]), "to": row["to"], "announced": announced and not hold,
                                             "hold": hold, "alert": _alert_core(row),
                                             "due": float(row["t"]) + float(sat["delay_minutes"]) * 60, "tries": 0})
            st["last_t"] = float(row["t"])
        return n

    # ---------------------------------------------------------------- satellite follow-up

    def poll_checks(self) -> None:
        sat, st = self.cfg["satellite"], self.state
        keep = []
        for job in st["pending_checks"]:
            now = self.now()
            alert = job.get("alert") or {"t": job["t"], "to": job["to"], "from": "quiet"}
            if job.get("hold") and now - job["t"] > float(sat.get("gate_wait_minutes", 25.0)) * 60:
                self.announce({**level_message(alert), "body": level_message(alert)["body"]
                               + " The satellite check is not finished yet; its answer follows."})
                self.log(f"held {job['to']} alert: no satellite verdict in {sat.get('gate_wait_minutes')} min, "
                         "announced without it")
                job["hold"], job["announced"] = False, True
            if now < job["due"]:
                keep.append(job)
                continue
            res = self.checker(self.dir, job["t"], float(sat.get("timeout_seconds", 600.0)))
            status = res.get("status")
            if status == "done":
                v = (res.get("row") or {}).get("verdict")
                self.log(f"satellite check of the {job['to']} alert: {v}")
                if job.get("hold"):
                    self.announce(gated_message(alert, res))
                elif job.get("announced") and sat.get("notify", True):
                    self.announce(satellite_message(res))
                continue
            job["tries"] = int(job.get("tries", 0)) + 1
            if now - job["t"] > float(sat["give_up_hours"]) * 3600:
                self.log(f"satellite check of the {job['to']} alert: gave up after {job['tries']} tries "
                         f"({res.get('why', status)})")
                gave = {"status": "gave_up", "why": "gave_up", "row": {"t": job["t"], "to": job["to"], "why": "gave_up"}}
                if job.get("hold"):
                    self.announce(gated_message(alert, gave))
                elif job.get("announced") and sat.get("notify", True):
                    self.announce(satellite_message(gave))
                continue
            job["due"] = now + float(sat["retry_minutes"]) * 60
            self.log(f"satellite check of the {job['to']} alert: not yet ({res.get('why', status)}), "
                     f"again in {sat['retry_minutes']:g} min")
            keep.append(job)
        st["pending_checks"] = keep
        if st.get("held_after") and not any(j.get("hold") for j in keep):
            for row in st.pop("held_after"):          # a return to quiet that waited for its held rise
                self.announce(level_message(row))

    # ---------------------------------------------------------------- is the watcher alive

    def poll_watchdog(self) -> None:
        wd_cfg, wd = self.cfg["watchdog"], self.state["watchdog"]
        if not wd_cfg.get("enabled", True):
            return
        now = self.now()
        stale_s = float(wd_cfg["stale_minutes"]) * 60
        hb = None
        try:
            with open(os.path.join(self.dir, "state.json"), "r", encoding="utf-8") as fh:
                hb = float(json.load(fh)["heartbeat_t"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        fresh = hb is not None and now - hb <= stale_s
        if fresh:
            if wd.get("notified"):
                self.announce({"title": "Storm watcher is running again", "level": "watcher", "urgency": "normal",
                               "body": "The lightning listener reports again. Alerts work.",
                               "text": f"{APP_NAME}: the lightning listener is running again"})
            wd["stale_since"], wd["notified"] = None, False
            return
        state = self.unit(wd_cfg["unit"])
        if state not in ("active", "activating", "failed"):   # stopped on purpose (inactive), or cannot tell: silent
            wd["stale_since"], wd["notified"] = None, False
            return
        if wd.get("stale_since") is None:
            wd["stale_since"] = now                    # a restart also shows an old heartbeat for a moment: wait
            return
        if wd.get("notified") or now - float(wd["stale_since"]) < 90:
            return
        mins = None if hb is None else int((now - hb) // 60)
        ago = "has no status file" if mins is None else f"has not reported for {mins} minutes"
        how = "stopped with an error" if state == "failed" else "is supposed to be running but " + ago
        self.announce({"title": "Storm watcher is not working", "level": "watcher", "urgency": "critical",
                       "body": f"The lightning listener {how}. There are no lightning alerts until it recovers.",
                       "text": f"{APP_NAME}: the lightning listener is not working, {_clock(now)}"})
        wd["notified"] = True

    # ---------------------------------------------------------------- loop

    def step(self) -> None:
        for part in (self.poll_alerts, self.poll_checks, self.poll_watchdog):
            try:
                part()
            except Exception as e:                     # noqa: BLE001  one bad look must not end the notifier
                self.log(f"{part.__name__} failed: {type(e).__name__}: {e}")
        self.save()

    def run(self) -> None:
        self.log(f"storm notifier running; watching {self.dir.replace(os.path.expanduser('~'), '~')}")
        while True:
            self.step()
            time.sleep(max(1.0, float(self.cfg["notify"].get("poll_seconds", 5.0))))


SAMPLE = {"utc": "", "t": 0.0, "from": "quiet", "to": "severe", "reason": "rate", "statistic": "two_band_excess",
          "stat_per_min": 1419.0, "baseline_per_min": 80.74, "baseline_source": "hour_band", "ratio": 17.57,
          "trusted_recent": 5, "live": "live-2"}


def run_test(cfg: dict) -> int:
    """Fire one sample notification (and the webhook when configured). Exit code 0 when the desktop took it."""
    msg = level_message({**SAMPLE, "t": time.time()})
    msg["title"] = "TEST - " + msg["title"]
    msg["text"] = msg["text"].replace(f"{APP_NAME}: ", f"{APP_NAME} TEST: ", 1)
    msg["body"] = "This is only a test of the storm notifier. " + msg["body"]
    shown, how = send_desktop(msg["title"], msg["body"], msg["urgency"])
    print(f"desktop notification: {'shown' if shown else 'NOT shown'} [{how}]")
    print(f"  title: {msg['title']}\n  body:  {msg['body']}")
    sent, whow = send_webhook(cfg["webhook"], msg)
    print("phone push: off (no [webhook] url configured)" if whow == "off"
          else f"phone push: {'sent' if sent else 'NOT sent'} [{whow}]\n  text:  {msg['text']}")
    return 0 if shown else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Desktop (and optional phone) notifications for sferic-watch storm levels")
    ap.add_argument("--state-dir", default=STATE_DIR, help="the watcher's folder (default %(default)s)")
    ap.add_argument("--config", default=CONFIG, help="TOML settings (default %(default)s; optional)")
    ap.add_argument("--once", action="store_true", help="look once, announce what is new, exit")
    ap.add_argument("--test", action="store_true", help="fire one sample notification and exit")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.test:
        return run_test(cfg)
    n = Notifier(a.state_dir, cfg)
    if a.once:
        n.step()
        return 0
    try:
        n.run()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
