"""storm_panel.py - sferic-watch's storm scope (http://127.0.0.1:8647).

Reads a folder of session files and serves them to tools/storm_scope.html. It never touches the radio; it only
reads files.

What it reads (engine v2, plan step 6): ``<id>.session.json`` files written by ``sferic_watch.report`` (schema in
sferic_watch/schema.json), for example from

    python -m sferic_watch.cli analyze FILE.cs16 --out DIR
    python tools/storm_panel.py --session DIR

Each minute of each capture becomes one point ("leg") on the intensity curve: gated events per minute, with the
residual 120 Hz comb share as the house-vs-sky dial (the SKY % tile is chance-corrected, ``sky_share``: pure sky
reads 100 %, not the 86 % that 1 - comb share gives). Labels carry MM-DD when the folder spans several UTC dates. A minute is drawn HOLLOW and its number greyed when the
report marks it untrusted: comb share above 0.25 (chance is 0.144) or more than 20 % of its time blanked by the
mains gate. The lightning-jump banner only compares trusted minutes, so a porch light switching on can no longer
look like a 40x storm jump.

Dropped on purpose: per-tweek range. The July tweek fit sits on its own cutoff bound (plan step 7: 29 of 77 fits
within 0.5 Hz of it), so no distance or ceiling is published until the tweek audit passes. The range card is
hidden.

Older session folders (``vlf_HHMMSS.json`` with ``impulses_per_min`` and ``impulse_t``) still load, one leg per
file, judged by the same comb-share rule; their tweek numbers are ignored for the same reason.

Live view: ``--live STATE_DIR`` reads the live watcher's files instead (``sferic_watch.live``, default state dir
``~/.local/state/sferic-watch``): the last ``--live-minutes`` (720) lines of ``minutes.jsonl`` (plus yesterday's
archive file when today's is short) become the legs, with the same trust rule, and the banner shows the watcher's
own storm level from ``state.json`` (level, stat against baseline) when it is above quiet; otherwise the jump rule
below. A stale heartbeat (over 60 s) is shown in the banner too.

Live lightning page (the upgraded storm_scope.html). In live mode the panel also serves:

  /events.json?since=T   the watcher's recent clicks from events.jsonl (tailed by byte offset, last 30 min), as
                         [t, peak_db, width_us, flags] rows (flags 1 confirmed, 2 two-band, 4 hum block), plus the
                         replay delay. Events land 61-121 s after they happen, so the page REPLAYS them at their
                         real relative times about 2 minutes late, and says so.
  /glm.json?after=SEQ    live GOES GLM flashes of the last 30 minutes (public NOAA positions, energy, area, duration,
                         group count, rough span), flash counts per distance ring, the nearest flash as a wide bin,
                         the biggest flashes, "megaflash watch" candidates, and the click <-> flash matcher (below).
                         Fetched by a background thread only while a page has asked for it in the last 2 minutes.
  /home.json             the station position for the map's home marker and rings: the ONLY response that holds it
                         (omitted with --hide-home). Every other response carries counts, rates and >= 250 km bins;
                         with --hide-home /glm.json also drops those bins, the ring counts, day/night at the station
                         and the click -> flash links (see redact_glm).
  /basemap.json          country and state outlines (Natural Earth, fetched once, whole-world static files, cached in
                         ~/.cache/sferic-watch/); the page draws the map itself: no tile server ever sees a viewport.
  /snip.json?kind=K      the newest raw 4.1 ms snippet of a kind (0 two-band, 1 confirmed, 2 low band only) from
                         snips/, as a waveform and a coarse spectrum. Raw material, not a classifier.

Matcher: a click at time t "lines up" with a GLM group at distance d (within 2000 km) when
|t - (t_group + L + d / (0.89 c))| <= 8.5 ms (the bench's lag model, bench/glm_truth.py; 3.75 ms per 1000 km). The
live radio's stamps already have the recorder's 26 ms removed (sferic_watch/radio.py STAMP_OFFSET_S), so the prior
L is 0 ms; L is refitted online from a lag histogram when its peak is clear. The chance rate comes from re-running
the identical match with the GLM times shifted by 8 control offsets of 5-58 s (bench/glm_truth.make_shifts), so the
page can say "N clicks lined up; about C would by pure luck". Any single match is only "likely".

Privacy: the station position is read from station.json (sferic_watch.glm_check.load_home) inside this process.
Distances are computed here and leave only as ring counts and wide bins; NOAA requests carry time prefixes and file
names only. The server binds 127.0.0.1.

    python tools/storm_panel.py --session <dir> [--port 8647]
    python tools/storm_panel.py --live [STATE_DIR] [--port 8647] [--no-glm] [--hide-home]
"""
import argparse
import io
import json
import math
import os
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sferic_watch.live import alert_rate  # noqa: E402
from sferic_watch import glm_check  # noqa: E402

HERE = Path(__file__).resolve().parent
COMB_TRUST_MAX = 0.25      # same rules as sferic_watch.report (kept here so the panel runs without the package)
GATED_TRUST_MAX = 0.20
COMB_CHANCE = 2 * 0.6 / (1000.0 / 120.0)   # 0.144: comb share of independent (pure sky) events


def sky_share(comb, chance=COMB_CHANCE):
    """Estimated share of events NOT locked to the mains comb, for the SKY % tile. A raw (1 - comb share) reads
    about 86 % for pure sky, because 14.4 % of independent intervals land on the comb by chance. A mix of a
    fraction b of buzz intervals (comb 1) and 1 - b independent ones (comb = chance) reads comb = b + (1 - b) chance,
    so b = (comb - chance) / (1 - chance); sky = 1 - b, clipped to [0, 1]. None when there is no comb share."""
    if comb is None:
        return None
    b = (float(comb) - chance) / (1.0 - chance)
    return round(min(1.0, max(0.0, 1.0 - b)), 3)


def powerline_frac(impulse_t):
    """Fraction of inter-impulse intervals within 0.6 ms of a multiple of 8.333 ms (chance 0.144 for independent
    impulses). For the older session files only; v2 sessions carry it as comb_share."""
    if len(impulse_t) < 10:
        return None
    iei = np.diff(np.asarray(impulse_t)) * 1000.0
    ph = iei / (1000.0 / 120.0)
    on = np.abs(ph - np.round(ph)) * (1000.0 / 120.0) < 0.6
    return round(float(np.mean(on)), 2)


def _when(utc, t0_s):
    """UTC datetime of a minute from the capture's start time plus its offset; None when there is no start time."""
    try:
        return datetime.fromisoformat(utc) + timedelta(seconds=float(t0_s))
    except (TypeError, ValueError):
        return None


def _hhmm(utc, t0_s, fallback):
    """HH:MM of a minute from the capture's start time plus its offset; the fallback label when there is none."""
    w = _when(utc, t0_s)
    return w.strftime("%H:%M") if w else fallback


def date_labels(legs):
    """When the legs span more than one UTC date, prefix every dated label with MM-DD, so minutes from different
    nights are told apart on the time axis (labels are HH:MM only within one date)."""
    days = {g["day"] for g in legs if g.get("day")}
    if len(days) > 1:
        for g in legs:
            if g.get("day"):
                g["hhmm"] = f"{g['day'][5:]} {g['hhmm']}"
    return legs


def legs_from_v2(doc):
    """Per-minute legs of one v2 session document."""
    cap = doc.get("capture", {})
    out = []
    for m in doc.get("minutes", []):
        hhmm = _hhmm(cap.get("utc_start"), m["t0_s"], f"{cap.get('id', '?')}+{int(m['t0_s'] // 60)}m")
        w = _when(cap.get("utc_start"), m["t0_s"])
        out.append({
            "stamp": hhmm.replace(":", "") + "00", "hhmm": hhmm, "day": w.strftime("%Y-%m-%d") if w else None,
            "capture": cap.get("id"), "sky": sky_share(m["comb_share"]),
            "utc_start": cap.get("utc_start"), "t0_s": m["t0_s"], "secs": m["dur_s"],
            "rate": m["rate_per_min"], "n": m["n_events"], "pl_frac": m["comb_share"],
            "gated_frac": m["gated_frac"], "hum_frac": m["hum_frac"],
            "v2_rate": m["v2_per_min"], "v2_chance": m["v2_chance_per_min"],
            "trusted": bool(m["trusted"]), "why": list(m["untrusted_because"]),
            "detector_version": doc.get("detector_version"),
            "n_tweeks": None, "h_km": None, "d_km": [], "carriers": {}})
    return out


def legs_from_legacy(p, d):
    """One leg from an older vlf_HHMMSS.json leg summary (no gate information: trust from the comb share only)."""
    stamp = p.stem.split("_")[1]
    pl = powerline_frac(d.get("impulse_t", []))
    why = ["comb_share"] if pl is not None and pl > COMB_TRUST_MAX else []
    return [{"stamp": stamp, "hhmm": f"{stamp[:2]}:{stamp[2:4]}", "day": None, "capture": p.stem, "sky": sky_share(pl), "utc_start": None, "t0_s": 0.0,
             "secs": d.get("secs"), "rate": d.get("impulses_per_min"), "n": d.get("n_impulses"), "pl_frac": pl,
             "gated_frac": None, "hum_frac": None, "v2_rate": None, "v2_chance": None,
             "trusted": not why, "why": why, "detector_version": "legacy",
             "n_tweeks": None, "h_km": None, "d_km": [], "carriers": d.get("carriers", {})}]


def load_session(session):
    """All legs in a session folder, oldest first: v2 ``*.session.json`` files when there are any, else the older
    ``vlf_*.json`` leg files."""
    session = Path(session)
    v2 = sorted(session.glob("*.session.json"))
    legs = []
    if v2:
        docs = []
        for p in v2:
            try:
                docs.append(json.loads(p.read_text()))
            except (OSError, ValueError):
                continue
        docs.sort(key=lambda d: (d.get("capture", {}).get("utc_start") or "", d.get("capture", {}).get("id", "")))
        for d in docs:
            legs += legs_from_v2(d)
        return date_labels(legs)
    for p in sorted(session.glob("vlf_*.json")):
        try:
            legs += legs_from_legacy(p, json.loads(p.read_text()))
        except (OSError, ValueError, IndexError):
            continue
    return legs


def legs_from_live_minute(m):
    """One leg from a live ``minutes.jsonl`` record."""
    w = None
    try:
        w = datetime.fromisoformat(m["utc"].replace("Z", "+00:00"))
    except (KeyError, ValueError):
        pass
    hhmm = w.strftime("%H:%M") if w else "?"
    return {"stamp": hhmm.replace(":", "") + "00", "hhmm": hhmm, "day": w.strftime("%Y-%m-%d") if w else None,
            "capture": f"live seg {m.get('segment')}", "sky": sky_share(m.get("comb_share")),
            "utc_start": m.get("utc"), "t0_s": 0.0, "secs": m.get("dur_s"),
            "rate": m.get("rate_per_min"), "n": m.get("n_events"), "pl_frac": m.get("comb_share"),
            "gated_frac": m.get("gated_frac"), "hum_frac": m.get("hum_frac"),
            "v2_rate": m.get("v2_per_min"), "v2_chance": m.get("v2_chance_per_min"),
            "conf_rate": m.get("conf_per_min"),
            # usable the way the storm alert judges it: trusted, or only mildly mains-gated (rate scaled back up)
            "trusted": alert_rate(m) is not None, "why": list(m.get("untrusted_because") or []),
            "detector_version": m.get("engine"),
            "comb_chance": m.get("comb_chance"), "rate_open": m.get("rate_open_per_min"),
            "periodic_share": m.get("periodic_share"), "periodic_z": m.get("periodic_z"),
            "naa_dbfs": (m.get("health") or {}).get("naa_dbfs"), "naa_db": (m.get("health") or {}).get("naa_db"),
            "floor_dbfs": (m.get("health") or {}).get("floor_dbfs"),
            "n_tweeks": None, "h_km": None, "d_km": [], "carriers": {}}


def _tail_lines(path, n):
    """The last n complete lines of a file (reads back far enough; a cut first line is dropped)."""
    if n <= 0:
        return []
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            back = 4096 * (n + 1)
            while True:
                start = max(0, size - back)
                f.seek(start)
                lines = f.read().splitlines()
                if start > 0:
                    lines = lines[1:]
                if len(lines) >= n or start == 0:
                    return lines[-n:]
                back *= 4
    except OSError:
        return []


def load_live(state_dir, max_minutes=720):
    """(legs, state) of a live watcher's state dir: the last ``max_minutes`` minute records (today's file, topped up
    from the newest archived day) and state.json (None when missing)."""
    d = Path(state_dir).expanduser()
    lines = _tail_lines(d / "minutes.jsonl", max_minutes)
    if len(lines) < max_minutes:
        arch = sorted((d / "archive").glob("minutes-*.jsonl"))
        if arch:
            lines = _tail_lines(arch[-1], max_minutes - len(lines)) + lines
    legs = []
    for ln in lines:
        try:
            m = json.loads(ln)
        except ValueError:
            continue
        if not isinstance(m, dict) or m.get("gap"):        # gap rows mark missing minutes, they are not legs
            continue
        legs.append(legs_from_live_minute(m))
    try:
        state = json.loads((d / "state.json").read_text())
    except (OSError, ValueError):
        state = None
    return date_labels(legs), state


def live_alert(state, legs):
    """Banner for the live view: the watcher's own level when above quiet, a stale-heartbeat warning, else the
    jump rule on the trusted legs."""
    msgs = []
    if state:
        age = time.time() - float(state.get("heartbeat_t") or 0)
        if state.get("status") != "running" or age > 60:
            msgs.append(f"WATCHER {str(state.get('status', '?')).upper()} (heartbeat {age:.0f} s ago)")
        a = state.get("alert") or {}
        if a.get("level", 0) > 0:
            if "stat_per_min" in a:                     # live-2: two-band rate above chance
                stat, base, unit = a.get("stat_per_min"), a.get("baseline_per_min"), "two-band/min"
            else:                                       # a state.json written by live-1: confirmed rate
                stat, base, unit = a.get("stat_conf_per_min"), a.get("baseline_conf_per_min"), "confirmed/min"
            msgs.append(f"STORM LEVEL {a.get('name', '?').upper()}: {stat} {unit} vs baseline {base} "
                        f"({a.get('baseline_source')})")
        if a.get("hold") == "frontend_step":            # the level cannot rise: say so instead of showing a calm sky
            fs = a.get("frontend_step") or {}
            msgs.append(f"STORM LEVEL BLIND: receiver changed at {str(fs.get('utc', '?'))[11:16]}Z "
                        f"(NAA +{fs.get('naa_step_db', '?')} dB), baseline being learned again")
    j = jump_alert(legs)
    if j:
        msgs.append(j["msg"])
    return {"jump": True, "msg": " | ".join(msgs)} if msgs else None


def latest_carrier_trace(session, max_pts=600):
    npys = sorted(Path(session).glob("naa_*.npy"))
    if not npys:
        return None
    cs = np.load(npys[-1])
    step = max(1, len(cs) // max_pts)
    cs = cs[::step]
    return {"stamp": npys[-1].stem.split("_")[1],
            "t": [round(float(x), 1) for x in cs[:, 0]],
            "series": {name: [round(float(v), 6) for v in cs[:, 1 + i]]
                       for i, name in enumerate(
                           ("NAA_24.0", "NLK_24.8", "NML_25.2"))}}


def jump_alert(legs):
    """Lightning jump: latest TRUSTED rate vs the median of the three trusted legs before it. More than 2x (and over
    100/min) = JUMP. Untrusted legs (comb share or blanking too high) never take part."""
    sky = [g for g in legs if g["rate"] and g.get("trusted", True)]
    if len(sky) < 2:
        return None
    cur = sky[-1]
    prior = [g["rate"] for g in sky[-4:-1]]
    ref = sorted(prior)[len(prior) // 2]
    if ref > 0 and cur["rate"] > 2.0 * ref and cur["rate"] > 100:
        return {"jump": True,
                "msg": f"LIGHTNING JUMP at {cur['hhmm']}: "
                       f"{cur['rate']:.0f}/min vs {ref:.0f}/min median - "
                       "severity escalating (10-30 min lead is typical)"}
    return None


# Added to the served page: hollow points and greyed rate / SKY % tiles follow the report's "trusted" flag (in live mode:
# usable by the storm level), and the retired tweek range card is hidden if a page still has one.
TRUST_JS = """
<style>.sw-grey{opacity:.35}</style>
<script id="sw-trust">
"use strict";
(function(){
  const of = window.fetch;
  window.fetch = async function(u, o){
    const r = await of(u, o);
    if (String(u).indexOf("storm.json") >= 0) { try { window.__sw = await r.clone().json(); } catch(e){} }
    return r;
  };
  const draw = drawSeries;
  drawSeries = function(svg, xs, ys, opts){
    if (svg.id === "rate" && window.__sw)
      opts = {hollow: window.__sw.legs.map(g => g.trusted === false)};
    draw(svg, xs, ys, opts);
    if (svg.id !== "rate" || !window.__sw) return;
    const legs = window.__sw.legs, last = legs[legs.length-1];
    const sk = document.getElementById("t_sky");      // chance-corrected sky share, not 1 - comb share
    if (sk && last) sk.textContent = last.sky == null ? "\u2013" : Math.round(last.sky * 100);
    for (const id of ["t_rate", "t_sky"]) {
      const e = document.getElementById(id);
      const bad = last && last.trusted === false;
      e.classList.toggle("sw-grey", !!bad);
      e.title = bad ? "untrusted: " + last.why.join(", ") : "";
    }
  };
  const card = document.getElementById("range");
  if (card && card.closest(".card")) card.closest(".card").style.display = "none";
  const note = document.querySelector("#rate") && document.querySelector("#rate").parentNode.querySelector(".note");
  if (note) note.textContent = "one point per minute of gated clicks. Hollow (and a grey number in the tiles) = " +
    "not trusted: the 120 Hz mains rhythm share is over 0.25 (pure sky gives 0.144 by chance) or over 20% of the " +
    "minute was blanked by the mains gate. The red alert banner at the top of the page compares trusted minutes " +
    "only. SKY % is the share of clicks NOT in the house-power rhythm, corrected for chance (pure sky reads 100).";
  if (typeof poll === "function") poll();     // the page's first poll ran before this overlay was in place
})();
</script>
"""


def served_page():
    """storm_scope.html with the trust overlay inserted before </body>."""
    page = (HERE / "storm_scope.html").read_bytes()
    i = page.rfind(b"</body>")
    return page[:i] + TRUST_JS.encode() + page[i:] if i >= 0 else page + TRUST_JS.encode()


# ================================================================================================ live clicks

EVENT_KEEP_S = 1800.0              # clicks held in memory for the page and the matcher
EVENT_FIRST_READ = 2_000_000       # bytes read back from the end of events.jsonl on the first look
F_CONF, F_COINC, F_HUM = 1, 2, 4   # the same bits as sferic_watch.snips


def event_row(d):
    """[t, peak_db, width_us, flags] of one events.jsonl record, or None."""
    try:
        t = float(d["t"])
    except (KeyError, TypeError, ValueError):
        return None
    flags = (F_CONF if d.get("conf") else 0) | (F_COINC if d.get("coinc_hi") else 0) | (F_HUM if d.get("hum") else 0)
    pk, w = d.get("peak_db"), d.get("width_us")
    return [round(t, 4), None if pk is None else round(float(pk), 2), None if w is None else float(w), flags]


class EventTail:
    """events.jsonl followed by byte offset: each ``poll`` reads only what was appended since the last one (a new
    file after the midnight rotation is noticed by its inode or a shrink). Holds the last EVENT_KEEP_S seconds."""

    def __init__(self, path, keep_s=EVENT_KEEP_S):
        self.path, self.keep_s = Path(path), keep_s
        self.rows, self.off, self.ino, self.buf = [], None, None, b""
        self.lock = threading.Lock()

    def poll(self):
        with self.lock:
            try:
                st = self.path.stat()
            except OSError:
                return self.rows
            if self.off is None or st.st_ino != self.ino or st.st_size < self.off:
                first = self.off is None
                self.ino, self.buf = st.st_ino, b""
                self.off = max(0, st.st_size - EVENT_FIRST_READ) if first else 0
                if self.off > 0:                       # started mid-line: drop the cut first line
                    with open(self.path, "rb") as f:
                        f.seek(self.off)
                        f.readline()
                        self.off = f.tell()
            if st.st_size > self.off:
                with open(self.path, "rb") as f:
                    f.seek(self.off)
                    data = f.read(st.st_size - self.off)
                self.off += len(data)
                lines = (self.buf + data).split(b"\n")
                self.buf = lines.pop()                 # an unfinished last line waits for the next poll
                new = []
                for ln in lines:
                    try:
                        r = event_row(json.loads(ln))
                    except ValueError:
                        continue
                    if r:
                        new.append(r)
                self.rows.extend(new)
                self.rows.sort(key=lambda r: r[0])
            if self.rows:
                cut = self.rows[-1][0] - self.keep_s
                if self.rows[0][0] < cut:
                    self.rows = [r for r in self.rows if r[0] >= cut]
            return self.rows


def replay_delay(state):
    """Seconds behind real time the page should replay clicks so a minute is always committed before it plays: one
    minute of events plus the chain's commit delay (median about 68 s) plus a margin."""
    chain = (state or {}).get("chain") or {}
    d = chain.get("delay_s_median")
    try:
        d = float(d)
    except (TypeError, ValueError):
        d = 68.0
    return round(min(600.0, max(70.0, d + 60.0 + 10.0)), 1)


def events_payload(rows, since=None, state=None, now=None, max_age=EVENT_KEEP_S):
    """The clicks after ``since`` (default: the last 10 minutes), newest last, with the replay delay."""
    now = time.time() if now is None else now
    lo = now - max_age
    if since is not None:
        lo = max(lo, float(since))
    else:
        lo = max(lo, now - 600.0)
    ev = [r for r in rows if r[0] > lo]
    return {"available": True, "now": now, "newest_t": rows[-1][0] if rows else None,
            "delay_s": replay_delay(state), "ev": ev,
            "fields": ["t", "peak_db", "width_us", "flags"], "flags": {"conf": F_CONF, "two_band": F_COINC,
                                                                       "hum": F_HUM}}


# ================================================================================================ GOES GLM

GLM_WINDOW_S = 1800.0          # flashes kept and shown
GLM_ACTIVE_S = 120.0           # fetch only while a page asked for /glm.json this recently
GLM_CYCLE_S = 20.0             # one GLM file
RING_EDGES = (0, 500, 1000, 2000, 4000)
# the station's measured share of GLM flashes it hears, by distance (README "Range curve", v2, group rule)
RECALL = {"0-500 km": (0.87, "about 87 % (one storm)"), "500-1000 km": (0.52, "about half"),
          "1000-2000 km": (0.10, "about 1 in 10"), "2000-4000 km": (0.05, "2-8 %"),
          "over 4000 km": (0.001, "about 1 in 1000")}
BIN_EDGES = (250, 500, 1000, 2000, 4000)       # distance bins for anything about ONE flash (never finer than 250 km)
MEGA_SPAN_KM = 100.0           # "megaflash watch": a flash spanning this far, or one over NOAA's 3.3 s limit (quality 5)
C_KM_S = 299792.458
V_FRAC = 0.89                  # waveguide group speed / c measured by the bench (3.75 ms per 1000 km)
V_KM_S = V_FRAC * C_KM_S
LAG_PRIOR_S = 0.0              # live stamps already have the recorder's 26 ms removed (radio.STAMP_OFFSET_S)
MATCH_W_S = 0.0085             # match window: 90 % of the bench's lag core
MATCH_CAP_KM = 2000.0          # beyond this the radio hears almost nothing and chance dominates
CTRL_PAD_S = 60.0              # GLM needed this far either side of a click before it counts (control shifts)
N_SHIFTS = 8
LAG_HALF_S, LAG_STEP_S = 0.050, 0.001


def make_shifts(n=N_SHIFTS, lo=5.0, hi=58.0, seed=7):
    """Control shifts as in bench/glm_truth.make_shifts: half negative, |shift| in [lo, hi] s."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(lo, hi, n)
    s[1::2] *= -1
    return s


def ring_label(d):
    lo = 0
    for hi in RING_EDGES[1:]:
        if d < hi:
            return f"{lo}-{hi} km"
        lo = hi
    return f"over {RING_EDGES[-1]} km"


def dist_bin(d):
    """One flash's distance as a wide bin (>= 250 km): '0-250 km', '250-500 km', ... 'over 4000 km'."""
    if d is None or not np.isfinite(d):
        return None
    return glm_check.nearest_bucket(float(d))


def ring_counts(dist_km, minutes):
    """Flashes per distance ring: count, per minute, and the share this station is measured to hear."""
    d = np.asarray(dist_km, float)
    out = []
    edges = list(RING_EDGES) + [np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        n = int(((d >= lo) & (d < hi)).sum())
        lab = f"{lo}-{hi} km" if np.isfinite(hi) else f"over {lo} km"
        rec = RECALL[lab]
        pm = n / minutes if minutes > 0 else None
        out.append({"ring": lab, "n": n, "per_min": None if pm is None else round(pm, 2),
                    "heard_share": rec[0], "heard_text": rec[1],
                    "heard_per_min": None if pm is None else round(pm * rec[0], 2)})
    return out


def _sun_state(home, t):
    """'day', 'twilight' or 'night' at home (solar elevation > 0, > -12 deg, else). Only the word leaves."""
    if home is None:
        return None
    d = datetime.fromtimestamp(t, timezone.utc)
    n = d.timetuple().tm_yday + (d.hour + d.minute / 60) / 24
    g = 2 * math.pi / 365.25 * (n - 1)
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                    - 0.040849 * math.sin(2 * g))
    tst = (d.hour * 60 + d.minute + d.second / 60 + eqt + 4 * home[1]) % 1440
    ha = math.radians(tst / 4 - 180)
    lat = math.radians(home[0])
    el = math.degrees(math.asin(math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)))
    return "day" if el > 0 else ("twilight" if el > -12 else "night")


def _glm_fetch():
    """bench/glm_fetch.py, for its CF decoding of the packed GLM variables (_Unsigned, _FillValue, scale)."""
    bench = str(Path(__file__).resolve().parents[1] / "bench")
    if bench not in sys.path:
        sys.path.insert(0, bench)
    import glm_fetch
    return glm_fetch


def decode_glm(data, sat, home=None, cap_km=MATCH_CAP_KM, sats=None):
    """One GLM L2 LCFA file (bytes) -> {"flash": {...}, "group": {...}} with plain numpy arrays.

    flash: t, t_last, lat, lon, energy_J, area_km2, quality, n_groups, span_km (about twice the farthest group from
    the flash centroid), dist_km (only with home; never leaves this process). group: t, dist_km, flash (index into
    the flash arrays), only for groups within ``cap_km`` of home (the matcher's), empty without home. With ``sats``
    (several satellites used together) only the flashes this satellite owns are kept (glm_check.owner_mask), so a
    flash both satellites saw appears once."""
    glm_fetch = _glm_fetch()
    d = glm_fetch.read_glm(io.BytesIO(data), sat)
    f, g = d["flash"], d["group"]
    if sats and len(sats) > 1 and len(f["t"]):
        m = glm_check.owner_mask(sat, f["lon"], sats)
        keep_uid = np.asarray(f["uid"])[m]
        f = {k: np.asarray(v)[m] for k, v in f.items()}
        mg = np.isin(np.asarray(g["parent_uid"]), keep_uid)
        g = {k: np.asarray(v)[mg] for k, v in g.items()}
    nf = len(f["t"])
    out = {"cov0": d.get("cov0"), "cov1": d.get("cov1")}
    if nf == 0:
        z = np.zeros(0)
        out["flash"] = {k: z for k in ("t", "t_last", "lat", "lon", "energy_J", "area_km2", "quality", "n_groups",
                                       "span_km", "dist_km")}
        out["group"] = {"t": z, "dist_km": z, "flash": np.zeros(0, int)}
        return out
    uid = np.asarray(f["uid"])
    order = np.argsort(uid)
    gi = np.searchsorted(uid[order], np.asarray(g["parent_uid"]))
    gi = np.clip(gi, 0, nf - 1)
    gflash = order[gi]
    ok = uid[gflash] == np.asarray(g["parent_uid"])
    n_groups = np.bincount(gflash[ok], minlength=nf)
    glat, glon = np.asarray(g["lat"], float), np.asarray(g["lon"], float)
    sep = glm_fetch.gc_km(f["lat"][gflash], f["lon"][gflash], glat, glon)
    sep = np.where(ok & np.isfinite(sep), sep, 0.0)
    span = np.zeros(nf)
    np.maximum.at(span, gflash, sep)
    fd = glm_check.dist_km(home, f["lat"], f["lon"]) if home is not None else np.full(nf, np.nan)
    out["flash"] = {"t": np.asarray(f["t"], float), "t_last": np.asarray(f["t_last"], float),
                    "lat": np.asarray(f["lat"], float), "lon": np.asarray(f["lon"], float),
                    "energy_J": np.asarray(f["energy_J"], float), "area_km2": np.asarray(f["area_m2"], float) / 1e6,
                    "quality": np.asarray(f["quality"], int), "n_groups": n_groups.astype(int),
                    "span_km": 2.0 * span, "dist_km": np.asarray(fd, float)}
    if home is not None:
        gd = glm_check.dist_km(home, glat, glon)
        keep = ok & (gd <= cap_km)
        out["group"] = {"t": np.asarray(g["t"], float)[keep], "dist_km": np.asarray(gd)[keep],
                        "flash": gflash[keep]}
    else:
        out["group"] = {"t": np.zeros(0), "dist_km": np.zeros(0), "flash": np.zeros(0, int)}
    return out


def lag_histogram(ev_t, grp_t, grp_d, v_km_s=V_KM_S, half=LAG_HALF_S, step=LAG_STEP_S):
    """Counts of (click time - (group time + d / v)) over +-half in ``step`` bins, centre bin = lag 0."""
    nb = int(round(half / step))
    h = np.zeros(2 * nb + 1, int)
    ev_t, grp_t = np.asarray(ev_t, float), np.asarray(grp_t, float)
    if not len(ev_t) or not len(grp_t):
        return h
    arr = grp_t + np.asarray(grp_d, float) / v_km_s
    o = np.argsort(arr)
    arr = arr[o]
    lo = np.searchsorted(arr, ev_t - half - step / 2, "left")
    hi = np.searchsorted(arr, ev_t + half + step / 2, "right")
    for e, a, b in zip(ev_t, lo, hi):
        if b > a:
            k = np.rint((e - arr[a:b]) / step).astype(int) + nb
            k = k[(k >= 0) & (k < len(h))]
            np.add.at(h, k, 1)
    return h


def first_groups(grp_t, grp_d, grp_flash):
    """Only the first group (in time) of each flash: (t, dist_km). A flash keeps making groups for tens to hundreds of
    ms after the stroke the radio heard; pairing a click with all of them gives a one-sided plateau in the lag
    histogram instead of a spike."""
    t, d, f = np.asarray(grp_t, float), np.asarray(grp_d, float), np.asarray(grp_flash)
    if not len(t):
        return t, d
    o = np.lexsort((t, f))
    keep = np.ones(len(o), bool)
    keep[1:] = f[o][1:] != f[o][:-1]
    o = o[keep]
    return t[o], d[o]


def fit_lag(h, step=LAG_STEP_S, prior=LAG_PRIOR_S, z_min=6.0, min_excess=8.0):
    """(lag_s, z, used_fit): the centroid of the histogram's peak when it stands clearly out of the chance floor,
    else the prior. The floor is the HIGHER of the medians left and right of the peak (bins over 15 ms from it), so
    the edge of a one-sided step (a plateau on one side) is not mistaken for a peak."""
    h = np.asarray(h, float)
    nb = (len(h) - 1) // 2
    if h.sum() < 10:
        return prior, 0.0, False
    sm = np.convolve(h, np.ones(3) / 3, mode="same")
    lags = (np.arange(len(h)) - nb) * step
    k = int(np.argmax(np.where(np.abs(lags) <= 0.040, sm, -1)))
    left, right = lags < lags[k] - 0.015, lags > lags[k] + 0.015
    sides = [float(np.median(h[m])) for m in (left, right) if m.sum() >= 5]
    bg = max(sides) if sides else 0.0
    j = np.arange(max(0, k - 4), min(len(h), k + 5))
    ex = h[j] - bg
    exc = float(ex.sum())
    z = exc / math.sqrt(max(bg * len(j), 1.0))
    w = np.clip(ex, 0, None)
    lag = float((lags[j] * w).sum() / w.sum()) if w.sum() > 0 else float(lags[k])
    if z >= z_min and exc >= min_excess:
        return lag, z, True
    return prior, z, False


def match_clicks(ev_t, grp_t, grp_d, grp_flash, lag=LAG_PRIOR_S, w=MATCH_W_S, v_km_s=V_KM_S, shifts=None,
                 eligible=None):
    """Line radio clicks up with GLM groups by their predicted arrival time t_group + lag + d / v.

    Returns {"idx": matched click indices, "flash": their flash index, "resid_s": click - predicted arrival,
    "dist_km": the matched group's distance (in-process only), "n": eligible clicks, "obs": eligible matched,
    "chance": mean matched over the control shifts, "chance_sd", "excess", "share", "share_corrected"}.
    Only ``eligible`` clicks (GLM present well round them) count in n / obs / chance; matches of the others are
    still returned (provisional)."""
    ev_t = np.asarray(ev_t, float)
    n_ev = len(ev_t)
    eligible = np.ones(n_ev, bool) if eligible is None else np.asarray(eligible, bool)
    shifts = make_shifts() if shifts is None else np.asarray(shifts, float)
    res = {"idx": np.zeros(0, int), "flash": np.zeros(0, int), "resid_s": np.zeros(0), "dist_km": np.zeros(0),
           "n": int(eligible.sum()), "obs": 0, "chance": 0.0, "chance_sd": 0.0, "excess": 0.0, "share": None,
           "share_corrected": None, "shifts": len(shifts)}
    grp_t = np.asarray(grp_t, float)
    if not n_ev or not len(grp_t):
        return res
    arr = grp_t + lag + np.asarray(grp_d, float) / v_km_s
    o = np.argsort(arr)
    arr, gd, gf = arr[o], np.asarray(grp_d, float)[o], np.asarray(grp_flash)[o]

    def nearest(times):
        i = np.searchsorted(arr, times)
        a = np.clip(i - 1, 0, len(arr) - 1)
        b = np.clip(i, 0, len(arr) - 1)
        pick = np.where(np.abs(times - arr[a]) <= np.abs(times - arr[b]), a, b)
        return pick, times - arr[pick]
    pick, r = nearest(ev_t)
    hit = np.abs(r) <= w
    res.update(idx=np.nonzero(hit)[0], flash=gf[pick[hit]], resid_s=r[hit], dist_km=gd[pick[hit]],
               obs=int((hit & eligible).sum()))
    ch = []
    for s in shifts:
        _, rs = nearest(ev_t - s)                      # GLM shifted by +s == clicks shifted by -s
        ch.append(int(((np.abs(rs) <= w) & eligible).sum()))
    ch = np.asarray(ch, float)
    n = res["n"]
    c = float(ch.mean()) if len(ch) else 0.0
    res.update(chance=round(c, 2), chance_sd=round(float(ch.std()), 2) if len(ch) else 0.0,
               excess=round(res["obs"] - c, 2))
    if n:
        res["share"] = round(res["obs"] / n, 3)
        pc = c / n
        res["share_corrected"] = round((res["obs"] / n - pc) / (1 - pc), 3) if pc < 1 else None
    return res


def glm_summary(fl, now, minutes, home_known):
    """The aggregate side of the GLM view from a dict of flash arrays (as decode_glm, concatenated): ring counts,
    nearest bin, biggest flashes, megaflash candidates. Never a distance finer than a bin."""
    out = {"n_flashes": int(len(fl["t"])), "rings": None, "nearest": None, "biggest": {}, "mega": []}
    if not len(fl["t"]):
        return out
    if home_known:
        d = fl["dist_km"]
        out["rings"] = ring_counts(d[np.isfinite(d)], minutes)
        recent = (fl["t"] >= now - 600) & np.isfinite(d)
        out["nearest"] = dist_bin(float(d[np.isfinite(d)].min())) if np.isfinite(d).any() else None
        out["nearest_10min"] = dist_bin(float(d[recent].min())) if recent.any() else None
        out["heard_per_min"] = round(sum(r["heard_per_min"] or 0 for r in out["rings"][:4]), 2)

    def one(i):
        return {"id": int(fl["id"][i]), "t": round(float(fl["t"][i]), 3),
                "area_km2": round(float(fl["area_km2"][i]), 0) if np.isfinite(fl["area_km2"][i]) else None,
                "dur_s": round(float(fl["t_last"][i] - fl["t"][i]), 2),
                "energy_fJ": round(float(fl["energy_J"][i]) * 1e15, 1) if np.isfinite(fl["energy_J"][i]) else None,
                "groups": int(fl["n_groups"][i]), "span_km": round(float(fl["span_km"][i]), 0),
                "quality": int(fl["quality"][i]),
                "bin": dist_bin(float(fl["dist_km"][i])) if home_known else None}
    for key, arr in (("area", fl["area_km2"]), ("duration", fl["t_last"] - fl["t"]), ("energy", fl["energy_J"]),
                     ("span", fl["span_km"])):
        a = np.where(np.isfinite(arr), arr, -np.inf)
        out["biggest"][key] = one(int(np.argmax(a)))
    mega = (fl["span_km"] >= MEGA_SPAN_KM) | (fl["quality"] == 5)
    cand = np.nonzero(mega)[0]
    cand = cand[np.argsort(-fl["span_km"][cand])][:6]
    out["mega"] = [one(int(i)) for i in cand]
    out["n_mega"] = int(mega.sum())
    e = fl["energy_J"][np.isfinite(fl["energy_J"])]
    a = fl["area_km2"][np.isfinite(fl["area_km2"])]
    out["typical"] = {"area_km2": round(float(np.median(a)), 0) if len(a) else None,
                      "energy_fJ": round(float(np.median(e)) * 1e15, 1) if len(e) else None,
                      "dur_s": round(float(np.median(fl["t_last"] - fl["t"])), 2)}
    return out


def flash_rows(fl, ids=None):
    """Compact per-flash rows for the map: [id, t, lat, lon, energy_fJ, area_km2, dur_s, groups, span_km, quality].
    Public NOAA data; no distance."""
    rows = []
    for i in range(len(fl["t"])):
        e, a = fl["energy_J"][i], fl["area_km2"][i]
        rows.append([int(fl["id"][i]), round(float(fl["t"][i]), 3), round(float(fl["lat"][i]), 2),
                     round(float(fl["lon"][i]), 2), round(float(e) * 1e15, 1) if np.isfinite(e) else None,
                     round(float(a), 0) if np.isfinite(a) else None,
                     round(float(fl["t_last"][i] - fl["t"][i]), 2), int(fl["n_groups"][i]),
                     round(float(fl["span_km"][i]), 0), int(fl["quality"][i])])
    return rows


FLASH_FIELDS = ["id", "t", "lat", "lon", "energy_fJ", "area_km2", "dur_s", "groups", "span_km", "quality"]
_FL_KEYS = ("t", "t_last", "lat", "lon", "energy_J", "area_km2", "quality", "n_groups", "span_km", "dist_km", "id")


def _cat(parts, keys):
    return {k: (np.concatenate([p[k] for p in parts]) if parts else np.zeros(0)) for k in keys}


class GlmFeed:
    """Live GOES GLM for the page: a background thread that, while a page has asked in the last GLM_ACTIVE_S
    seconds, fetches the newest 20 s files of both GOES satellites (each flash kept once, by owner_mask), decodes them in
    memory, keeps GLM_WINDOW_S of them, and re-runs the summary and the click matcher. ``source`` is a
    glm_check.NoaaSource (or a stand-in with ``list(sat, w0, w1)`` and ``get(sat, key)``)."""

    def __init__(self, source=None, home=None, events=None, window_s=GLM_WINDOW_S, workers=4):
        self.source = source if source is not None else glm_check.NoaaSource(timeout=30.0, tries=2)
        self.home = home
        self.sats = (glm_check.sats_for(home) if home else None) or [19, 18]
        self.sat = self.sats[0]                        # the one that sees home best: the matcher's clock of coverage
        self.events = events                           # an EventTail (or None: no matcher)
        self.window_s, self.workers = window_s, workers
        self.files = {}                                # key -> {"start", "seq", "flash", "group"}
        self.failed = {}
        self.seq = 0
        self.next_id = 1
        self.last_poll = 0.0
        self.status, self.error, self.last_ok = "idle", None, None
        self.summary, self.match = None, None
        self.lock = threading.Lock()
        self._thread = None
        self._stop = threading.Event()
        self._wake = threading.Event()

    # ----------------------------------------------------------------- data
    def touch(self):
        was_idle = time.time() - self.last_poll > GLM_ACTIVE_S
        self.last_poll = time.time()
        if was_idle:
            self._wake.set()                           # fetch now, not after the current 20 s sleep
            if self.files and self.status in ("idle", "ok"):
                self.status = "stale"
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="glm-feed", daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()
        self._wake.set()

    def _run(self):
        while not self._stop.is_set():
            self._wake.clear()
            if time.time() - self.last_poll <= GLM_ACTIVE_S:
                try:
                    self.step()
                except Exception as e:                 # noqa: BLE001 - the thread must live on
                    self.status, self.error = "error", f"{type(e).__name__}: {e}"[:200]
            else:
                self.status = "stale" if self.files else "idle"
            self._wake.wait(GLM_CYCLE_S)

    def add_file(self, key, start, data, sat=None):
        sat = self.sat if sat is None else sat
        dec = decode_glm(data, sat, self.home, sats=self.sats)
        fl = dec["flash"]
        with self.lock:
            n = len(fl["t"])
            fl["id"] = np.arange(self.next_id, self.next_id + n)
            self.next_id += n
            self.seq += 1
            self.files[key] = {"start": float(start), "seq": self.seq, "flash": fl, "group": dec["group"], "sat": sat}

    def step(self, now=None):
        now = time.time() if now is None else now
        keys = []
        for s in self.sats:
            try:
                keys += [(s, k, ts) for k, ts in self.source.list(s, now - self.window_s - GLM_CYCLE_S,
                                                                   now + GLM_CYCLE_S)]
            except glm_check.SourceError as e:
                if s == self.sat:                      # the main satellite is needed; a second one is a bonus
                    self.status, self.error = "offline", str(e)
                    self._refresh(now)
                    return
        want = [(s, k, ts) for s, k, ts in keys if ts >= now - self.window_s and k not in self.files
                and self.failed.get(k, 0) < 2]

        def get(skt):
            s, k, ts = skt
            try:
                self.add_file(k, ts, self.source.get(s, k), s)
                return None
            except Exception as e:                     # noqa: BLE001 - one bad file is skipped
                self.failed[k] = self.failed.get(k, 0) + 1
                return f"{type(e).__name__}"
        errs = []
        if want:
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                errs = [e for e in ex.map(get, want) if e]
        with self.lock:
            for k in [k for k, v in self.files.items() if v["start"] < now - self.window_s - CTRL_PAD_S]:
                del self.files[k]
        self.status = "ok" if self.files else "waiting"
        self.error = f"{len(errs)} file(s) failed" if errs else None
        self.last_ok = now
        self._refresh(now)

    # ----------------------------------------------------------------- derived
    def _slots(self):
        """The 20 s slots the main satellite covers (the matcher's and the summary's minutes)."""
        return {int(round(v["start"] / GLM_CYCLE_S)) for v in self.files.values() if v.get("sat", self.sat) == self.sat}

    def _refresh(self, now):
        with self.lock:
            files = sorted(self.files.values(), key=lambda v: v["start"])
            fl = _cat([v["flash"] for v in files], _FL_KEYS)
            grp = _cat([v["group"] for v in files], ("t", "dist_km", "flash"))
            slots = self._slots()
            if files:
                # group "flash" indices are per file: turn them into flash ids
                gids = []
                for v in files:
                    gids.append(v["flash"]["id"][v["group"]["flash"].astype(int)] if len(v["group"]["t"])
                                else np.zeros(0, int))
                grp["flash_id"] = np.concatenate(gids) if gids else np.zeros(0, int)
            else:
                grp["flash_id"] = np.zeros(0, int)
        shown = fl["t"] >= now - self.window_s
        fl_shown = {k: v[shown] for k, v in fl.items()}
        cover_s = len(slots) * GLM_CYCLE_S
        minutes = min(self.window_s, cover_s) / 60.0
        self.summary = glm_summary(fl_shown, now, minutes, self.home is not None)
        self.summary["covered_min"] = round(cover_s / 60.0, 1)
        self.match = self._match(grp, fl, slots) if self.home is not None and self.events is not None else None

    def _calibration(self):
        """(prior_s, info): the night-by-night offset of tools/lag_calib.py (lag_calib.json beside events.jsonl)
        when it is locked, else the default LAG_PRIOR_S. Re-read only when the file changes."""
        path = Path(self.events.path).parent / "lag_calib.json"
        try:
            mt = path.stat().st_mtime
        except OSError:
            return LAG_PRIOR_S, None
        if getattr(self, "_cal_mtime", None) != mt:
            try:
                p = json.loads(path.read_text())
                info = {k: p.get(k) for k in ("lag_ms", "z", "days_with_clicks", "n_clicks", "locked")}
            except (OSError, ValueError):
                p, info = {}, None
            lag = float(p["lag_ms"]) / 1e3 if p.get("locked") and p.get("lag_ms") is not None else LAG_PRIOR_S
            self._cal, self._cal_mtime = (lag, info), mt
        return self._cal

    def _match(self, grp, fl, slots):
        rows = self.events.poll()
        prior, cal = self._calibration()
        strong = [r for r in rows if r[3] & (F_CONF | F_COINC)]
        if not strong:
            return {"n": 0, "obs": 0, "chance": 0.0, "recent": [], "hist": None, "lag_ms": prior * 1e3,
                    "lag_fitted": False, "lag_prior_ms": round(prior * 1e3, 2), "calibration": cal,
                    "groups": int(len(grp["t"])), "cap_km": MATCH_CAP_KM, "window_ms": MATCH_W_S * 1e3}
        ev_t = np.array([r[0] for r in strong])
        if slots:
            pad = int(math.ceil(CTRL_PAD_S / GLM_CYCLE_S))
            eligible = np.array([all((int(t // GLM_CYCLE_S) + k) in slots for k in range(-pad, pad + 1))
                                 for t in ev_t])
        else:
            eligible = np.zeros(len(ev_t), bool)
        ft, fd = first_groups(grp["t"], grp["dist_km"], grp["flash_id"])
        h = lag_histogram(ev_t[eligible], ft, fd)
        lag, z, used = fit_lag(h, prior=prior)
        m = match_clicks(ev_t, grp["t"], grp["dist_km"], grp["flash_id"], lag=lag, eligible=eligible)
        idmap = {int(i): k for k, i in enumerate(fl["id"])} if len(fl["t"]) else {}
        recent = []
        for k, fid, r, d in zip(m["idx"], m["flash"], m["resid_s"], m["dist_km"]):
            e = strong[int(k)]
            j = idmap.get(int(fid))
            item = {"t": e[0], "peak_db": e[1], "two_band": bool(e[3] & F_COINC), "flash_id": int(fid),
                    "bin": dist_bin(float(d)), "resid_ms": round(float(r) * 1e3, 1),
                    "counted": bool(eligible[int(k)])}
            if j is not None:
                item.update(area_km2=round(float(fl["area_km2"][j]), 0) if np.isfinite(fl["area_km2"][j]) else None,
                            dur_s=round(float(fl["t_last"][j] - fl["t"][j]), 2),
                            energy_fJ=round(float(fl["energy_J"][j]) * 1e15, 1)
                            if np.isfinite(fl["energy_J"][j]) else None)
            recent.append(item)
        cover_s = len(slots) * GLM_CYCLE_S
        lam = len(grp["t"]) / cover_s if cover_s else 0.0
        p1 = 1 - math.exp(-2 * MATCH_W_S * lam)
        return {"n": m["n"], "n_strong": len(strong), "obs": m["obs"], "chance": m["chance"],
                "chance_sd": m["chance_sd"], "excess": m["excess"], "share": m["share"],
                "share_corrected": m["share_corrected"], "shifts": m["shifts"],
                "chance_poisson": round(m["n"] * p1, 2), "groups": int(len(grp["t"])),
                "group_rate_per_s": round(lam, 3), "lag_ms": round(lag * 1e3, 2), "lag_fitted": bool(used),
                "lag_prior_ms": round(prior * 1e3, 2), "calibration": cal,
                "lag_z": round(z, 1), "hist": {"lo_ms": -LAG_HALF_S * 1e3, "step_ms": LAG_STEP_S * 1e3,
                                                "counts": h.tolist()},
                "cap_km": MATCH_CAP_KM, "window_ms": MATCH_W_S * 1e3, "v_frac": V_FRAC,
                "recent": recent[-60:]}

    def payload(self, after=0, now=None):
        """What /glm.json returns: status, the flashes of files newer than ``after`` (a seq), summary, matcher."""
        now = time.time() if now is None else now
        with self.lock:
            files = sorted(self.files.values(), key=lambda v: v["start"])
            new = [v for v in files if v["seq"] > after and v["start"] >= now - self.window_s - GLM_CYCLE_S]
            rows = []
            for v in new:
                rows += flash_rows(v["flash"])
            newest = max((v["start"] for v in files), default=None)
        return {"status": self.status, "error": self.error, "sat": f"GOES-{self.sat}",
                "sats": glm_check.sat_label(self.sats), "window_s": self.window_s,
                "files": len(files), "files_expected": int(self.window_s / GLM_CYCLE_S) * len(self.sats),
                "newest_t": None if newest is None else newest + GLM_CYCLE_S, "seq": self.seq,
                "home_known": self.home is not None, "now": now,
                "sun_at_home": _sun_state(self.home, now), "fields": FLASH_FIELDS, "flashes": rows,
                "summary": self.summary, "match": self.match}


# ================================================================================================ base map

CACHE_DIR = Path(os.path.expanduser("~/.cache/sferic-watch"))
NE_BASE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
NE_COUNTRIES = "ne_50m_admin_0_countries.geojson"
NE_STATES = "ne_50m_admin_1_states_provinces_lakes.geojson"


def _rings_of(geom):
    if not geom:
        return []
    if geom["type"] == "Polygon":
        return geom["coordinates"]
    if geom["type"] == "MultiPolygon":
        return [r for poly in geom["coordinates"] for r in poly]
    return []


def compact_ring(ring, tol=0.06):
    """A ring as a flat [lon, lat, lon, lat, ...] list, rounded to 0.01 deg, dropping points within ``tol`` deg of
    the last one kept."""
    out, last = [], None
    for p in ring:
        x, y = float(p[0]), float(p[1])
        if last is None or abs(x - last[0]) + abs(y - last[1]) >= tol:
            out += [round(x, 2), round(y, 2)]
            last = (x, y)
    if len(out) >= 6 and ring:
        out += [round(float(ring[0][0]), 2), round(float(ring[0][1]), 2)]
    return out if len(out) >= 8 else None


def build_basemap(countries, states=None):
    """Compact outlines from Natural Earth GeoJSON dicts: {"land": [rings], "states": [rings]} (states of the US,
    Canada and Mexico only)."""
    land = [r for ft in countries.get("features", []) for r in map(compact_ring, _rings_of(ft.get("geometry")))
            if r]
    st = []
    for ft in (states or {}).get("features", []):
        if (ft.get("properties") or {}).get("adm0_a3") in ("USA", "CAN", "MEX"):
            st += [r for r in map(compact_ring, _rings_of(ft.get("geometry"))) if r]
    return {"status": "ok", "source": "Natural Earth 1:50m (public domain)", "land": land, "states": st}


class Basemap:
    """The map outlines, built once in the background from Natural Earth files cached in ``cache_dir``."""

    def __init__(self, cache_dir=CACHE_DIR, fetch=None):
        self.dir = Path(cache_dir)
        self.fetch = fetch if fetch is not None else self._http
        self.body, self.status, self.lock = None, "idle", threading.Lock()

    @staticmethod
    def _http(url):
        req = urllib.request.Request(url, headers={"User-Agent": "sferic-watch-panel/1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()

    def _file(self, name, fallback=None):
        p = self.dir / name
        if not p.exists() and fallback is not None and Path(fallback).exists():
            p.write_bytes(Path(fallback).read_bytes())
        if not p.exists():
            data = self.fetch(NE_BASE + name)
            tmp = p.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(p)
        return json.loads(p.read_text())

    def _build(self):
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            out = self.dir / "basemap.json"
            if not out.exists():
                countries = self._file(NE_COUNTRIES)
                try:
                    states = self._file(NE_STATES, fallback=os.path.expanduser("~/.cache/glm/states.geojson"))
                except Exception:                      # noqa: BLE001 - state lines are a nicety
                    states = None
                out.write_text(json.dumps(build_basemap(countries, states), separators=(",", ":")))
            self.body = out.read_bytes()
            self.status = "ok"
        except Exception as e:                         # noqa: BLE001
            self.status = f"unavailable ({type(e).__name__})"

    def get(self):
        with self.lock:
            retry = self.status.startswith("unavailable") and getattr(self, "_retry_at", 0) < time.time()
            if self.body is None and (self.status == "idle" or retry):
                self.status = "loading"
                self._retry_at = time.time() + 300
                threading.Thread(target=self._build, daemon=True).start()
        if self.body is not None:
            return self.body
        return json.dumps({"status": self.status}).encode()


# ================================================================================================ snippets

def latest_snip(state_dir, kind=0, scan=400):
    """The newest raw snippet of a kind from snips/snips-*.bin: waveform (I channel and envelope, with the DC tone,
    the mains hum and the Navy carriers filtered out for display), a coarse spectrum of the raw snippet in absolute kHz (1-46 kHz),
    and its numbers. None when there is none."""
    from sferic_watch import snips as sn
    files = sorted((Path(state_dir).expanduser() / "snips").glob("snips-*.bin"))
    rec = None
    for p in reversed(files[-2:]):
        size = p.stat().st_size
        n = size // sn.DTYPE.itemsize
        if not n:
            continue
        k0 = max(0, n - scan)
        with open(p, "rb") as f:
            f.seek(k0 * sn.DTYPE.itemsize)
            a = np.frombuffer(f.read((n - k0) * sn.DTYPE.itemsize), dtype=sn.DTYPE)
        hit = np.nonzero(a["kind"] == kind)[0]
        if len(hit):
            rec = a[hit[-1]]
            break
    if rec is None:
        return None
    meta = {}
    try:
        meta = json.loads((Path(state_dir).expanduser() / "snips" / "snips.json").read_text())
    except (OSError, ValueError):
        pass
    fs, fc = float(meta.get("fs_hz", 62500.0)), float(meta.get("fc_hz", 15000.0))
    iq = rec["iq"].astype(np.float64)
    z = iq[0::2] + 1j * iq[1::2]
    z = z - z.mean()
    spec = np.fft.fftshift(np.abs(np.fft.fft(z * np.hanning(len(z)))) ** 2)
    f_khz = (np.fft.fftshift(np.fft.fftfreq(len(z), 1 / fs)) + fc) / 1e3
    # for the waveform only: take out the steady Navy carriers (NAA 24.0, NLK 24.8, NML 25.2 kHz), the DC tone and
    # the mains hum below 1.5 kHz, which otherwise hide the click under a constant ripple
    n = len(z)
    zz = np.concatenate([z[::-1], z, z[::-1]])           # mirrored ends: no step at the edges for the filter
    fa = np.fft.fftfreq(len(zz), 1 / fs) / 1e3 + fc / 1e3
    Z = np.fft.fft(zz)
    Z[(np.abs(fa - fc / 1e3) < 0.5) | ((fa > 23.4) & (fa < 25.8)) | (np.abs(fa) < 1.5)] = 0
    z = np.fft.ifft(Z)[n:2 * n]
    ramp = np.ones(n)
    ramp[:8], ramp[-8:] = np.linspace(0, 1, 8), np.linspace(1, 0, 8)   # the filter's edge ringing faded out
    z = z * ramp
    env = np.abs(z)
    scale = float(env[8:-8].max()) or 1.0
    z = np.clip(z.real, -scale, scale) + 1j * np.clip(z.imag, -scale, scale)
    env = np.minimum(env, scale)
    edges = np.arange(1, 47, 1.0)
    db = []
    for lo in edges[:-1]:
        m = (f_khz >= lo) & (f_khz < lo + 1)
        db.append(round(10 * math.log10(spec[m].mean() + 1e-9), 1) if m.any() else None)
    return {"kind": int(kind), "t": round(float(rec["t"]), 4), "peak_db": round(float(rec["peak_db"]), 1),
            "conf_db": round(float(rec["conf_db"]), 1), "width_us": float(rec["width_us"]),
            "flags": int(rec["flags"]), "fs_hz": fs, "pre": int(meta.get("pre", 64)),
            "wave": [round(float(v) / scale, 3) for v in z.real],
            "env": [round(float(v) / scale, 3) for v in env],
            "spec_khz": edges[:-1].tolist(), "spec_db": db}


# ================================================================================================ server

def live_payload(state_dir, live_minutes):
    legs, state = load_live(state_dir, live_minutes)
    st = state or {}
    radio = st.get("radio") or {}
    chain = st.get("chain") or {}
    return {"t": time.time(), "session": "live", "legs": legs, "trace": None, "alert": live_alert(state, legs),
            "live": {**{k: st.get(k) for k in ("status", "heartbeat_utc", "heartbeat_t", "uptime_s", "alert",
                                               "disk", "started_utc", "engine")},
                     "radio": {"state": (radio.get("stats") or {}).get("state"), "ring_fill": radio.get("ring_fill"),
                               "seconds_since_block": radio.get("seconds_since_block"),
                               "fs_hz": radio.get("fs_hz"), "fc_hz": radio.get("fc_hz"),
                               "stats": {k: (radio.get("stats") or {}).get(k)
                                         for k in ("overflows", "timeouts", "read_errors", "reopens", "ring_drops",
                                                   "clock_steps", "clock_drift_ppm")}},
                     "chain": {k: chain.get(k) for k in ("segments", "minutes", "events", "gaps",
                                                         "cpu_s_per_minute_median", "delay_s_median", "warmup")},
                     "last_minute": st.get("last_minute"),
                     "replay_delay_s": replay_delay(state)}}


def make_handler(session, live=None, live_minutes=720, glm=None, basemap=None, home=None, show_home=True):
    """The request handler. ``glm`` a GlmFeed (or None: no satellite view), ``basemap`` a Basemap, ``home`` the
    station (lat, lon) for /home.json only."""
    tail = EventTail(Path(live).expanduser() / "events.jsonl") if live is not None else None
    if glm is not None and glm.events is None:
        glm.events = tail

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype + "; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body if isinstance(body, bytes)
                                 else body.encode())
            except (BrokenPipeError, ConnectionResetError):
                pass                                   # the browser went away mid-answer

        def _json(self, obj):
            self._send(200, json.dumps(obj, separators=(",", ":"), allow_nan=False, default=_jsonable))

        def do_GET(self):
            u = urllib.parse.urlsplit(self.path)
            q = urllib.parse.parse_qs(u.query)

            def num(name, default=None):
                try:
                    v = float(q[name][0])
                except (KeyError, IndexError, ValueError):
                    return default
                return v if math.isfinite(v) else default
            path = u.path
            if path in ("/", "/index.html") and not u.query:
                self._send(200, served_page(), "text/html")
            elif path == "/storm.json" and not u.query and live is not None:
                self._json(live_payload(live, live_minutes))
            elif path == "/storm.json" and not u.query:
                legs = load_session(session)
                self._json({
                    "t": time.time(),
                    "session": session.name,
                    "legs": legs,
                    "trace": latest_carrier_trace(session),
                    "alert": jump_alert(legs)})
            elif path == "/events.json":
                if tail is None:
                    self._json({"available": False, "why": "session mode: no live clicks"})
                else:
                    try:
                        state = json.loads((Path(live).expanduser() / "state.json").read_text())
                    except (OSError, ValueError):
                        state = None
                    self._json(events_payload(tail.poll(), num("since"), state))
            elif path == "/glm.json":
                if glm is None:
                    self._json({"status": "off", "why": "session mode or --no-glm",
                                "flashes": [], "fields": FLASH_FIELDS, "summary": None, "match": None,
                                "home_known": home is not None})
                else:
                    glm.touch()
                    p = _clean(glm.payload(after=int(num("after", 0) or 0)))
                    self._json(p if show_home else redact_glm(p))
            elif path == "/home.json":
                if home is not None and show_home:
                    self._json({"home": {"lat": round(home[0], 2), "lon": round(home[1], 2)}})
                else:
                    self._json({"home": None, "why": "no station file" if home is None else "--hide-home"})
            elif path == "/basemap.json":
                self._send(200, basemap.get() if basemap is not None else b'{"status":"off"}')
            elif path == "/snip.json":
                if live is None:
                    self._json({"available": False})
                else:
                    try:
                        s = latest_snip(live, int(num("kind", 0) or 0))
                    except (OSError, ValueError, ImportError):
                        s = None
                    self._json({"available": s is not None, "snip": s})
            else:
                self._send(404, "not found", "text/plain")
    return H


def redact_glm(p):
    """/glm.json for --hide-home: nothing that narrows down where the station is. No day/night at the station, no
    ring counts or nearest-flash bin, no distance bin on any flash, and no link from a matched click to its flash.
    (The flashes themselves are public NOAA data and stay; the matcher still runs in-process.)"""
    p = dict(p, sun_at_home=None, home_hidden=True)
    s = p.get("summary")
    if s:
        s = dict(s, rings=None, nearest=None, nearest_10min=None, heard_per_min=None)
        s["biggest"] = {k: dict(v, bin=None) for k, v in (s.get("biggest") or {}).items()}
        s["mega"] = [dict(v, bin=None) for v in (s.get("mega") or [])]
        p["summary"] = s
    m = p.get("match")
    if m:
        p["match"] = dict(m, recent=[{k: v for k, v in r.items() if k not in ("flash_id", "bin")}
                                     for r in (m.get("recent") or [])])
    return p


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o).__name__)


def _clean(o):
    """NaN / inf -> None, recursively (JSON has no NaN)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def make_server(port, session, live=None, live_minutes=720, glm=True, show_home=True, source=None,
                basemap=None, home_path=None):
    """A ready ThreadingHTTPServer on 127.0.0.1:port (not yet serving)."""
    home = glm_check.load_home(home_path) if live is not None else None
    feed = GlmFeed(source=source, home=home) if (glm and live is not None) else None
    bm = basemap if basemap is not None else Basemap()
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(session, live=live, live_minutes=live_minutes,
                                                                glm=feed, basemap=bm, home=home,
                                                                show_home=show_home))
    srv.glm_feed = feed
    return srv


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--session", help="folder of <id>.session.json files (or older vlf_*.json + naa_*.npy)")
    g.add_argument("--live", nargs="?", const="~/.local/state/sferic-watch",
                   help="the live watcher's state dir (default ~/.local/state/sferic-watch)")
    ap.add_argument("--live-minutes", type=int, default=720)
    ap.add_argument("--port", type=int, default=8647)
    ap.add_argument("--no-glm", action="store_true", help="no live satellite view (no NOAA requests)")
    ap.add_argument("--hide-home", action="store_true", help="never send the home position to the page")
    args = ap.parse_args()
    try:
        os.nice(5)
    except OSError:
        pass
    session = Path(args.session) if args.session else Path(args.live).expanduser()
    srv = make_server(args.port, session, live=str(session) if args.live else None,
                      live_minutes=args.live_minutes, glm=not args.no_glm, show_home=not args.hide_home)
    print(f"[storm_panel] http://127.0.0.1:{args.port}  {'live' if args.live else 'session'}={session}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
