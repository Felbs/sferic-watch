"""Check a storm alert against real lightning: the GOES Geostationary Lightning Mapper (GLM).

    python -m sferic_watch.glm_check history            # every rise in the alert files, verdicts + a plain report
    python -m sferic_watch.glm_check check --t EPOCH    # one alert (what the notifier calls); prints one JSON line
    python -m sferic_watch.glm_check check --utc 2026-12-04T14:22:01Z

For an alert that is a RISE (quiet -> active, active -> storm, ...) it counts the GLM flashes in range rings round
home (within 500 / 1000 / 2000 / 4000 km, the distance bins of the README's GLM section) in

  * the alert window: 15 minutes before the alert time to 5 minutes after it (the level is the median of the last
    10 minutes held for 3, so the rise itself lies in the minutes before the stamp), and
  * a quiet reference window of the same length, ending 60 minutes before the level left quiet (moved earlier in
    30-minute steps while it would touch another alert episode),

and writes one verdict row to ``alerts_checked.jsonl`` in the watcher's folder (a file of this tool, appended one
whole line at a time):

  confirmed      the satellite saw clearly more lightning than in the reference: within some ring the flash rate is
                 at least MIN_RATE (0.5 / 1 / 5 per minute within 500 / 1000 / 2000 km) and at least twice the
                 reference rate. The smallest such ring is named (``confirmed_ring_km``).
  not_confirmed  no such rise. ``why`` says whether lightning was there but not rising
                 (``lightning_present_no_rise``) or not (``no_rise_within_2000km``).
  unknown        no verdict possible: satellite files missing, home outside the satellite's view, no home file.

A non-confirmation is NOT proof of a false alarm. GLM misses flashes (more by day than by night, and weak or
low-cloud ones always), the radio hears single big strokes from far beyond 2000 km, and the alert level is relative
("much more than usual"), not a distance. A confirmation is not proof either that the radio heard THAT lightning; it
says real lightning rose in range at the same time.

Data: NOAA's public buckets of BOTH lightning satellites (GOES-19 east and GOES-18 west; each flash is counted once,
by the satellite nearer to it in longitude), plain HTTPS, no account. A satellite whose files stay missing is left
out of that check (``satellites_missing``) and the other one decides alone. Whole
files are fetched, chosen by TIME only; nothing about this station is sent. The files (0.3 MB per 20 s per satellite,
about 70 MB for one alert) are read in memory and never written to disk. GLM files appear about half a minute after their 20 s
end; an alert whose windows are not complete yet gives ``{"status": "pending"}`` and no row, so the caller tries
again later.

Privacy: home is read from the private file the bench GLM tools use ($SFERIC_STATION, default
~/.local/share/sferic-watch/station.json, {"lat": .., "lon": ..}). It is used only inside this process to turn
flash positions into distances. Nothing printed or written holds a position or a bearing: only counts per ring and
the nearest flash as a wide distance bin. ``alerts_checked.jsonl`` should still stay private (many ring counts
together narrow down where home is).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

from .notify import LEVELS, STATE_DIR, is_rise, read_alerts

CHECKED_NAME = "alerts_checked.jsonl"
SCHEMA = "sferic-watch/alert-check/1"
STATION = "~/.local/share/sferic-watch/station.json"
RINGS_KM = (500, 1000, 2000, 4000)
MIN_RATE = {500: 0.5, 1000: 1.0, 2000: 5.0}      # flashes per minute a ring needs before it can confirm
RISE_FACTOR = 2.0                                # ...and this many times the reference rate
PRE_S, POST_S = 15 * 60, 5 * 60                  # the alert window around the alert time
REF_GAP_S = 60 * 60                              # the reference window ends this long before the level left quiet
REF_STEP_S, REF_TRIES = 30 * 60, 12              # moved earlier while it touches another episode
SLOT_S = 20                                      # one GLM file
MIN_COVER = 0.8                                  # share of a window's files that must exist
READY_S = 120                                    # do not even ask before the window is this long over
GIVE_UP_S = 6 * 3600                             # files still missing after this: unknown, not pending
SECONDARY_WAIT_S = 15 * 60                       # ...but a second satellite late by this much is left out
NEAREST_EDGES = (250, 500, 1000, 2000, 4000)
# satellite: (bucket, longitude under the satellite). Rough field of view: 52 deg of latitude, 60 deg of longitude.
SATS = {19: ("noaa-goes19", -75.2), 18: ("noaa-goes18", -137.0)}
FOV_LAT, FOV_DLON = 52.0, 60.0
EARTH_R_KM = 6371.0088
KEY_RE = re.compile(r"OR_GLM-L2-LCFA_G(\d+)_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)_e")


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ======================================================================================= home and geometry

def load_home(path: str | None = None):
    """(lat, lon) from the private station file, or None. Never printed."""
    p = os.path.expanduser(path or os.environ.get("SFERIC_STATION") or STATION)
    try:
        with open(p, "r", encoding="utf-8") as fh:
            s = json.load(fh)
        lat, lon = float(s["lat"]), float(s["lon"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return (lat, lon) if -90 <= lat <= 90 and -360 <= lon <= 360 else None


def pick_satellite(home) -> int | None:
    """The satellite that sees home (the one most nearly overhead), or None when neither does."""
    best = None
    for sat, (_, sub) in SATS.items():
        dlon = abs((home[1] - sub + 180) % 360 - 180)
        if abs(home[0]) <= FOV_LAT and dlon <= FOV_DLON and (best is None or dlon < best[0]):
            best = (dlon, sat)
    return None if best is None else best[1]


def sats_for(home) -> list[int]:
    """Every satellite to use for home: the one that sees it best first, then the others (GOES-18 adds the storms
    in the west that GOES-19 sees only at a slant, or not at all). Empty when no satellite sees home."""
    first = pick_satellite(home)
    if first is None:
        return []
    return [first] + sorted((s for s in SATS if s != first), key=lambda s: -s)


def owner_mask(sat: int, lon, sats) -> "np.ndarray":
    """True for the flashes (by longitude) that ``sat`` counts when ``sats`` are used together: each flash belongs
    to the satellite whose sub-point is nearest in longitude, so a flash both satellites saw is counted once."""
    import numpy as np
    lon = np.asarray(lon, float)
    if len(sats) <= 1:
        return np.ones(lon.shape, bool)
    def dl(s):
        return np.abs((lon - SATS[s][1] + 180.0) % 360.0 - 180.0)
    mine = dl(sat)
    keep = np.ones(lon.shape, bool)
    for s in sats:
        if s != sat:
            keep &= mine < dl(s) if s < sat else mine <= dl(s)
    return keep


def sat_label(sats) -> str:
    return " + ".join(f"GOES-{s}" for s in sats)


def dist_km(home, lat, lon):
    import numpy as np
    p1, p2 = math.radians(home[0]), np.radians(np.asarray(lat, float))
    dl = np.radians(np.asarray(lon, float) - home[1])
    a = np.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def nearest_bucket(d_km: float | None) -> str | None:
    """The nearest flash as a wide distance bin (no finer than the repo's 250 km rule)."""
    if d_km is None:
        return None
    lo = 0
    for hi in NEAREST_EDGES:
        if d_km < hi:
            return f"{lo}-{hi} km"
        lo = hi
    return f"over {NEAREST_EDGES[-1]} km"


# ======================================================================================= the satellite files

class SourceError(Exception):
    """The data source could not be reached (network down, bucket error)."""


class NoaaSource:
    """The public NOAA GOES buckets over HTTPS. ``list(sat, w0, w1)`` -> [(key, start_epoch)] of the 20 s files that
    start inside [w0, w1); ``get(sat, key)`` -> the file's bytes. Requests carry a time prefix or a file name only."""

    def __init__(self, timeout: float = 60.0, tries: int = 3):
        self.timeout, self.tries = timeout, tries
        self._hours = {}

    def _http(self, url: str) -> bytes:
        for k in range(self.tries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "glm-fetch/1"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise SourceError("file not found") from None
                err = f"http {e.code}"
            except Exception as e:                      # noqa: BLE001
                err = type(e).__name__
            if k < self.tries - 1:
                time.sleep(2 * (k + 1))
        raise SourceError(f"NOAA bucket not reachable ({err})")

    def _hour(self, sat: int, h: int):
        if (sat, h) in self._hours:
            return self._hours[(sat, h)]
        d = datetime.fromtimestamp(h, timezone.utc)
        base = f"https://{SATS[sat][0]}.s3.amazonaws.com/"
        prefix = f"GLM-L2-LCFA/{d:%Y}/{d.timetuple().tm_yday:03d}/{d:%H}/"
        out, token = [], None
        while True:
            q = f"?list-type=2&prefix={prefix}" + (f"&continuation-token={urllib.parse.quote(token, safe='')}"
                                                    if token else "")
            text = self._http(base + q).decode("utf-8", "replace")
            for key in re.findall(r"<Key>([^<]+)</Key>", text):
                ts = key_start(key)
                if ts is not None:
                    out.append((key, ts))
            m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
            if "<IsTruncated>true</IsTruncated>" in text and m:
                token = m.group(1)
            else:
                break
        if h + 3600 + 600 < time.time():               # a finished hour does not change any more
            self._hours[(sat, h)] = out
        return out

    def list(self, sat: int, w0: float, w1: float):
        out = []
        h = int(w0 // 3600) * 3600
        while h < w1:
            out += [(k, ts) for k, ts in self._hour(sat, h) if w0 <= ts < w1]
            h += 3600
        return sorted(set(out), key=lambda x: x[1])

    def get(self, sat: int, key: str) -> bytes:
        return self._http(f"https://{SATS[sat][0]}.s3.amazonaws.com/{key}")


def key_start(key: str) -> float | None:
    m = KEY_RE.search(key)
    if not m:
        return None
    _, y, j, h, mi, s, tenth = map(int, m.groups())
    return datetime(y, 1, 1, tzinfo=timezone.utc).timestamp() + (j - 1) * 86400 + h * 3600 + mi * 60 + s + tenth / 10


def flash_positions(data: bytes):
    """(lat, lon) arrays of the flashes in one GLM L2 LCFA file given as bytes. Raises OSError on a broken file."""
    import h5py
    import numpy as np

    def col(f, name):
        v = f[name]
        a = np.atleast_1d(v[()]).astype(np.float64)
        if v.dtype.kind in "iu":                       # packed integers: apply the file's own scale and offset
            sf, ao = v.attrs.get("scale_factor"), v.attrs.get("add_offset")
            a = a * (1.0 if sf is None else float(np.ravel(sf)[0])) + (0.0 if ao is None else float(np.ravel(ao)[0]))
        return a
    with h5py.File(io.BytesIO(data), "r") as f:
        if "flash_lat" not in f or "flash_lon" not in f:
            return np.zeros(0), np.zeros(0)
        lat, lon = col(f, "flash_lat"), col(f, "flash_lon")
    ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90)
    return lat[ok], lon[ok]


# ======================================================================================= counting and judging

def window_slots(w0: float, w1: float) -> tuple[float, float, int]:
    """The window widened to whole 20 s files, and how many files that is."""
    a = math.floor(w0 / SLOT_S) * SLOT_S
    b = math.ceil(w1 / SLOT_S) * SLOT_S
    return a, b, int(round((b - a) / SLOT_S))


def count_window(home, sat, w0: float, w1: float, source, cache: dict | None = None, workers: int = 8) -> dict:
    """Flashes per ring in the window, from one satellite (an int) or several (a list: each flash counted once, by
    ``owner_mask``). ``cache`` ((sat, key) -> distances) lets windows that overlap share downloads."""
    import numpy as np
    sats = [sat] if isinstance(sat, int) else list(sat)
    a, b, expected = window_slots(w0, w1)
    cache = {} if cache is None else cache
    parts, by_sat = [], {}
    for s in sats:
        files = source.list(s, a, b)

        def one(key, s=s):
            ck = (s, key, tuple(sats))
            if ck not in cache:
                try:
                    lat, lon = flash_positions(source.get(s, key))
                except OSError:
                    return None                         # a broken file counts as a missing one
                keep = owner_mask(s, lon, sats)
                cache[ck] = dist_km(home, lat[keep], lon[keep]).astype(np.float32)
            return cache[ck]
        with cf.ThreadPoolExecutor(max(1, workers)) as ex:
            got = [p for p in ex.map(one, [k for k, _ in files]) if p is not None]
        by_sat[str(s)] = len(got)
        parts += got
    d = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    return {"start_utc": iso(a), "minutes": round((b - a) / 60, 2), "files": sum(by_sat.values()),
            "files_expected": expected * len(sats), "files_by_sat": by_sat,
            "flashes_in_view": int(d.size),
            "within_km": {str(r): int((d <= r).sum()) for r in RINGS_KM},
            "nearest_km": float(d.min()) if d.size else None}


def covered(c: dict) -> bool:
    return not uncovered_sats(c)


def uncovered_sats(c: dict) -> list[int]:
    """The satellites with too few of a window's files."""
    per = c.get("files_by_sat") or {"0": c["files"]}
    exp = c["files_expected"] / max(1, len(per))
    return [int(s) for s, n in per.items() if n < MIN_COVER * exp]


def rate(c: dict, ring: int) -> float:
    """Flashes per minute of satellite time actually covered (per satellite: the files of all satellites together
    cover the same minutes)."""
    mins = c["files"] / max(1, len(c.get("files_by_sat") or {"0": 0})) * SLOT_S / 60.0
    return c["within_km"][str(ring)] / mins if mins > 0 else 0.0


def judge(alert: dict, ref: dict) -> dict:
    """The verdict from the two windows' counts (both covered)."""
    for ring in sorted(MIN_RATE):
        a, b = rate(alert, ring), rate(ref, ring)
        if a >= MIN_RATE[ring] and a >= RISE_FACTOR * b:
            return {"verdict": "confirmed", "why": "more_lightning_than_reference", "confirmed_ring_km": ring}
    if rate(alert, 1000) >= MIN_RATE[1000]:
        return {"verdict": "not_confirmed", "why": "lightning_present_no_rise", "confirmed_ring_km": None}
    return {"verdict": "not_confirmed", "why": "no_rise_within_2000km", "confirmed_ring_km": None}


# ======================================================================================= alerts and windows

def episodes(rows: list[dict]) -> list[tuple[float, float]]:
    """(start, end) of every stretch above quiet in the alert rows (end = inf while it is still on)."""
    out, start = [], None
    for r in rows:
        t = float(r["t"])
        if r["to"] != "quiet" and start is None:
            start = t
        elif r["to"] == "quiet" and start is not None:
            out.append((start, t))
            start = None
    if start is not None:
        out.append((start, math.inf))
    return out


def windows_for(row: dict, rows: list[dict]) -> dict:
    """The alert window and the quiet reference window of a rise."""
    t = float(row["t"])
    eps = episodes(rows)
    ep0 = max([s for s, e in eps if s <= t <= e] or [t])
    length = PRE_S + POST_S
    pad = 15 * 60                                       # keep clear of an episode's own build-up and tail
    end = ep0 - REF_GAP_S
    clean = False
    for _ in range(REF_TRIES + 1):
        if not any(s - pad < end and end - length < e + pad for s, e in eps):
            clean = True
            break
        end -= REF_STEP_S
    if not clean:
        end = ep0 - REF_GAP_S
    return {"alert": (t - PRE_S, t + POST_S), "reference": (end - length, end), "reference_quiet": clean}


def _public(c: dict) -> dict:
    """A window's counts as they are written: without the exact nearest distance."""
    return {k: v for k, v in c.items() if k != "nearest_km"}


def check_alert(row: dict, rows: list[dict], source, home, now: float | None = None, cache: dict | None = None) -> dict:
    """Check one rise. Returns {"status": "done", "row": verdict row} or {"status": "pending", "why": ...}.
    Raises SourceError when the data source cannot be reached."""
    now = time.time() if now is None else now
    t = float(row["t"])
    base = {"schema": SCHEMA, "utc": row.get("utc") or iso(t), "t": t, "from": row["from"], "to": row["to"],
            "ratio": row.get("ratio"), "checked_utc": iso(now)}

    def unknown(why, **extra):
        return {"status": "done", "row": {**base, "verdict": "unknown", "why": why, "confirmed_ring_km": None,
                                          **extra}}
    if home is None:
        return unknown("no_home_position")
    sats = sats_for(home)
    if not sats:
        return unknown("outside_coverage")
    w = windows_for(row, rows)
    if now < w["alert"][1] + READY_S:
        return {"status": "pending", "why": "the alert window is not over yet"}
    old = now - w["alert"][1] > GIVE_UP_S
    dropped = []
    while True:
        a = count_window(home, sats, *w["alert"], source, cache)
        extra = {"satellite": sat_label(sats), "window_min": round((PRE_S + POST_S) / 60)}
        if dropped:
            extra["satellites_missing"] = [f"GOES-{s}" for s in dropped]
        miss = uncovered_sats(a)
        if not miss:
            b = count_window(home, sats, *w["reference"], source, cache)
            miss = uncovered_sats(b)
            if not miss:
                break
            stage = "reference"
        else:
            stage = "alert"
        if stage == "alert" and not old and (sats[0] in miss or now - w["alert"][1] < SECONDARY_WAIT_S):
            # files still arriving: ask again later (a late SECONDARY satellite is waited for only a little while)
            return {"status": "pending", "why": f"satellite files not there yet ({a['files']} of {a['files_expected']})"}
        keep = [s for s in sats if s not in miss]
        if not keep:
            if stage == "alert":
                return unknown("no_satellite_data", alert=_public(a), **extra)
            return unknown("no_reference_data", alert=_public(a), reference=_public(b),
                           nearest_flash=nearest_bucket(a["nearest_km"]), **extra)
        dropped += miss
        sats = keep
    near = nearest_bucket(a["nearest_km"])
    out = {**base, **judge(a, b), **extra, "alert": _public(a), "reference": _public(b),
           "reference_quiet": w["reference_quiet"], "nearest_flash": near,
           "per_min_within_1000km": [round(rate(a, 1000), 2), round(rate(b, 1000), 2)]}
    return {"status": "done", "row": out}


# ======================================================================================= the verdict file

def checked_path(state_dir: str) -> str:
    return os.path.join(os.path.expanduser(state_dir), CHECKED_NAME)


def read_checked(state_dir: str) -> dict:
    """{(t, to): newest verdict row} from alerts_checked.jsonl."""
    out = {}
    try:
        with open(checked_path(state_dir), "r", encoding="utf-8") as fh:
            for line in fh.read().split("\n")[:-1]:
                try:
                    r = json.loads(line)
                    out[(round(float(r["t"]), 3), r["to"])] = r
                except (ValueError, KeyError, TypeError):
                    continue
    except OSError:
        pass
    return out


def append_checked(state_dir: str, row: dict) -> None:
    """One whole line in one write on an append-only descriptor: a reader never sees half a row."""
    data = (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(checked_path(state_dir), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def check_and_store(row: dict, rows: list[dict], state_dir: str, source, home, *, now=None, cache=None,
                    recheck: bool = False, write: bool = True) -> dict:
    """``check_alert`` with the verdict file in front (a stored verdict is returned without any download) and
    behind (a new verdict is appended; not the ``unknown`` of a missing home file, which is a setup fault to fix,
    not a finding)."""
    key = (round(float(row["t"]), 3), row["to"])
    if not recheck:
        have = read_checked(state_dir).get(key)
        if have is not None:
            return {"status": "done", "row": have, "stored": True}
    res = check_alert(row, rows, source, home, now=now, cache=cache)
    if res["status"] == "done" and write and res["row"].get("why") != "no_home_position":
        append_checked(state_dir, res["row"])
    return res


# ======================================================================================= command line

def find_row(rows: list[dict], t: float) -> dict | None:
    """The rise nearest to time t (within 90 s)."""
    cand = [r for r in rows if is_rise(r) and abs(float(r["t"]) - t) <= 90]
    return min(cand, key=lambda r: abs(float(r["t"]) - t)) if cand else None


def cmd_check(a) -> int:
    rows = read_alerts(a.state_dir)
    t = a.t if a.t is not None else datetime.fromisoformat(a.utc.replace("Z", "+00:00")).timestamp()
    row = find_row(rows, t)
    if row is None:
        print(json.dumps({"status": "error", "why": "no rise at that time in the alert files"}))
        return 2
    try:
        res = check_and_store(row, rows, a.state_dir, NoaaSource(), load_home(), recheck=a.recheck,
                              write=not a.no_write)
    except SourceError as e:
        print(json.dumps({"status": "error", "why": str(e)}))
        return 3
    print(json.dumps(res))
    return 0 if res["status"] == "done" else 4


def describe(r: dict) -> str:
    """One plain line for a verdict row."""
    head = f"{r['utc'][:16].replace('T', ' ')}Z  {r['from']:>6} -> {r['to']:<6}"
    if r["verdict"] == "unknown":
        return f"{head}  UNKNOWN ({r['why'].replace('_', ' ')})"
    a, b = r["alert"]["within_km"], r["reference"]["within_km"]
    cnt = "  ".join(f"{k} km: {a[str(k)]} (before: {b[str(k)]})" for k in RINGS_KM[:3])
    word = (f"CONFIRMED within {r['confirmed_ring_km']} km" if r["verdict"] == "confirmed" else
            "NOT CONFIRMED" + (" (lightning present, no rise)" if r["why"] == "lightning_present_no_rise" else ""))
    q = "" if r.get("reference_quiet", True) else "  [no quiet reference time found]"
    return f"{head}  {word:<34} flashes within {cnt}; nearest {r.get('nearest_flash') or 'none in view'}{q}"


def summarize(done: list[dict]) -> list[str]:
    lines = [f"rises checked: {len(done)}"]
    for v, word in (("confirmed", "confirmed by satellite"), ("not_confirmed", "not confirmed"),
                    ("unknown", "unknown (no verdict possible)")):
        lines.append(f"  {word}: {sum(1 for r in done if r['verdict'] == v)}")
    lines.append("by level reached:")
    for lvl in LEVELS[1:]:
        sub = [r for r in done if r["to"] == lvl]
        if sub:
            lines.append(f"  {lvl:<6} {len(sub):>2} rises: " + ", ".join(
                f"{sum(1 for r in sub if r['verdict'] == v)} {v.replace('_', ' ')}"
                for v in ("confirmed", "not_confirmed", "unknown")))
    return lines


def cmd_history(a) -> int:
    rows = read_alerts(a.state_dir)
    rises = [r for r in rows if is_rise(r)]
    home, src, cache = load_home(), NoaaSource(), {}
    done, waiting, failed = [], [], None
    for r in rises:
        try:
            res = check_and_store(r, rows, a.state_dir, src, home, cache=cache, recheck=a.recheck,
                                  write=not a.no_write)
        except SourceError as e:
            failed = str(e)
            break
        if len(cache) > 400:
            cache.clear()
        if res["status"] == "done":
            done.append(res["row"])
            if not a.quiet:
                print(describe(res["row"]), flush=True)
        else:
            waiting.append(r)
            if not a.quiet:
                print(f"{r['utc'][:16].replace('T', ' ')}Z  {r['from']:>6} -> {r['to']:<6}  not yet: {res['why']}",
                      flush=True)
    print(f"\nalert rows: {len(rows)}, of which rises: {len(rises)}")
    print("\n".join(summarize(done)))
    if waiting:
        print(f"waiting for satellite files: {len(waiting)} (run again later)")
    if failed:
        print(f"STOPPED: {failed}. {len(rises) - len(done) - len(waiting)} rises not checked; run again later.")
        return 3
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Check sferic-watch storm alerts against GOES GLM satellite lightning")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "history"):
        p = sub.add_parser(name)
        p.add_argument("--state-dir", default=STATE_DIR)
        p.add_argument("--recheck", action="store_true", help="ignore verdicts already in alerts_checked.jsonl")
        p.add_argument("--no-write", action="store_true", help="do not append to alerts_checked.jsonl")
        if name == "check":
            g = p.add_mutually_exclusive_group(required=True)
            g.add_argument("--t", type=float, help="alert time, epoch seconds")
            g.add_argument("--utc", help="alert time, e.g. 2026-12-04T14:22:01Z")
        else:
            p.add_argument("--quiet", action="store_true", help="only the summary")
    a = ap.parse_args(argv)
    return {"check": cmd_check, "history": cmd_history}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
