"""Night-by-night timing calibration: how many ms the radio's clicks sit after the GOES lightning satellite's flashes.

    python tools/lag_calib.py run       # every finished day in the archive not done yet (the daily timer runs this)
    python tools/lag_calib.py show      # the pooled result in plain words

The live page (tools/storm_panel.py) fits this offset from the last 30 minutes only, and only while a page is open.
One night gave about -10 ms, too little to trust. This tool gathers it every day without a page:

  1. For one finished UTC day of the watcher's archive (archive/minutes-YYYYMMDD.jsonl and events-YYYYMMDD.jsonl) it
     keeps the TRUSTED minutes (the minute row's own ``trusted`` flag: no mains-hum flood, no gating flood) and in
     them the strong clicks (16-30 kHz confirmed or two-band, not hum-flagged).
  2. It picks at most ``--max-blocks`` stretches of trusted minutes (the ones with the most strong clicks, each
     5-20 minutes) and fetches the satellite's 20 s files for them plus a minute either side, from the satellite that
     sees home best. That caps the download at about 120 MB a day; a day with no trusted minutes downloads nothing.
  3. It builds the same lag histogram the live page builds (click time minus first-group time minus d / 0.89 c,
     +-50 ms in 1 ms bins, groups within 2000 km) and appends ONE row per day to ``lag_calib.jsonl`` in the
     watcher's folder.
  4. It adds every day's histogram together and fits the spike (storm_panel.fit_lag) into ``lag_calib.json``.
     The offset is "locked" when the pooled spike is clear (z >= 8) and at least 3 days with clicks went into it;
     only then does the live page use it as its default instead of 0 ms (the page still refits live when its own
     spike is clear).

Privacy: the station position is read from the private station file only to turn flash positions into distances,
inside this process. Both output files hold histograms of counts and day totals only: no position, no distance list.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sferic_watch import glm_check  # noqa: E402
import storm_panel as sp  # noqa: E402

STATE_DIR = "~/.local/state/sferic-watch"
ROWS_NAME, POOLED_NAME = "lag_calib.jsonl", "lag_calib.json"
SCHEMA = "sferic-watch/lag-calib/1"
MIN_BLOCK_MIN, MAX_BLOCK_MIN = 5, 20
PAD_S = 60.0
LOCK_Z, LOCK_DAYS = 8.0, 3
BACK_DAYS = 14


def _read_jsonl(path):
    out = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh.read().split("\n")[:-1]:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return out


def trusted_blocks(minutes, events, max_blocks):
    """[(t0, t1, click_times)] of the best stretches of consecutive trusted minutes (most strong clicks first)."""
    good = sorted(float(m["t"]) for m in minutes if m.get("trusted") and m.get("t") is not None)
    strong = np.sort(np.array([float(e["t"]) for e in events
                               if (e.get("conf") or e.get("coinc_hi")) and not e.get("hum") and e.get("t") is not None],
                              float))
    runs, cur = [], []
    for t in good:
        if cur and (t - cur[-1] > 90 or len(cur) >= MAX_BLOCK_MIN):
            runs.append(cur)
            cur = []
        cur.append(t)
    if cur:
        runs.append(cur)
    blocks = []
    for r in runs:
        if len(r) < MIN_BLOCK_MIN:
            continue
        t0, t1 = r[0], r[-1] + 60.0
        clicks = strong[(strong >= t0) & (strong < t1)]
        if len(clicks):
            blocks.append((t0, t1, clicks))
    blocks.sort(key=lambda b: -len(b[2]))
    return sorted(blocks[:max_blocks], key=lambda b: b[0])


def day_row(day, minutes, events, source, home, max_blocks=6):
    """One day's histogram row (downloads the satellite files of its blocks)."""
    base = {"schema": SCHEMA, "day": day, "done_utc": glm_check.iso(time.time()),
            "minutes": len(minutes), "trusted_minutes": sum(1 for m in minutes if m.get("trusted"))}
    nb = int(round(sp.LAG_HALF_S / sp.LAG_STEP_S))
    h = np.zeros(2 * nb + 1, int)
    blocks = trusted_blocks(minutes, events, max_blocks)
    if not blocks:
        return {**base, "status": "no_trusted_clicks", "blocks": 0, "n_clicks": 0, "files": 0, "groups": 0,
                "hist": {"lo_ms": -sp.LAG_HALF_S * 1e3, "step_ms": sp.LAG_STEP_S * 1e3, "counts": h.tolist()}}
    sat = glm_check.sats_for(home)[0]
    n_clicks = n_files = n_groups = 0
    for t0, t1, clicks in blocks:
        keys = source.list(sat, t0 - PAD_S, t1 + PAD_S)

        def fetch(key):
            try:
                return sp.decode_glm(source.get(sat, key), sat, home)
            except glm_check.SourceError as e:
                if "not reachable" in str(e):
                    raise
                return None
            except Exception:                          # noqa: BLE001  a broken or missing file is skipped
                return None
        with ThreadPoolExecutor(4) as ex:
            decs = list(ex.map(fetch, [key for key, _ts in keys]))
        gt, gd, gf = [], [], []
        for k, dec in enumerate(decs):
            if dec is None:
                continue
            n_files += 1
            g = dec["group"]
            gt.append(g["t"])
            gd.append(g["dist_km"])
            gf.append(np.asarray(g["flash"], np.int64) + k * 1_000_000)    # flash index unique per file
        if not gt:
            continue
        ft, fd = sp.first_groups(np.concatenate(gt), np.concatenate(gd), np.concatenate(gf))
        h += sp.lag_histogram(clicks, ft, fd)
        n_clicks += len(clicks)
        n_groups += len(ft)
    lag, z, used = sp.fit_lag(h)
    return {**base, "status": "ok", "satellite": f"GOES-{sat}", "blocks": len(blocks), "n_clicks": n_clicks,
            "files": n_files, "groups": n_groups, "lag_ms": round(lag * 1e3, 2), "z": round(z, 1), "fitted": used,
            "hist": {"lo_ms": -sp.LAG_HALF_S * 1e3, "step_ms": sp.LAG_STEP_S * 1e3, "counts": h.tolist()}}


def pooled(rows):
    """The fit of all days added together."""
    used = [r for r in rows if r.get("n_clicks")]
    if not used:
        return {"schema": SCHEMA, "days": 0, "days_with_clicks": 0, "n_clicks": 0, "lag_ms": None, "z": 0.0,
                "fitted": False, "locked": False}
    h = np.sum([np.asarray(r["hist"]["counts"], int) for r in used], axis=0)
    lag, z, fit = sp.fit_lag(h)
    locked = bool(fit and z >= LOCK_Z and len(used) >= LOCK_DAYS)
    return {"schema": SCHEMA, "updated_utc": glm_check.iso(time.time()), "days": len(rows),
            "days_with_clicks": len(used), "n_clicks": int(sum(r["n_clicks"] for r in used)),
            "first_day": min(r["day"] for r in used), "last_day": max(r["day"] for r in used),
            "lag_ms": round(lag * 1e3, 2) if fit else None, "z": round(z, 1), "fitted": bool(fit), "locked": locked,
            "hist": {"lo_ms": -sp.LAG_HALF_S * 1e3, "step_ms": sp.LAG_STEP_S * 1e3, "counts": h.tolist()}}


def load_locked(state_dir=STATE_DIR):
    """(lag_s, info) of a locked calibration, else (None, info or None). Used by the live page."""
    try:
        with open(os.path.join(os.path.expanduser(state_dir), POOLED_NAME), "r", encoding="utf-8") as fh:
            p = json.load(fh)
    except (OSError, ValueError):
        return None, None
    info = {k: p.get(k) for k in ("lag_ms", "z", "days_with_clicks", "n_clicks", "locked", "first_day", "last_day")}
    if p.get("locked") and p.get("lag_ms") is not None:
        return float(p["lag_ms"]) / 1e3, info
    return None, info


def write_json_atomic(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, separators=(",", ":"))
    os.replace(tmp, path)


def cmd_run(a, source=None, home=None, today=None):
    d = Path(os.path.expanduser(a.state_dir))
    home = home if home is not None else glm_check.load_home()
    if home is None or not glm_check.sats_for(home):
        print("no station file, or home is outside the satellites' view: nothing to do")
        return 1
    source = source or glm_check.NoaaSource(timeout=60.0, tries=3)
    rows_path = d / ROWS_NAME
    rows = _read_jsonl(rows_path)
    done = {r.get("day") for r in rows}
    today = today or datetime.now(timezone.utc).strftime("%Y%m%d")
    oldest = (datetime.strptime(today, "%Y%m%d") - timedelta(days=a.days)).strftime("%Y%m%d")
    days = sorted(p.name[8:16] for p in (d / "archive").glob("minutes-*.jsonl"))
    todo = [x for x in days if oldest <= x < today and x not in done]
    for day in todo:
        minutes = _read_jsonl(d / "archive" / f"minutes-{day}.jsonl")
        events = _read_jsonl(d / "archive" / f"events-{day}.jsonl")
        try:
            row = day_row(day, minutes, events, source, home, a.max_blocks)
        except glm_check.SourceError as e:
            print(f"{day}: satellite not reachable ({e}); tried again next run")
            continue
        with open(rows_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        rows.append(row)
        print(f"{day}: {row['trusted_minutes']} trusted minutes, {row['n_clicks']} strong clicks in "
              f"{row['blocks']} stretches, {row['files']} satellite files"
              + (f", lag {row['lag_ms']:+.1f} ms (z {row['z']})" if row.get("fitted") else ""))
    p = pooled(rows)
    write_json_atomic(d / POOLED_NAME, p)
    print(describe(p))
    return 0


def describe(p):
    if not p.get("days_with_clicks"):
        return "no usable night yet (no trusted minutes with strong clicks): the live page keeps its default of 0 ms"
    s = (f"{p['days_with_clicks']} day(s), {p['n_clicks']} strong clicks: ")
    if p.get("fitted"):
        s += f"clicks come {p['lag_ms']:+.1f} ms after the satellite's flash time (spike z = {p['z']})"
    else:
        s += f"no clear spike yet (z = {p['z']})"
    s += ". LOCKED: the live page uses it." if p.get("locked") else \
        f". Not locked yet (needs z >= {LOCK_Z:g} over at least {LOCK_DAYS} days)."
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description="Night-by-night radio-vs-satellite timing calibration")
    ap.add_argument("cmd", choices=("run", "show"))
    ap.add_argument("--state-dir", default=STATE_DIR)
    ap.add_argument("--days", type=int, default=BACK_DAYS, help="look this many days back (default %(default)s)")
    ap.add_argument("--max-blocks", type=int, default=6, help="stretches per day (default %(default)s)")
    a = ap.parse_args(argv)
    if a.cmd == "show":
        p = pooled(_read_jsonl(Path(os.path.expanduser(a.state_dir)) / ROWS_NAME))
        print(describe(p))
        return 0
    return cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
