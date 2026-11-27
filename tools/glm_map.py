#!/usr/bin/env python3
"""Where the lightning is: GOES-19 Geostationary Lightning Mapper flashes on a map, with range rings round home.

The sferic receiver hears lightning out to a few thousand km but cannot tell which way it is. The satellite can:
GLM sees every flash over the Americas and NOAA publishes the files (20 s each) on a public bucket. This downloads
the last N minutes (whole-hemisphere files; nothing about this station is sent anywhere), plots the flashes
coloured by age, and rings home at 300 / 1000 / 2000 km so the map can be read against the scope's rate.

    python tools/glm_map.py --minutes 15 --out ~/.cache/glm/now.png
    python tools/glm_map.py --serve 8648           # re-drawn every 2 minutes at http://127.0.0.1:8648/

Home is read from a local, private JSON file (--home-file, a GPS fix with "llh" = [lat, lon, h]) and only used to
draw the marker and rings; it never leaves the machine and is not written into the image as text.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import requests

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BUCKET = "https://noaa-goes19.s3.amazonaws.com"
CACHE = Path(os.path.expanduser("~/.cache/glm"))
STATES_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
              "ne_50m_admin_1_states_provinces_lakes.geojson")
HOME_FILE = os.path.expanduser("~/clocklab/private/gps_live_2026-11-02/fix.json")
RINGS_KM = (300, 1000, 2000)


def _keys(hour: datetime) -> list[str]:
    pre = f"GLM-L2-LCFA/{hour:%Y}/{hour.timetuple().tm_yday:03d}/{hour:%H}/"
    r = requests.get(BUCKET, params={"list-type": "2", "prefix": pre}, timeout=30)
    r.raise_for_status()
    return re.findall(r"<Key>([^<]+)</Key>", r.text)


def _start(key: str) -> datetime:
    s = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key)
    y, doy, hh, mm, ss = map(int, s.groups())
    return datetime(y, 1, 1, hh, mm, ss, tzinfo=timezone.utc) + timedelta(days=doy - 1)


def fetch(minutes: float, now: datetime | None = None):
    """(lat, lon, age_minutes) of every GLM flash in the last `minutes`. Files are cached and old ones pruned."""
    now = now or datetime.now(timezone.utc)
    t0 = now - timedelta(minutes=minutes)
    keys = []
    h = t0.replace(minute=0, second=0, microsecond=0)
    while h <= now:
        keys += [k for k in _keys(h) if _start(k) >= t0]
        h += timedelta(hours=1)
    CACHE.mkdir(parents=True, exist_ok=True)
    lat, lon, age = [], [], []
    for k in keys:
        p = CACHE / Path(k).name
        if not p.exists():
            r = requests.get(f"{BUCKET}/{k}", timeout=60)
            if r.status_code != 200:
                continue
            p.write_bytes(r.content)
        try:
            with h5py.File(p) as f:
                la = f["flash_lat"][:].astype(float)
                lo = f["flash_lon"][:].astype(float)
        except OSError:
            p.unlink(missing_ok=True)
            continue
        a = (now - _start(k)).total_seconds() / 60.0
        lat.append(la); lon.append(lo); age.append(np.full(len(la), a))
    for p in CACHE.glob("OR_GLM-L2-LCFA_*.nc"):                     # keep the cache to about two hours
        if time.time() - p.stat().st_mtime > 7200:
            p.unlink(missing_ok=True)
    if not lat:
        return np.zeros(0), np.zeros(0), np.zeros(0), len(keys)
    return np.concatenate(lat), np.concatenate(lon), np.concatenate(age), len(keys)


def _states():
    p = CACHE / "states.geojson"
    if not p.exists():
        p.write_bytes(requests.get(STATES_URL, timeout=120).content)
    lines = []
    for ft in json.loads(p.read_text())["features"]:
        if ft["properties"].get("adm0_a3") not in ("USA", "CAN", "MEX"):
            continue
        g = ft["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            for ring in poly:
                lines.append(np.asarray(ring))
    return lines


def _home(path):
    try:
        la, lo = json.load(open(path))["llh"][:2]
        return float(la), float(lo)
    except (OSError, KeyError, ValueError, TypeError):
        return None


def _ring(la0, lo0, km):
    """A great-circle ring of radius km round (la0, lo0), as lat/lon arrays."""
    d = km / 6371.0
    b = np.linspace(0, 2 * np.pi, 361)
    p1, l1 = math.radians(la0), math.radians(lo0)
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(b))
    l2 = l1 + np.arctan2(np.sin(b) * np.sin(d) * np.cos(p1), np.cos(d) - np.sin(p1) * np.sin(p2))
    return np.degrees(p2), np.degrees(l2)


def _dist_km(la0, lo0, la, lo):
    p1, p2 = math.radians(la0), np.radians(la)
    dl = np.radians(lo) - math.radians(lo0)
    c = np.sin(p1) * np.sin(p2) + math.cos(p1) * np.cos(p2) * np.cos(dl)
    return 6371.0 * np.arccos(np.clip(c, -1, 1))


def draw(minutes=15.0, home_file=HOME_FILE, span_km=2300):
    now = datetime.now(timezone.utc)
    la, lo, age, nfiles = fetch(minutes, now)
    home = _home(home_file)
    fig, ax = plt.subplots(figsize=(10, 7.5), dpi=110)
    fig.patch.set_facecolor("#10141a"); ax.set_facecolor("#10141a")
    for ln in _states():
        ax.plot(ln[:, 0], ln[:, 1], color="#3a4656", lw=0.6)
    if len(la):
        o = np.argsort(-age)                                             # newest drawn on top
        sc = ax.scatter(lo[o], la[o], c=age[o], cmap="autumn", vmin=0, vmax=minutes, s=5, alpha=0.85, lw=0)
        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.01)
        cb.set_label("minutes ago", color="#c8d0da"); cb.ax.tick_params(colors="#c8d0da")
    note = ""
    if home:
        hla, hlo = home
        for km in RINGS_KM:
            rl, rlo = _ring(hla, hlo, km)
            ax.plot(rlo, rl, color="#6fa8dc", lw=0.8, ls="--")
            ax.text(rlo[0], rl[0], f" {km} km", color="#6fa8dc", fontsize=8, va="bottom")
        ax.plot(hlo, hla, marker="*", color="#7cf", ms=13, mec="white", mew=0.8)
        if len(la):
            d = _dist_km(hla, hlo, la, lo)
            near = [(km, int((d <= km).sum())) for km in RINGS_KM]
            note = "   flashes within " + ", ".join(f"{km} km: {n}" for km, n in near)
        dlat = span_km / 111.0
        dlon = dlat / max(0.2, math.cos(math.radians(hla)))
        ax.set_xlim(hlo - dlon, hlo + dlon); ax.set_ylim(hla - dlat, hla + dlat)
    else:
        ax.set_xlim(-130, -60); ax.set_ylim(15, 55)
    ax.set_aspect(1 / max(0.2, math.cos(math.radians(ax.get_ylim()[0] / 2 + ax.get_ylim()[1] / 2))))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#3a4656")
    ax.set_title(f"GOES-19 lightning, last {minutes:g} min to {now:%H:%M} UTC: {len(la)} flashes ({nfiles} files){note}",
                 color="#e6edf3", fontsize=10)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


PAGE = b"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Lightning map</title><style>body{margin:0;background:#10141a;color:#c8d0da;font:14px sans-serif;text-align:center}
img{max-width:100%;height:auto}</style><img id=m src="map.png"><p>Redrawn every 2 minutes.</p>
<script>setInterval(()=>{document.getElementById('m').src='map.png?'+Date.now()},120000)</script>"""


def serve(port, minutes, home_file):
    state = {"png": draw(minutes, home_file)}

    def loop():
        while True:
            time.sleep(120)
            try:
                state["png"] = draw(minutes, home_file)
            except Exception as e:                                       # noqa: BLE001  keep serving the last map
                print("redraw failed:", e, flush=True)
    threading.Thread(target=loop, daemon=True).start()

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            body, ct = (state["png"], "image/png") if self.path.startswith("/map.png") else (PAGE, "text/html")
            self.send_response(200); self.send_header("Content-Type", ct)
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

        def log_message(self, *a):
            pass
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--home-file", default=HOME_FILE)
    ap.add_argument("--out", default=None, help="write one PNG and exit")
    ap.add_argument("--serve", type=int, default=None, help="serve a self-refreshing page on 127.0.0.1:PORT")
    a = ap.parse_args()
    if a.serve:
        serve(a.serve, a.minutes, a.home_file)
    else:
        out = Path(os.path.expanduser(a.out or str(CACHE / "now.png")))
        out.write_bytes(draw(a.minutes, a.home_file))
        print(out)


if __name__ == "__main__":
    main()
