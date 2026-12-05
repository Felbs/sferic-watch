"""Replay the storm-level rule, old (``live-1``, frozen in bench/alert_v1.py) and current, over recorded minutes.

    python bench/alert_replay.py history [--state-dir DIR] [--out DIR]     # the live watcher's whole record
    python bench/alert_replay.py corpus  [--out DIR] [--workers 3]         # the banked bench corpus (150 captures)
    python bench/alert_replay.py glm     [--every-min 30] [--sample-min 1] # sample the satellite over the record
    python bench/alert_replay.py storm   [--baseline-utc 2026-12-02T12:00:00Z]   # a real storm on today's background

It only READS the watcher's files (minutes, events, alerts and their archive); it never touches the radio or the
running watcher. Everything it writes goes under ``--out`` (default ~/.cache/sferic-watch-alert).

history
    Minute rows and events of the state dir in time order, holes as they are. Rows written before ``live-2`` have
    no periodic-train fields; they are computed here from the events of each minute (``sferic_watch.periodic``,
    exactly what the live chain does at commit time) and such minutes are marked untrusted, as live-2 would have
    written them. Then both rules are fed the same rows. Printed: every rise of each rule with the satellite verdict
    when ``alerts_checked.jsonl`` has one (the verdict word only), the front-end steps found, the minutes vetoed, and
    how much of the time the level could not rise. The new rule's alert rows are written to OUT/history/alerts.jsonl,
    so a rise without a verdict can be checked:
        python -m sferic_watch.glm_check check --state-dir OUT/history --utc <time of the rise>

glm
    Fetches GOES GLM files by time (public NOAA bucket, nothing about the station is sent; ``glm_check``'s own
    counting) for one minute every half hour of the record and keeps flashes per ring in OUT/glm_survey.jsonl
    (private: ring counts). ``history`` then also prints the level in the hours with most lightning in range and
    the rank correlation of the statistic with the satellite. Needs network and h5py; about 0.9 MB per sample.

storm
    A constructed case on the mock radio (``cmd_storm``): the live daemon replays the 70 strongest minutes of the
    bench's storm night after restoring six quiet hours of the live record as its baseline.

corpus
    Runs the live chain (``live.Chain``, each capture its own segment at its sidecar time, as the stress bench's
    soak does) over the bench corpus, keeps minute rows and events under OUT/corpus/, replays both rules and sets the
    rises against GOES GLM flashes within 1000 km (per minute, from the private bench GLM files: times and distances
    only, no positions). Needs the captures (bench/corpus.json paths) and about 1 CPU-hour the first time.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import alert_v1  # noqa: E402
from sferic_watch import live as lv  # noqa: E402
from sferic_watch import periodic as pdc  # noqa: E402

OUT = os.path.join("~", ".cache", "sferic-watch-alert")
CORPUS_GLOB = os.path.join("~", "dlayer_run", "data", "vlf", "*", "vlf_*.cs16")
GLM_DIR = os.path.join("~", ".local", "share", "sferic-watch", "glm")
STAMP_OFFSET_S = 0.026
RANK = {n: i for i, n in enumerate(lv.LEVELS)}


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_jsonl(path: str) -> list[dict]:
    out = []
    try:
        with open(path, "rb") as f:
            for ln in f:
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(r, dict):
                    out.append(r)
    except OSError:
        pass
    return out


def day_files(state_dir: str, name: str) -> list[str]:
    d = os.path.expanduser(state_dir)
    return sorted(glob.glob(os.path.join(d, "archive", f"{name}-*.jsonl"))) + [os.path.join(d, f"{name}.jsonl")]


def load_minutes(state_dir: str) -> list[dict]:
    """Minute rows (no gap rows) in time order."""
    rows = [r for p in day_files(state_dir, "minutes") for r in read_jsonl(p)
            if not r.get("gap") and isinstance(r.get("t"), (int, float))]
    rows.sort(key=lambda r: r["t"])
    return rows


def load_event_times(state_dir: str, cache_dir: str) -> np.ndarray:
    """Sorted event times (epoch s) of the whole record. Each day file is parsed once and kept as a small .npy
    under ``cache_dir`` (keyed by the file's size, so the growing current day is read again)."""
    os.makedirs(cache_dir, exist_ok=True)
    parts = []
    for p in day_files(state_dir, "events"):
        if not os.path.exists(p):
            continue
        c = os.path.join(cache_dir, f"{os.path.basename(p)[:-6]}.{os.path.getsize(p)}.npy")
        if os.path.exists(c):
            parts.append(np.load(c))
            continue
        for stale in glob.glob(os.path.join(cache_dir, f"{os.path.basename(p)[:-6]}.*.npy")):
            os.remove(stale)
        t = np.array([r["t"] for r in read_jsonl(p) if isinstance(r.get("t"), (int, float))], float)
        np.save(c, t)
        parts.append(t)
    return np.sort(np.concatenate(parts)) if parts else np.zeros(0)


def add_periodic(rows: list[dict], ev_t: np.ndarray) -> int:
    """Give rows without the periodic-train fields what live-2 writes (``live.periodic_fields``), from the event
    times of their minute. Returns how many rows became untrusted for it."""
    n = 0
    for r in rows:
        if "periodic_share" in r:
            continue
        a, b = np.searchsorted(ev_t, [r["t"], r["t"] + float(r.get("dur_s") or 60.0)])
        if lv.periodic_fields(r, ev_t[a:b]):
            n += 1
    return n


def what_if(a) -> str:
    """Apply the what-if switches of the command line to the rule (this process only). Returns a note for the output."""
    notes = []
    if a.no_step:
        lv.STEP_DB = float("inf")
        notes.append("front-end step rule OFF")
    if a.seg_hold_min is not None:
        lv.SEG_HOLD_MIN = a.seg_hold_min
        notes.append(f"segment hold {a.seg_hold_min} min")
    if a.no_periodic:
        notes.append("periodic veto OFF")
    return ("  [what-if: " + ", ".join(notes) + "]") if notes else ""


def replay(rows: list[dict], make_alert) -> tuple[list[dict], list[dict]]:
    """Feed the rows to a fresh rule. Returns (alert rows, per-minute state: t, level, hold, status, step)."""
    al = make_alert()
    alerts, trace = [], []
    for r in rows:
        a = al.feed(float(r["t"]), r)
        if a is not None:
            alerts.append(a)
        s = al.last
        trace.append({"t": r["t"], "level": s["level"], "hold": s.get("hold"), "status": s["status"],
                      "stat": s.get("stat_per_min", s.get("stat_conf_per_min")),
                      "base": s.get("baseline_per_min", s.get("baseline_conf_per_min")),
                      "step": (s.get("frontend_step") or {}).get("t")})
    return alerts, trace


def rises(alerts: list[dict]) -> list[dict]:
    return [a for a in alerts if RANK[a["to"]] > RANK[a["from"]]]


def verdicts(path: str) -> dict:
    """{(t rounded, to): verdict word} from an alerts_checked.jsonl (only the word is used)."""
    return {(round(float(r["t"]), 3), r["to"]): r.get("verdict") for r in read_jsonl(os.path.expanduser(path))
            if "t" in r and "to" in r}


def steps_of(trace: list[dict]) -> list[float]:
    out = []
    for s in trace:
        if s["step"] is not None and (not out or s["step"] != out[-1]):
            out.append(s["step"])
    return out


def fmt_rise(a: dict, verdict=None, extra: str = "") -> str:
    stat = a.get("stat_per_min", a.get("stat_conf_per_min"))
    base = a.get("baseline_per_min", a.get("baseline_conf_per_min"))
    v = "" if verdict is None else f"  satellite: {verdict.replace('_', ' ')}"
    return (f"  {a['utc'][:16].replace('T', ' ')}Z  {a['from']:>6} -> {a['to']:<6} stat {stat:8.1f}  baseline {base:6.1f} "
            f"({a['baseline_source']})  ratio {a['ratio']:5.1f}{v}{extra}")


def write_alerts(path: str, alerts: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for a in alerts:
            f.write(json.dumps(a, separators=(",", ":")) + "\n")


def summary(rows, new_tr) -> dict:
    n = len(rows)
    usable = sum(1 for r in rows if lv.alert_rate(r) is not None)
    hold = {}
    for s in new_tr:
        k = s["hold"] or ("no_statistic" if s["status"] == "too_few_trusted_minutes" else
                          "learning" if s["status"] == "learning_baseline" else None)
        if k:
            hold[k] = hold.get(k, 0) + 1
    return {"minutes": n, "usable_for_the_level": usable,
            "periodic_minutes": sum(1 for r in rows if "periodic" in (r.get("untrusted_because") or [])),
            "minutes_the_level_could_not_rise": hold,
            "share_could_not_rise": round(sum(hold.values()) / n, 3) if n else None}


# ============================================================================================= history

def cmd_history(a) -> int:
    out = os.path.join(os.path.expanduser(a.out), "history")
    rows = load_minutes(a.state_dir)
    if not rows:
        print("no minute rows in", a.state_dir)
        return 2
    ev_t = load_event_times(a.state_dir, os.path.join(os.path.expanduser(a.out), "events_cache"))
    note = what_if(a)
    old_al, old_tr = replay(rows, alert_v1.Alert)        # the old rule sees the rows as they were written
    n_per = 0 if a.no_periodic else add_periodic(rows, ev_t)
    new_al, new_tr = replay(rows, lv.Alert)
    ver = verdicts(a.checked or os.path.join(a.state_dir, "alerts_checked.jsonl"))
    ver.update(verdicts(os.path.join(out, "alerts_checked.jsonl")))
    recorded = rises([r for p in day_files(a.state_dir, "alerts") for r in read_jsonl(p) if "to" in r])
    old_r, new_r = rises(old_al), rises(new_al)
    print(f"record: {rows[0]['utc']} .. {rows[-1]['utc']}, {len(rows)} minutes, {ev_t.size} events")
    print(f"rises the watcher wrote: {len(recorded)};  live-1 rule replayed: {len(old_r)} "
          f"({sum(1 for x in old_r if any(abs(x['t'] - y['t']) < 1 and x['to'] == y['to'] for y in recorded))} "
          f"the same minute and level)")
    for name, rs in (("OLD rule (live-1, confirmed rate)", old_r), (f"NEW rule ({lv.LIVE_VERSION}, {lv.STAT_KIND}){note}", new_r)):
        print(f"\n{name}: {len(rs)} rises")
        cnt = {}
        for x in rs:
            v = ver.get((round(float(x["t"]), 3), x["to"]))
            if v is None:                          # the replayed minute can differ by a rounding from the written one
                v = next((w for (t, to), w in ver.items() if abs(t - x["t"]) < 1 and to == x["to"]), None)
            cnt[v or "not checked"] = cnt.get(v or "not checked", 0) + 1
            print(fmt_rise(x, v or "not checked"))
        print("  satellite:", ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in sorted(cnt.items())) or "-")
    st = steps_of(new_tr)
    print(f"\nfront-end steps (baseline started again): {len(st)}")
    for t in st:
        print("  ", iso(t))
    print(f"minutes vetoed as periodic (computed here for rows without the field): {n_per}")
    print(json.dumps(summary(rows, new_tr), indent=1))
    survey_report(os.path.expanduser(a.out), rows, new_tr)
    write_alerts(os.path.join(out, "alerts.jsonl"), new_al)
    write_alerts(os.path.join(out, "alerts_v1.jsonl"), old_al)
    with open(os.path.join(out, "trace.jsonl"), "w") as f:
        for s in new_tr:
            f.write(json.dumps(s, separators=(",", ":")) + "\n")
    print(f"written: {out}/alerts.jsonl (new rule), alerts_v1.jsonl, trace.jsonl")
    return 0


# ============================================================================================= glm survey

SURVEY = "glm_survey.jsonl"


def cmd_glm(a) -> int:
    """Sample the satellite over the record: flashes per ring in ``--sample-min`` minutes every ``--every-min``
    minutes, wherever the watcher has minute rows. Appends to OUT/glm_survey.jsonl (private, like
    alerts_checked.jsonl: ring counts only, no positions; keep it out of the repo). Resumes where it stopped."""
    from sferic_watch import glm_check as gc
    rows = load_minutes(a.state_dir)
    home = gc.load_home()
    sat = gc.pick_satellite(home) if home else None
    if not rows or sat is None:
        print("no minute rows, or no home position / satellite")
        return 2
    out = os.path.join(os.path.expanduser(a.out), SURVEY)
    done = {round(r["t"]) for r in read_jsonl(out)}
    have = np.array([r["t"] for r in rows])
    step = a.every_min * 60
    todo = [t for t in np.arange(np.floor(have[0] / step) * step, have[-1], step)
            if round(t) not in done and np.abs(have - t).min() < step / 2]
    src = gc.NoaaSource()
    fd = os.open(out, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        for i, t in enumerate(todo):
            try:
                c = gc.count_window(home, sat, t, t + a.sample_min * 60, src, {}, workers=a.workers)
            except gc.SourceError as e:
                print("stopped:", e)
                return 3
            rec = {"t": float(t), "utc": iso(t), "files": c["files"], "files_expected": c["files_expected"],
                   "within_km": c["within_km"]}
            os.write(fd, (json.dumps(rec, separators=(",", ":")) + "\n").encode())
            if (i + 1) % 50 == 0:
                print(f"  {i + 1} of {len(todo)} samples", flush=True)
    finally:
        os.close(fd)
    print(f"{len(todo)} new samples, {len(done) + len(todo)} in {out}")
    return 0


def survey_report(out_dir: str, rows: list[dict], tr: list[dict], top: int = 12) -> None:
    """The new level in the sampled hours with most satellite lightning in range, and how the statistic follows the
    satellite over the whole record (rank correlation, per ring)."""
    sv = [r for r in read_jsonl(os.path.join(out_dir, SURVEY)) if r.get("files")]
    if not sv:
        return
    t = np.array([r["t"] for r in rows])
    val = np.array([np.nan if (x := lv.alert_rate(r)) is None else x for r in rows])
    was = np.array([np.nan if (x := alert_v1.alert_rate({**r, "trusted": r.get("trusted") or r.get(
        "untrusted_because") == ["periodic"], "untrusted_because": [w for w in r.get("untrusted_because") or []
                                                                    if w != "periodic"]})) is None else x for r in rows])
    per = np.array(["periodic" in (r.get("untrusted_because") or []) for r in rows])
    lvl = np.array([s["level"] for s in tr])
    base = np.array([np.nan if s["base"] is None else s["base"] for s in tr])
    hold = [s["hold"] or ("" if s["status"] == "ok" else s["status"]) for s in tr]
    recs = []
    for r in sv:
        k = np.flatnonzero((t >= r["t"] - 600) & (t < r["t"] + 600))
        if k.size < 10 or np.isfinite(val[k]).sum() < 5:
            continue
        mins = r["files"] * 20 / 60.0
        recs.append({"utc": r["utc"], "stat": float(np.nanmedian(val[k])),
                     "old": float(np.nanmedian(was[k])) if np.isfinite(was[k]).any() else float("nan"), "base": float(np.nanmedian(base[k]))
                     if np.isfinite(base[k]).any() else float("nan"), "level": int(lvl[k].max()),
                     "hold": max(set(hold[i] for i in k), key=[hold[i] for i in k].count), "periodic": int(per[k].sum()),
                     **{f"g{km}": r["within_km"][str(km)] / mins for km in (500, 1000, 2000)}})
    if len(recs) < 10:
        return
    print(f"\nsatellite survey: {len(recs)} samples with a readable statistic (20-minute median round each sample)")
    from scipy.stats import spearmanr
    st = np.array([x["stat"] for x in recs])
    so = np.array([x["old"] for x in recs])
    for km in (500, 1000, 2000):
        g = np.array([x[f"g{km}"] for x in recs])
        rho, p = spearmanr(g, st)
        ok = np.isfinite(so)
        rho_old = spearmanr(g[ok], so[ok])[0]
        print(f"  flashes within {km:4d} km: zero in {int((g == 0).sum())} samples, median {np.median(g):.1f}/min, "
              f"max {g.max():.0f}/min;  rank correlation with the new statistic {rho:+.2f} (p {p:.2g}), "
              f"with the old one (confirmed rate) {rho_old:+.2f}")
    for km in (500, 1000):
        print(f"  the {top} samples with most flashes within {km} km: flashes/min | statistic / baseline = ratio | level | cannot rise because")
        for x in sorted(recs, key=lambda x: -x[f"g{km}"])[:top]:
            ratio = x["stat"] / x["base"] if np.isfinite(x["base"]) and x["base"] > 0 else float("nan")
            print(f"    {x['utc'][:16].replace('T', ' ')}Z  {x[f'g{km}']:6.1f} | {x['stat']:6.1f} / {x['base']:5.1f} = {ratio:4.1f} | "
                  f"{lv.LEVELS[x['level']]:<6} | {x['hold'] or '-'}")


# ============================================================================================= corpus

def sidecar_t0(path: str) -> float:
    with open(os.path.splitext(path)[0] + ".json") as f:
        return datetime.fromisoformat(json.load(f)["utc"]).timestamp() - STAMP_OFFSET_S


def cap_id(path: str) -> str:
    return f"{os.path.basename(os.path.dirname(path))}_{os.path.basename(path)[4:-5]}"


def chain_capture(job) -> str:
    """One capture through the live chain: OUT/corpus/<id>.json with its minute rows and event times."""
    path, dst = job
    if os.path.exists(dst):
        return dst
    t0 = sidecar_t0(path)
    ch = lv.Chain()
    raw = np.memmap(path, np.int16, "r")
    res, step = [], 2 * int(lv.FS) * 30
    for k in range(0, raw.size - raw.size % 2, step):
        res += ch.push(np.array(raw[k:k + step]))
    res += ch.end()
    mins, evs = [], []
    for r in res:
        t = t0 + r["t0_s"]
        row = {"utc": iso(t), "t": round(t, 6), **{k: v for k, v in r["row"].items() if k != "t0_s"},
               "health": r["health"], "segment": cap_id(path), "seg_minute": r["minute"]}
        mins.append(row)
        evs += [round(t0 + float(x), 6) for x in r["events"]["t_start"]]
    with open(dst + ".tmp", "w") as f:
        json.dump({"minutes": mins, "events": evs}, f)
    os.replace(dst + ".tmp", dst)
    return dst


def glm_per_min(cid: str, t0: float, km: float = 1000.0):
    """GLM flashes within ``km`` per minute of a capture (10 values), or None without its private GLM file."""
    g = os.path.join(os.path.expanduser(GLM_DIR), f"glm_{cid}.npz")
    if not os.path.exists(g):
        return None
    z = np.load(g)
    ft, fd = z["flash_t"], z["flash_dist_km"]                # times and distances only, never positions
    return np.histogram(ft[fd <= km], bins=np.arange(t0, t0 + 601, 60))[0]


def cmd_corpus(a) -> int:
    from concurrent.futures import ProcessPoolExecutor
    out = os.path.join(os.path.expanduser(a.out), "corpus")
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.expanduser(CORPUS_GLOB)))
    if not files:
        print("no corpus captures found")
        return 2
    jobs = [(f, os.path.join(out, cap_id(f) + ".json")) for f in files]
    with ProcessPoolExecutor(max(1, a.workers)) as ex:
        for i, d in enumerate(ex.map(chain_capture, jobs)):
            if not a.quiet and (i + 1) % 25 == 0:
                print(f"  chain: {i + 1} of {len(jobs)} captures", flush=True)
    rows, ev, glm = [], [], {}
    for f, d in jobs:
        doc = json.load(open(d))
        rows += doc["minutes"]
        ev += doc["events"]
        if doc["minutes"]:
            g = glm_per_min(cap_id(f), doc["minutes"][0]["t"])
            if g is not None:
                for k, r in enumerate(doc["minutes"][:10]):
                    glm[r["t"]] = int(g[k])
    rows.sort(key=lambda r: r["t"])
    ev_t = np.sort(np.array(ev, float))
    note = what_if(a)
    old_al, old_tr = replay(rows, alert_v1.Alert)
    n_per = 0 if a.no_periodic else add_periodic(rows, ev_t)
    new_al, new_tr = replay(rows, lv.Alert)
    t = np.array([r["t"] for r in rows])
    gv = np.array([glm.get(r["t"], np.nan) for r in rows], float)

    def glm_before(x):                              # mean GLM flashes/min within 1000 km, the 10 minutes up to x
        k = (t > x - 600) & (t <= x)
        return float(np.nanmean(gv[k])) if np.isfinite(gv[k]).any() else float("nan")
    print(f"corpus: {len(files)} captures, {len(rows)} minutes, {ev_t.size} events, {rows[0]['utc']} .. {rows[-1]['utc']}")
    for name, al in (("OLD rule (live-1, confirmed rate)", old_al), (f"NEW rule ({lv.LIVE_VERSION}, {lv.STAT_KIND}){note}", new_al)):
        rs = rises(al)
        print(f"\n{name}: {len(rs)} rises, {len(al) - len(rs)} steps down")
        for x in al:
            if RANK[x["to"]] > RANK[x["from"]]:
                print(fmt_rise(x, extra=f"  GLM within 1000 km, last 10 min: {glm_before(x['t']):.1f}/min"))
            else:
                print(f"  {x['utc'][:16].replace('T', ' ')}Z  {x['from']:>6} -> {x['to']:<6} ({x['reason']})")
    # the level in the hours the satellite saw most lightning in range
    caps = {}
    for r, s_old, s_new in zip(rows, old_tr, new_tr):
        c = caps.setdefault(r["segment"], {"glm": [], "old": 0, "new": 0, "stat": [], "base": []})
        c["glm"].append(glm.get(r["t"], np.nan))
        c["old"] = max(c["old"], s_old["level"])
        c["new"] = max(c["new"], s_new["level"])
        if s_new["stat"] is not None:
            c["stat"].append(s_new["stat"])
        if s_new["base"] is not None:
            c["base"].append(s_new["base"])
    ranked = sorted(((float(np.nanmean(c["glm"])), k) for k, c in caps.items() if np.isfinite(c["glm"]).any()),
                    reverse=True)
    print("\nthe 12 captures with most GLM flashes within 1000 km (per min): highest level, old | new rule; new statistic / baseline")
    for g, k in ranked[:12]:
        c = caps[k]
        st = f"{np.median(c['stat']):6.1f}" if c["stat"] else "     -"
        bs = f"{np.median(c['base']):5.1f}" if c["base"] else "    -"
        print(f"  {k}  GLM {g:6.1f}  {lv.LEVELS[c['old']]:>6} | {lv.LEVELS[c['new']]:<6}  {st} / {bs}")
    per = [r for r in rows if "periodic" in (r.get("untrusted_because") or [])]
    print(f"\nminutes vetoed as periodic: {n_per} of {len(rows)}" + "".join(
        f"\n   {r['utc']}  n {r['n_events']}  period {r['periodic_ms']} ms  share {r['periodic_share']}  z {r['periodic_z']}"
        for r in per[:40]))
    sh = np.array([r.get("periodic_share") or 0.0 for r in rows if r["n_events"] >= pdc.N_MIN])
    if sh.size:
        print("periodic share over the corpus minutes with >= %d events: median %.3f, 99 %% %.3f, max %.3f (veto at %.2f)"
              % (pdc.N_MIN, np.median(sh), np.percentile(sh, 99), sh.max(), pdc.SHARE_MIN))
    print(f"front-end steps: {[iso(x) for x in steps_of(new_tr)]}")
    print(json.dumps(summary(rows, new_tr), indent=1))
    write_alerts(os.path.join(out, "replay", "alerts.jsonl"), new_al)
    write_alerts(os.path.join(out, "replay", "alerts_v1.jsonl"), old_al)
    return 0


# ============================================================================================= storm (mock radio)

STORM_FILES = ("20261106/vlf_0730Z", "20261106/vlf_0800Z", "20261106/vlf_0830Z", "20261106/vlf_0900Z",
               "20261106/vlf_0930Z", "20261106/vlf_1000Z", "20261106/vlf_1030Z")


def cmd_storm(a) -> int:
    """A CONSTRUCTED case, to see what a real storm does to the level on today's background: the live daemon on
    the mock radio replays the seven captures of 2026-11-06 07:30-10:40Z back to back (one 70-minute segment; GOES
    GLM saw 8-19 flashes a minute within 500 km then, and the antenna feed stayed in one state), after a start
    that restores a quiet baseline: the 6 hours of the live record that end at ``--baseline-utc``, moved in time to
    end where the replay begins. Nothing here happened in this order; the engine, the rule and both pieces of
    signal are real."""
    from sferic_watch import radio as rd
    import shutil
    out = os.path.join(os.path.expanduser(a.out), "storm")
    sd = os.path.join(out, "state")
    shutil.rmtree(sd, ignore_errors=True)
    os.makedirs(sd)
    files = [os.path.join(os.path.dirname(os.path.dirname(os.path.expanduser(CORPUS_GLOB))), f + ".cs16")
             for f in STORM_FILES]
    t_start = sidecar_t0(files[0])
    rows = load_minutes(a.state_dir)
    end = datetime.fromisoformat(a.baseline_utc.replace("Z", "+00:00")).timestamp() if a.baseline_utc else rows[-1]["t"]
    base = [r for r in rows if end - 6 * 3600 <= r["t"] < end]
    if len(base) < lv.BASE_NEED + lv.BASE_SKIP_MIN:
        print("not enough minute rows for a baseline before", iso(end))
        return 2
    shift = (t_start - 120.0) - base[-1]["t"]
    with open(os.path.join(sd, "minutes.jsonl"), "w") as f:
        for r in base:
            f.write(json.dumps({**r, "t": r["t"] + shift, "utc": iso(r["t"] + shift)}, separators=(",", ":")) + "\n")
    vals = [x for x in (lv.alert_rate(r) for r in base) if x is not None]
    print(f"baseline: {len(base)} minutes of the live record up to {iso(end)}, {len(vals)} usable, "
          f"median statistic {np.median(vals):.1f}/min")
    radio = rd.MockRadio(files=files, speed=0, t_start=t_start, settle=False)
    d = lv.Daemon(radio, lv.Store(sd), align="start", inline=True, log=lambda m: None)
    rc = d.run()
    mins = [r for r in read_jsonl(os.path.join(sd, "minutes.jsonl")) if not r.get("gap") and r.get("live") == lv.LIVE_VERSION
            and r["t"] >= t_start - 1]
    print(f"mock radio: rc {rc}, {len(mins)} minutes in {d.n_segments} segment(s), restored {d.restored_minutes} rows; "
          f"periodic minutes {sum(1 for r in mins if 'periodic' in r['untrusted_because'])}")
    for k in range(0, len(mins), 10):
        seg = mins[k:k + 10]
        v = [x for x in (lv.alert_rate(r) for r in seg) if x is not None]
        g = glm_per_min(cap_id(files[min(k // 10, len(files) - 1)] ), sidecar_t0(files[min(k // 10, len(files) - 1)]), 500.0)
        print(f"  replay minute {k:3d}-{k + len(seg) - 1:3d}: statistic median {np.median(v) if v else float('nan'):6.1f}/min"
              + (f"   GLM within 500 km {g.mean():5.1f}/min" if g is not None else ""))
    al = read_jsonl(os.path.join(sd, "alerts.jsonl"))
    print(f"alerts: {len(al)}")
    for x in al:
        print(fmt_rise(x, extra=f"   (replay minute {int((x['t'] - t_start) // 60)})") if RANK[x["to"]] > RANK[x["from"]]
              else f"  {x['from']} -> {x['to']} ({x['reason']})")
    st = json.load(open(os.path.join(sd, "state.json")))["alert"]
    print("final level:", st["name"], "| statistic", st.get("stat_per_min"), "| baseline", st.get("baseline_per_min"),
          "| hold", st.get("hold"))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("history")
    h.add_argument("--state-dir", default=os.path.expanduser(lv.STATE_DIR))
    h.add_argument("--checked", help="alerts_checked.jsonl with satellite verdicts (default: the one in the state dir)")
    c = sub.add_parser("corpus")
    c.add_argument("--workers", type=int, default=3)
    c.add_argument("--quiet", action="store_true")
    g = sub.add_parser("glm")
    g.add_argument("--state-dir", default=os.path.expanduser(lv.STATE_DIR))
    g.add_argument("--out", default=OUT)
    g.add_argument("--every-min", type=int, default=30)
    g.add_argument("--sample-min", type=float, default=1.0)
    g.add_argument("--workers", type=int, default=4)
    m = sub.add_parser("storm")
    m.add_argument("--state-dir", default=os.path.expanduser(lv.STATE_DIR))
    m.add_argument("--out", default=OUT)
    m.add_argument("--baseline-utc", help="end of the 6 h of the live record used as the quiet baseline (default: now)")
    for p in (h, c):
        p.add_argument("--out", default=OUT)
        p.add_argument("--no-step", action="store_true", help="what-if: new rule without the front-end step rule")
        p.add_argument("--no-periodic", action="store_true", help="what-if: new rule without the periodic veto")
        p.add_argument("--seg-hold-min", type=int, default=None,
                       help="what-if: minutes without a rise after a hole (the corpus default is 0: its captures "
                            "are 10 minutes long with 20-minute holes, the live rule of 30 would never let go)")
    a = ap.parse_args(argv)
    if a.cmd == "corpus" and a.seg_hold_min is None:
        a.seg_hold_min = 0
    return {"history": cmd_history, "corpus": cmd_corpus, "glm": cmd_glm, "storm": cmd_storm}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
