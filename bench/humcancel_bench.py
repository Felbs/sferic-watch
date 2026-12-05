"""Bench for the PROTOTYPE mains-locked buzz canceller (sferic_watch/humcancel.py): gate-only v2 against canceller + v2.

    nice python bench/humcancel_bench.py real   [--captures ID ...] [--t0 0 --secs 600] [--workers 3] --out DIR
    nice python bench/humcancel_bench.py inject [--sets real_snr synth] [--snr 12 18 24] --out DIR
    nice python bench/humcancel_bench.py poisson --out DIR
    nice python bench/humcancel_bench.py synth  [--trains 8] [--jitter-us 5] [--host ID] [--secs 300] --out DIR

real     banked captures end to end, both chains. Per capture: events/min, confirmed/min, two-band (v2) rate and its
         chance rate, gated_frac, comb share (chance 0.144), untrusted minutes; then the two event sets against each
         other (+-0.5 ms): common / only gate-only ("lost") / only canceller ("new"), each with its share of confirmed
         and two-band-coincident events, and the events the canceller chain keeps inside the gate-only chain's reject
         windows ("recovered").
inject   the harness's injected pulses (bench/inject.py, six 120 s pieces): chance-corrected recall of both chains,
         also split by whether the pulse falls inside a gate-only reject window of the un-injected piece or inside a
         window the canceller touches.
poisson  the harness's synthetic host with no mains: the canceller must leave it alone (false rejection 0).
synth    SYNTHETIC buzz added to a clean capture, with the clean capture's own v2 events as the truth. The buzz is a
         model (band-limited damped pulses on a wandering mains clock, several trains, amplitude and timing jitter):
         it shows what the canceller does when a third of the time is gated, NOT how today's real buzz behaves.

Nothing here touches the radio or the live state directory. Outputs are small JSON files in --out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from sferic_watch import detect as dt            # noqa: E402
from sferic_watch import humcancel as hc         # noqa: E402
from sferic_watch import humflag as hf           # noqa: E402
from sferic_watch import io as sio               # noqa: E402
from sferic_watch import pipeline as pl          # noqa: E402
from sferic_watch import report as rp            # noqa: E402

FS = 62500.0
FC = 15000.0
MATCH_S = 0.5e-3
CLEAN = ["20261019_vlf_1500Z", "20261105_vlf_1500Z", "20261103_vlf_2100Z"]


# ----------------------------------------------------------------------------- one chain on one IQ array

def analyze(x: np.ndarray, fs: float = FS) -> dict:
    """The gated v2 chain as ``report.analyze_iq`` runs it, plus the reject intervals (which that function drops)."""
    secs = len(x) / fs
    flags = hf.flag_iq(x, fs)
    p, pc = dt.band_powers(x, fs)
    hi_t = rp.hi_band_peaks(pc, fs)
    live = []
    with rp.keep_trains(live):
        ev, info = pl.run(x, fs, flags=flags, powers=(p, pc))
    del p, pc
    coinc = rp.coincident(ev["t_peak"], hi_t)
    if not live and info["n_trains"]:
        live = rp.trains_from_info([dict(tr, t_ref_s=float(k)) for k, lst in info["trains"].items() for tr in lst])
    rej = rp.reject_intervals(live, secs)
    summ = rp.rate_row(0.0, secs, ev, coinc, hi_t, flags, rej, live, secs)
    mins = [rp.rate_row(a, b, ev, coinc, hi_t, flags, rej, live, secs) for a, b in rp.minute_spans(secs)]
    summ["n_minutes"] = len(mins)
    summ["n_minutes_untrusted"] = sum(not r["trusted"] for r in mins)
    summ["rejected"] = int(info["rejected"])
    summ["escaped"] = int(info["escaped"])
    summ["train_kinds"] = info["train_kinds"]
    return {"summary": summ, "t": ev["t_start"], "conf": ev["conf"], "coinc": coinc, "peak_db": ev["peak_db"],
            "rej": rej, "secs": secs}


def near(a: np.ndarray, b: np.ndarray, tol: float = MATCH_S) -> np.ndarray:
    """Bool per element of ``a``: some element of ``b`` within tol."""
    a, b = np.asarray(a, float), np.sort(np.asarray(b, float))
    if b.size == 0:
        return np.zeros(a.size, bool)
    i = np.searchsorted(b, a)
    d = np.full(a.size, np.inf)
    m = i < b.size
    d[m] = np.abs(b[i[m]] - a[m])
    m = i > 0
    d[m] = np.minimum(d[m], np.abs(b[i[m] - 1] - a[m]))
    return d <= tol


def inside(t: np.ndarray, iv: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Bool per time: inside one of the (sorted, disjoint) intervals ``iv`` = (lo, hi)."""
    lo, hi = np.asarray(iv[0], float), np.asarray(iv[1], float)
    t = np.asarray(t, float)
    if lo.size == 0:
        return np.zeros(t.size, bool)
    j = np.searchsorted(lo, t, side="right") - 1
    return (j >= 0) & (t < hi[np.clip(j, 0, None)])


def cancel_intervals(ci: dict, fs: float = FS) -> tuple[np.ndarray, np.ndarray]:
    """Rough time intervals the canceller touched: every window of every cycle of every cancelled block."""
    lo, hi = [], []
    for b in ci["blocks"]:
        if not b.get("n_windows"):
            continue
        f = b["f_mains"]
        t0 = b["t0_s"]
        n = int(hc.BLOCK_S * f) + 2
        base = (np.ceil(t0 * f) + np.arange(n)) / f              # phase reference of the block's fold: f * t_abs
        for a, e in b["windows_ms"]:
            lo.append(base + a * 1e-3)
            hi.append(base + e * 1e-3)
    if not lo:
        return np.zeros(0), np.zeros(0)
    lo, hi = np.concatenate(lo), np.concatenate(hi)
    o = np.argsort(lo)
    return lo[o], hi[o]


def group(a: dict, m: np.ndarray) -> dict:
    n = int(m.sum())
    return {"n": n, "conf_share": round(float(a["conf"][m].mean()), 3) if n else None,
            "coinc_share": round(float(a["coinc"][m].mean()), 3) if n else None,
            "peak_db_median": round(float(np.median(a["peak_db"][m])), 1) if n else None}


def compare(g: dict, c: dict) -> dict:
    """Event sets of the gate-only chain ``g`` and the canceller chain ``c`` against each other."""
    mg, mc = near(g["t"], c["t"]), near(c["t"], g["t"])
    in_rej = inside(c["t"], g["rej"])
    return {"common": group(g, mg), "lost": group(g, ~mg), "new": group(c, ~mc),
            "recovered_in_gate_windows": group(c, in_rej), "gate_only_in_its_windows": group(g, inside(g["t"], g["rej"])),
            "new_outside_gate_windows": group(c, ~mc & ~in_rej)}


KEYS = ("rate_per_min", "conf_per_min", "v2_per_min", "v2_chance_per_min", "gated_frac", "hum_frac", "comb_share",
        "n_minutes", "n_minutes_untrusted", "rejected", "escaped")


def both(x: np.ndarray, fs: float = FS) -> dict:
    g = analyze(x, fs)
    y, ci = hc.cancel(x, fs)
    c = analyze(y, fs) if y is not x else g
    out = {"gate": {k: g["summary"][k] for k in KEYS}, "cancel": {k: c["summary"][k] for k in KEYS},
           "hc": {"blocks": ci["n_blocks"], "cancelled_blocks": ci["n_cancelled"], "cover": round(ci["cover_all"], 4),
                  "energy_drop_db": ci["energy_drop_db_median"], "cpu_s_per_min": round(ci["cpu_s"] / (len(x) / fs / 60), 2),
                  "identical_input": bool(y is x)},
           "sets": compare(g, c)}
    return out, g, c, ci


# ----------------------------------------------------------------------------- real captures

def _real_one(args):
    cid, path, t0, secs = args
    info = sio.capture_info(path)
    secs = min(secs, info["secs"] - t0)
    x = sio.read_slice(path, t0, secs)
    t = time.time()
    out, _, _, _ = both(x)
    out.update(capture=cid, t0=t0, secs=secs, wall_s=round(time.time() - t, 1))
    return out


def run_real(ids, t0, secs, workers):
    caps = {c["id"]: os.path.expanduser(c["path"]) for c in sio.load_corpus()["captures"]}
    jobs = []
    for i in ids:
        p = caps.get(i) or os.path.expanduser(i)
        if not os.path.exists(p):
            print("missing:", i, file=sys.stderr)
            continue
        jobs.append((i if i in caps else rp.capture_id(p), p, t0, secs))
    if workers <= 1:
        return [_real_one(j) for j in jobs]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(workers) as pool:
        return pool.map(_real_one, jobs, chunksize=1)


# ----------------------------------------------------------------------------- injections (harness pieces)

def run_inject(sets, snrs):
    import harness as hn
    corpus = sio.load_corpus()
    rows, base = [], {}
    for tag, cls, set_name, snr, x, y, truth, _extra in hn.build_injections(corpus, sets, snrs):
        if tag not in base:                                   # windows of the un-injected piece, both kinds
            g = analyze(x)
            _, ci = hc.cancel(x)
            base[tag] = (g["rej"], cancel_intervals(ci), g["summary"]["gated_frac"], ci["cover_all"])
        rej, cwin, gfrac, cover = base[tag]
        in_rej, in_c = inside(truth, rej), inside(truth, cwin)
        row = {"piece": tag, "cls": cls, "set": set_name, "snr": snr, "n": len(truth), "gated_frac": gfrac,
               "hc_cover": round(cover, 4), "n_in_gate_windows": int(in_rej.sum()), "n_in_cancel_windows": int(in_c.sum())}
        for name in ("v2", "v2_hc"):
            t, _, _ = hn.run_detector(name, y)
            rec, ch, corr = hn.corrected_recall(t, truth)
            row[name] = {"recall": round(rec, 4), "chance": round(ch, 4), "corr": round(corr, 4),
                         "extra_per_s": round(hn.extra_rate(t, truth, len(x) / FS), 3)}
            for label, m in (("in_gate_windows", in_rej), ("in_cancel_windows", in_c), ("outside_both", ~in_rej & ~in_c)):
                if m.sum():
                    r2, c2, k2 = hn.corrected_recall(t, truth[m])
                    row[name][label] = {"n": int(m.sum()), "recall": round(r2, 4), "chance": round(c2, 4), "corr": round(k2, 4)}
        rows.append(row)
        print(tag, cls, set_name, snr, "v2", row["v2"]["corr"], "v2_hc", row["v2_hc"]["corr"], flush=True)
    return rows


def summarize_inject(rows):
    out = {}
    for r in rows:
        k = f"{r['set']}|{r['snr']}|{r['cls']}"
        o = out.setdefault(k, {"v2": [], "v2_hc": [], "v2_in_gate": [], "v2_hc_in_gate": [], "v2_in_cancel": [],
                               "v2_hc_in_cancel": [], "v2_chance": [], "v2_hc_chance": [], "v2_extra": [], "v2_hc_extra": []})
        for d in ("v2", "v2_hc"):
            o[d].append(r[d]["corr"])
            o[d + "_chance"].append(r[d]["chance"])
            o[d + "_extra"].append(r[d]["extra_per_s"])
            if "in_gate_windows" in r[d]:
                o[d + "_in_gate"].append((r[d]["in_gate_windows"]["n"], r[d]["in_gate_windows"]["recall"]))
            if "in_cancel_windows" in r[d]:
                o[d + "_in_cancel"].append((r[d]["in_cancel_windows"]["n"], r[d]["in_cancel_windows"]["recall"]))
    res = {}
    for k, o in out.items():
        e = {}
        for name, v in o.items():
            if not v:
                e[name] = None
            elif isinstance(v[0], tuple):
                n = sum(a for a, _ in v)
                e[name] = {"n": n, "recall": round(sum(a * b for a, b in v) / n, 3)}
            else:
                e[name] = round(float(np.mean(v)), 3)
        res[k] = e
    return res


# ----------------------------------------------------------------------------- synthetic buzz on a clean capture

def synth_buzz(n: int, fs: float = FS, fc: float = FC, trains: int = 8, seed: int = 3, floor_dbfs: float = -74.5,
               snr_db=(10.0, 26.0), jitter_us: float = 5.0, amp_jitter: float = 0.05, f0: float = 59.99,
               f_walk_hz: float = 0.002, angle_walk_us: float = 10.0, n0: int = 0) -> tuple[np.ndarray, dict]:
    """SYNTHETIC buzz as baseband IQ (complex64) of ``n`` samples; not a model fitted to today's interference.

    ``trains`` sources, each firing once per mains HALF cycle (120 Hz) with alternating sign, at its own firing
    angle. A pulse is a real band-limited damped oscillation r(t) = A (t/tau) exp(1 - t/tau) sin(2 pi fp t + ph),
    fp 3-8 kHz, tau 60-200 us, plus a weaker precursor 0.2 ms earlier; baseband = r(t) exp(-j 2 pi fc t). The mains
    frequency does a random walk (``f_walk_hz`` per sqrt(s)) around ``f0``; each source's firing angle wanders
    (``angle_walk_us`` per sqrt(s)); every pulse has its own timing jitter (``jitter_us`` rms) and amplitude
    jitter. Peak levels are drawn between ``snr_db`` over ``floor_dbfs`` (the 2.5-9 kHz band floor)."""
    rng = np.random.default_rng(seed)
    secs = n / fs
    half = int(secs * 2 * 60.2) + 4
    # mains phase: half-cycle start times from a random-walk frequency
    f = f0 + np.cumsum(rng.normal(0, f_walk_hz * np.sqrt(1 / 120.0), half))
    f = np.clip(f, f0 - 0.04, f0 + 0.04)
    t_half = np.concatenate(([0.0], np.cumsum(1.0 / (2 * f))))[:half] - rng.uniform(0, 1 / 120.0)
    out = np.zeros(n, np.complex128)
    amp0 = 10 ** (floor_dbfs / 20) * np.sqrt(2.0)
    meta = []
    for k in range(trains):
        ang = rng.uniform(0, 1 / 120.0)
        snr = rng.uniform(*snr_db)
        fp, tau, ph = rng.uniform(3000, 8000), rng.uniform(60e-6, 200e-6), rng.uniform(0, 2 * np.pi)
        pre = rng.uniform(0.1, 0.3)
        A = amp0 * 10 ** (snr / 20)
        wander = np.cumsum(rng.normal(0, angle_walk_us * 1e-6 * np.sqrt(1 / 120.0), half))
        tt = t_half + ang + wander + rng.normal(0, jitter_us * 1e-6, half)
        sign = np.where(np.arange(half) % 2 == 0, 1.0, -1.0)
        amps = A * sign * (1 + rng.normal(0, amp_jitter, half))
        L = int(1.6e-3 * fs)
        for tp, a in zip(tt, amps):
            i0 = int(np.ceil((tp - 0.25e-3) * fs))
            if i0 < 0 or i0 + L >= n:
                continue
            t = (i0 + np.arange(L)) / fs
            r = np.zeros(L)
            for dly, g in ((0.0, 1.0), (-0.2e-3, pre)):
                u = t - (tp + dly)
                m = u > 0
                r[m] += g * (u[m] / tau) * np.exp(1 - u[m] / tau) * np.sin(2 * np.pi * fp * u[m] + ph)
            out[i0:i0 + L] += a * r * np.exp(-2j * np.pi * fc * ((n0 + i0 + np.arange(L)) / fs))
        meta.append({"angle_ms": round(ang * 1e3, 3), "peak_snr_db": round(snr, 1), "fp_hz": round(fp), "tau_us": round(tau * 1e6)})
    return out.astype(np.complex64), {"trains": meta, "jitter_us": jitter_us, "amp_jitter": amp_jitter,
                                      "f0": f0, "f_walk_hz": f_walk_hz, "angle_walk_us": angle_walk_us, "seed": seed}


def run_synth(host_id, t0, secs, trains, jitter_us, seed):
    caps = {c["id"]: os.path.expanduser(c["path"]) for c in sio.load_corpus()["captures"]}
    x = sio.read_slice(caps[host_id], t0, secs)
    h = analyze(x)                                           # truth: the clean host's own events
    bz, meta = synth_buzz(len(x), trains=trains, jitter_us=jitter_us, seed=seed,
                          floor_dbfs=-74.5)
    xb = x + bz
    out, g, c, ci = both(xb)
    res = {"SYNTHETIC": True, "host": host_id, "t0": t0, "secs": secs, "buzz": meta,
           "host_alone": {k: h["summary"][k] for k in KEYS}, **out}
    for name, a in (("gate", g), ("cancel", c)):
        kept = near(h["t"], a["t"])
        extra = ~near(a["t"], h["t"])
        confd = h["conf"].astype(bool)
        in_rej = inside(h["t"], g["rej"])
        res[name + "_vs_host"] = {
            "host_events": int(h["t"].size), "kept": int(kept.sum()), "kept_share": round(float(kept.mean()), 4),
            "kept_share_confirmed": round(float(kept[confd].mean()), 4) if confd.any() else None,
            "host_events_in_gate_windows": int(in_rej.sum()),
            "kept_share_in_gate_windows": round(float(kept[in_rej].mean()), 4) if in_rej.any() else None,
            "kept_share_outside": round(float(kept[~in_rej].mean()), 4) if (~in_rej).any() else None,
            "extra_events": int(extra.sum()), "extra_per_min": round(float(extra.sum() / (secs / 60)), 2),
            "extra_conf_share": round(float(a["conf"][extra].mean()), 3) if extra.any() else None}
    return res


# ----------------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["real", "inject", "poisson", "synth"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--captures", nargs="*", default=None)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--secs", type=float, default=600.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sets", nargs="*", default=["real_snr", "synth"])
    ap.add_argument("--snr", nargs="*", type=float, default=[12, 18, 24])
    ap.add_argument("--host", default="20261019_vlf_1500Z")
    ap.add_argument("--trains", type=int, default=8)
    ap.add_argument("--jitter-us", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    os.makedirs(os.path.expanduser(a.out), exist_ok=True)
    name = a.mode + (("_" + a.tag) if a.tag else "") + ".json"
    if a.mode == "real":
        ids = a.captures or [c["id"] for c in sio.load_corpus()["captures"] if c.get("golden")]
        res = run_real(ids, a.t0, a.secs, a.workers)
    elif a.mode == "inject":
        rows = run_inject(tuple(a.sets), tuple(a.snr))
        res = {"rows": rows, "summary": summarize_inject(rows)}
    elif a.mode == "poisson":
        import harness as hn
        hn.load_plugins()
        res = hn.score_poisson(["v2", "v2_hc"], rates=(5, 20, 60, 120))
    else:
        res = run_synth(a.host, a.t0, a.secs, a.trains, a.jitter_us, a.seed)
    path = os.path.join(os.path.expanduser(a.out), name)
    with open(path, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
