"""snips.py: short pieces of the raw signal around a sample of the detected events, kept for later study.

The watcher keeps numbers about each event (time, strength, width, flags), not its shape. To teach a program to tell a
sferic from a machine's pulse or a mains spike, the shapes are needed. This module keeps them cheaply: for each
committed minute, up to PER_MIN events are chosen (a fixed number from each of three kinds, see ``choose``), and for
each one LEN complex samples around its peak are cut from the raw stream and appended to a day file.

Files, in ``<state dir>/snips/``:

    snips-YYYYMMDD.bin   fixed-size records (``DTYPE``), appended; a torn last record is ignored by ``load``
    snips.json           what the records mean (sample rate, centre frequency, PRE, POST, the fields)

A record's ``t`` is the event's ``t`` in events.jsonl (its start, UTC seconds), so the two files join on it;
``t_peak`` is the time of the sample at index PRE of ``iq``. ``iq`` is the receiver's int16 stream as it arrived,
interleaved I, Q: nothing filtered, nothing gated, the DC not removed.

About 45 MB a day at 30 a minute; days older than ``keep_days`` are deleted, and nothing is written while the disk is
below the watcher's free-space floor.
"""
from __future__ import annotations

import bisect
import json
import os
from collections import deque
from datetime import datetime, timedelta, timezone

import numpy as np

PRE = 64                      # samples before the peak (1.02 ms at 62.5 kHz)
POST = 192                    # samples from the peak on (3.07 ms)
LEN = PRE + POST
PER_KIND = 10                 # events kept per minute from each kind
PER_MIN = 3 * PER_KIND
KEEP_DAYS = 21
VERSION = 1

# kind of an event, from the evidence the chain has that it is broadband (first match). The hum flag is no use here:
# it marks a whole 10 s block, and with a steady mains buzz every block carries it.
KIND_COINC, KIND_CONF, KIND_PLAIN = 0, 1, 2
KINDS = {KIND_COINC: "a 16-30 kHz peak at the same instant", KIND_CONF: "16-30 kHz energy over its floor, no peak",
         KIND_PLAIN: "seen in the low band only"}

F_CONF, F_COINC, F_HUM = 1, 2, 4

DTYPE = np.dtype([("t", "<f8"), ("t_peak", "<f8"), ("peak_db", "<f4"), ("conf_db", "<f4"), ("width_us", "<f4"),
                  ("floor_dbfs", "<f4"), ("flags", "u1"), ("kind", "u1"), ("n_kind", "<u2"), ("iq", "<i2", (2 * LEN,))])


def kinds(coinc, conf) -> np.ndarray:
    coinc, conf = np.asarray(coinc, bool), np.asarray(conf, bool)
    return np.where(coinc, KIND_COINC, np.where(conf, KIND_CONF, KIND_PLAIN)).astype(np.uint8)


def choose(coinc, conf, seed: int, per_kind: int = PER_KIND) -> np.ndarray:
    """Indices of the events to keep for one minute, ascending: ``per_kind`` at random from each kind, and the
    places a kind leaves empty filled at random from the events not yet chosen. The draw depends only on the flags
    and ``seed`` (the minute's number in its segment), so the same signal always keeps the same events."""
    k = kinds(coinc, conf)
    n = len(k)
    if n <= 3 * per_kind:
        return np.arange(n)
    rng = np.random.default_rng(int(seed))
    picked = []
    for kind in (KIND_COINC, KIND_CONF, KIND_PLAIN):
        idx = np.nonzero(k == kind)[0]
        picked.append(idx if len(idx) <= per_kind else rng.choice(idx, per_kind, replace=False))
    got = np.concatenate(picked)
    room = 3 * per_kind - len(got)
    if room > 0:
        rest = np.setdiff1d(np.arange(n), got)
        got = np.concatenate([got, rng.choice(rest, min(room, len(rest)), replace=False)])
    return np.sort(got)


class RawKeep:
    """The last stretch of the raw stream, held as the pieces it arrived in (no copying), for cutting snippets at
    commit time. ``add`` the pieces in order; ``drop_before`` forgets whole pieces that end at or before a sample."""

    def __init__(self):
        self.starts: deque[int] = deque()
        self.parts: deque[np.ndarray] = deque()
        self.end = 0

    def add(self, start: int, iq: np.ndarray) -> None:
        if iq.size:
            self.starts.append(int(start))
            self.parts.append(iq)
            self.end = int(start) + iq.size // 2

    def drop_before(self, sample: int) -> None:
        while self.parts and self.starts[0] + self.parts[0].size // 2 <= sample:
            self.starts.popleft()
            self.parts.popleft()

    @property
    def samples(self) -> int:
        return sum(p.size // 2 for p in self.parts)

    def cut(self, a: int, b: int) -> np.ndarray | None:
        """Samples [a, b) as int16 interleaved (a copy), or None when not all of them are held."""
        if not self.parts or a < self.starts[0] or b > self.end or b <= a:
            return None
        starts = list(self.starts)
        i = bisect.bisect_right(starts, a) - 1
        out = np.empty(2 * (b - a), np.int16)
        pos = a
        while pos < b:
            s0, part = starts[i], self.parts[i]
            take = min(b, s0 + part.size // 2) - pos
            out[2 * (pos - a):2 * (pos - a + take)] = part[2 * (pos - s0):2 * (pos - s0 + take)]
            pos += take
            i += 1
        return out


def cut_minute(keep: RawKeep, events: dict, fs: float, seed: int) -> dict:
    """The chain's part: choose this minute's events and cut their snippets. ``events`` is the chain's event dict
    (times in seconds from the segment's first sample). Returns {"idx": indices into the events, "iq": int16
    array (n, 2*LEN), "n_kind": events of each chosen one's kind in the minute}; events whose window is not fully
    held (the first and last instants of a segment) are left out."""
    idx = choose(events["coinc_hi"], events["conf"], seed)
    k = kinds(events["coinc_hi"], events["conf"])
    count = np.bincount(k, minlength=3)
    rows, used = [], []
    for i in idx:
        c = int(round(float(events["t_peak"][i]) * fs))
        s = keep.cut(c - PRE, c + POST)
        if s is not None:
            rows.append(s)
            used.append(i)
    used = np.asarray(used, np.int64)
    return {"fs": float(fs), "idx": used, "iq": np.stack(rows) if rows else np.zeros((0, 2 * LEN), np.int16),
            "n_kind": count[k[used]].astype(np.uint16) if len(used) else np.zeros(0, np.uint16)}


def records(snips: dict, events: dict, t_events, epoch) -> np.ndarray:
    """The daemon's part: snippets of one minute as DTYPE records. ``t_events`` are the times the daemon wrote to
    events.jsonl for this minute's events (taken as given, so ``t`` joins exactly); ``epoch(sample)`` maps a sample
    number of the segment to UTC seconds."""
    idx = snips["idx"]
    out = np.zeros(len(idx), DTYPE)
    if not len(idx):
        return out
    fs = snips["fs"]
    out["t"] = [t_events[i] for i in idx]
    out["t_peak"] = [round(epoch(round(float(events["t_peak"][i]) * fs)), 6) for i in idx]
    out["peak_db"] = events["peak_db"][idx]
    out["conf_db"] = events["conf_db"][idx]
    out["width_us"] = np.asarray(events["width_s"])[idx] * 1e6
    out["floor_dbfs"] = events["floor_dbfs"][idx]
    conf, coinc, hum = (np.asarray(events[k], bool)[idx] for k in ("conf", "coinc_hi", "hum"))
    out["flags"] = conf * F_CONF + coinc * F_COINC + hum * F_HUM
    out["kind"] = kinds(coinc, conf)
    out["n_kind"] = snips["n_kind"]
    out["iq"] = snips["iq"]
    return out


class SnipStore:
    """Day files of snippet records in ``<state dir>/snips``; failures are counted, never raised (the watcher's
    numbers matter more than these)."""

    def __init__(self, state_dir: str, fs: float, fc: float, keep_days: int = KEEP_DAYS):
        self.dir = os.path.join(os.path.expanduser(state_dir), "snips")
        self.fs, self.fc, self.keep_days = float(fs), float(fc), int(keep_days)
        self.saved = 0
        self.errors = 0
        self.last_error = None
        self._day = None
        self._meta_done = False

    def _meta(self) -> None:
        os.makedirs(self.dir, exist_ok=True)
        doc = {"schema": f"sferic-watch/snips/{VERSION}", "fs_hz": self.fs, "fc_hz": self.fc, "pre": PRE,
               "post": POST, "record_bytes": DTYPE.itemsize, "per_minute": PER_MIN, "per_kind": PER_KIND,
               "fields": {"t": "the event's t in events.jsonl (its start), UTC s",
                          "t_peak": "UTC s of the sample at index pre of iq",
                          "peak_db": "as in events.jsonl", "conf_db": "as in events.jsonl",
                          "width_us": "as in events.jsonl", "floor_dbfs": "as in events.jsonl",
                          "flags": "1 conf, 2 coinc_hi, 4 hum",
                          "kind": {str(k): v for k, v in KINDS.items()},
                          "n_kind": "events of this kind in the minute (the snippet stands for n_kind / kept of it)",
                          "iq": "int16 interleaved I, Q as received: pre + post complex samples"},
               "dtype": DTYPE.descr}
        tmp = os.path.join(self.dir, f"snips.json.tmp{os.getpid()}")
        with open(tmp, "w") as f:
            json.dump(doc, f, indent=1)
        os.replace(tmp, os.path.join(self.dir, "snips.json"))
        self._meta_done = True

    def write(self, recs: np.ndarray, t: float) -> bool:
        """Append one minute's records to the day file of ``t`` (UTC). Returns whether they were written."""
        if not len(recs):
            return True
        try:
            if not self._meta_done:
                self._meta()
            day = datetime.fromtimestamp(t, timezone.utc).strftime("%Y%m%d")
            path = os.path.join(self.dir, f"snips-{day}.bin")
            size0 = os.path.getsize(path) if os.path.exists(path) else 0
            cut = size0 - size0 % DTYPE.itemsize              # a torn last record: write over it
            try:
                with open(path, "r+b" if size0 else "wb") as f:
                    f.seek(cut)
                    f.write(recs.tobytes())
                    f.truncate()
            except OSError:
                try:
                    os.truncate(path, cut)
                except OSError:
                    pass
                raise
            self.saved += len(recs)
            if day != self._day:
                self._day = day
                self.prune(t)
            return True
        except OSError as e:
            self.errors += 1
            self.last_error = str(e)
            return False

    def prune(self, t: float) -> None:
        cut = (datetime.fromtimestamp(t, timezone.utc) - timedelta(days=self.keep_days)).strftime("%Y%m%d")
        days = sorted(f[6:14] for f in os.listdir(self.dir) if f.startswith("snips-") and f.endswith(".bin")
                      and f[6:14].isdigit())
        today = datetime.fromtimestamp(t, timezone.utc).strftime("%Y%m%d")
        old = [d for d in days if d != today]
        if old and old[-1] < cut:                             # every earlier day would go: a host clock far ahead
            return                                            # (or a long time switched off); deleting cannot be undone
        for d in days:
            if d < cut:
                try:
                    os.remove(os.path.join(self.dir, f"snips-{d}.bin"))
                except OSError:
                    pass


def load(path: str) -> np.ndarray:
    """The records of a day file (a torn last record is left out). ``iq_complex(recs)`` gives the samples."""
    n = os.path.getsize(path) // DTYPE.itemsize
    return np.fromfile(path, DTYPE, count=n)


def iq_complex(recs: np.ndarray) -> np.ndarray:
    """(n, LEN) complex64, full scale 1."""
    x = recs["iq"].astype(np.float32) / 32768.0
    return (x[:, 0::2] + 1j * x[:, 1::2]).astype(np.complex64)
