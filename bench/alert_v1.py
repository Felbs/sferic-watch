"""The storm-level rule of ``live-1`` (sferic_watch/live.py as of 2026-12-04), FROZEN: the reference that
``bench/alert_replay.py`` replays next to the current rule. Do not edit; it is here so that old and new can be run
over the same minute rows for as long as the comparison is wanted.

Statistic: the 16-30 kHz confirmed rate (``conf_per_min``) of trusted minutes. No periodic-train veto, no front-end
step, no segment hold. First satellite check of its rises on the real radio: 3 of 18 confirmed.
"""
from __future__ import annotations

import bisect
from collections import deque
from datetime import datetime, timezone

import numpy as np


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _r(x, nd):
    return None if x is None else round(float(x), nd)


LEVELS = ("quiet", "active", "storm", "severe")
STAT_MIN = 10                 # the level statistic: median over the last 10 minutes...
STAT_NEED = 5                 # ...of at least 5 trusted ones (else the level holds)
BASE_HOURS = 6.0              # rolling baseline: trusted minutes of the last 6 h...
BASE_SKIP_MIN = 30            # ...except the last 30 min (a storm must not raise its own baseline at once)
BASE_NEED = 60                # baseline needs this many trusted minutes (else the level stays "learning")
BAND_DAYS = 7                 # hour-band baseline: same UTC hour +-1 h on the previous 7 days...
BAND_NEED = 120               # ...used when it has this many trusted minutes
BASE_FLOOR = 10.0             # baseline never below this (confirmed strokes per minute)
FREEZE_H = 6.0                # minutes while the level is above quiet stay out of the baseline, for at most 6 h
# level k needs stat >= UP_RATIO[k] x baseline AND stat >= UP_MIN[k] (confirmed / min), for UP_HOLD minutes
UP_RATIO = (None, 3.0, 6.0, 12.0)
UP_MIN = (None, 40.0, 80.0, 200.0)
UP_HOLD = 3
DOWN_FRAC = 0.7               # level k drops when stat < DOWN_FRAC x its up condition...
DOWN_HOLD = 15                # ...for 15 committed minutes in a row
BLIND_HOLD = 15               # no statistic (too few trusted minutes) this long: step down one level
# Buzz minutes: a minute untrusted ONLY for its gated share (comb share fine, front end fine) still feeds the level when the
# gate blanked at most GATED_ALERT_MAX of it, with its confirmed count scaled to the open time, n / (1 - gated). The gate
# blanks a window around each mains pulse, independent of when sferics arrive, so the open time samples the same rate.
# Checked on 2026-11-26 (491 buzz minutes, gated 0.19-0.48): the raw rate fell with the gated share (r = -0.17 against
# the local median), the scaled one hardly (r = -0.07). It slightly over-counts: sferics that escape the gate (> 6 dB) are
# scaled up too. Above GATED_ALERT_MAX too little is left to read.
GATED_ALERT_MAX = 0.5


def alert_rate(row: dict) -> float | None:
    """The confirmed rate a minute row gives the storm level, or None when the minute must not be used (see GATED_ALERT_MAX)."""
    c = row.get("conf_per_min")
    if c is None:
        return None
    if row.get("trusted"):
        return float(c)
    g = row.get("gated_frac")
    if row.get("untrusted_because") == ["gated_frac"] and g is not None and g <= GATED_ALERT_MAX:
        return float(c) / (1.0 - float(g))
    return None


class Alert:
    """Storm level from the gated, 16-30 kHz confirmed rate of TRUSTED minutes against a rolling baseline, with
    hysteresis (constants above). Untrusted minutes (report rule: comb share > 0.25 or gated share > 0.20; this also
    covers hum: a hum-flagged minute only stays trusted when the gate cleaned it; and a dead or clipped front end,
    ``frontend_faults``) never enter the statistic or the baseline, with one exception: a minute untrusted only for a
    gated share up to GATED_ALERT_MAX enters with its rate scaled to the open time (``alert_rate``).

    The baseline is the larger of the rolling 6 h median and the same-UTC-hour-band median of earlier days (when it
    has enough minutes): night propagation lifts the distant sferic rate by itself, so a fixed baseline would call
    every sunset a storm. While the level is above quiet the minutes are kept out of the baseline (a storm must not
    become its own baseline: in the corpus replay the 11-06 04Z outbreak, GOES GLM 65-260 matched flashes/min for
    15 h, fell back to "active" after 3 h without this), but only for FREEZE_H (6 h): a lasting change of the
    background (propagation, a new antenna) is then learned.

    Only new evidence moves the level up: the UP_HOLD count advances on a trusted minute only (an untrusted minute
    re-checks the same stale trusted values; 4 trusted minutes followed by untrusted ones used to raise "severe").
    When the statistic has too few trusted minutes for BLIND_HOLD minutes in a row, the level steps down one level
    per BLIND_HOLD minutes (reason ``no_trusted_minutes``): an alert must not stand for ever on minutes nobody can
    read any more. ``restore`` rebuilds the state from earlier minute rows (the daemon replays the files on start, so
    a restart keeps the baseline, the hour bands and the level). ``feed`` returns an alert record when the level
    changes, else None."""

    def __init__(self, notifier=None):
        self.ht: list[float] = []                 # times of trusted minutes (sorted), BAND_DAYS + 1 days
        self.hv: list[float] = []                 # ...and their confirmed rates
        self.recent: deque = deque(maxlen=STAT_MIN)  # (t, conf rate or None when untrusted)
        self.level = 0
        self.since = None
        self.up_run = 0
        self.down_run = 0
        self.blind_run = 0
        self.last_t = None
        self.notifier = notifier
        self.last = {}

    @property
    def hist(self) -> list[tuple[float, float]]:
        return list(zip(self.ht, self.hv))

    def baseline(self, t: float) -> tuple[float | None, str]:
        ht, hv = self.ht, self.hv
        roll = hv[bisect.bisect_left(ht, t - BASE_HOURS * 3600):bisect.bisect_left(ht, t - BASE_SKIP_MIN * 60)]
        band = []
        for d in range(1, BAND_DAYS + 1):
            c = t - d * 86400
            band += hv[bisect.bisect_left(ht, c - 3600):bisect.bisect_left(ht, c + 3600)]
        cands = []
        if len(roll) >= BASE_NEED:
            cands.append((float(np.median(roll)), "rolling_6h"))
        if len(band) >= BAND_NEED:
            cands.append((float(np.median(band)), "hour_band"))
        if not cands:
            return None, "learning"
        v, src = max(cands)
        return max(v, BASE_FLOOR), src

    def _cond(self, k: int, stat: float, base: float, frac: float = 1.0) -> bool:
        return stat >= frac * UP_RATIO[k] * base and stat >= frac * UP_MIN[k]

    def feed(self, t: float, row: dict) -> dict | None:
        """One committed minute (``t`` its start, epoch s; ``row`` its minute record)."""
        if self.last_t is not None and t - self.last_t > STAT_MIN * 60:
            self.up_run = self.down_run = 0        # a long hole: earlier runs do not carry over it
        self.last_t = t
        v = alert_rate(row)
        ok = v is not None
        self.recent.append((t, v))
        frozen = self.level > 0 and self.since is not None and t - self.since < FREEZE_H * 3600
        if ok and not frozen:
            i = bisect.bisect_right(self.ht, t)
            self.ht.insert(i, t)
            self.hv.insert(i, v)
        cut = bisect.bisect_left(self.ht, t - (BAND_DAYS + 1) * 86400)
        if cut:
            del self.ht[:cut], self.hv[:cut]
        vals = [x for (u, x) in self.recent if x is not None and u > t - STAT_MIN * 60]
        base, src = self.baseline(t)
        stat = float(np.median(vals)) if len(vals) >= STAT_NEED else None
        status = "ok"
        if stat is None:
            status = "too_few_trusted_minutes"
        elif base is None:
            status = "learning_baseline"
        old = self.level
        reason = "rate"
        if stat is None:
            self.up_run = self.down_run = 0
            self.blind_run += 1
            if self.level > 0 and self.blind_run >= BLIND_HOLD:
                self.level -= 1
                self.blind_run = 0
                reason = "no_trusted_minutes"
        else:
            self.blind_run = 0
        if stat is not None and base is not None:
            nxt = self.level + 1
            if nxt < len(LEVELS) and self._cond(nxt, stat, base):
                if ok:                                 # only a new trusted minute is new evidence
                    self.up_run += 1
                if self.up_run >= UP_HOLD:
                    k = nxt
                    while k + 1 < len(LEVELS) and self._cond(k + 1, stat, base):
                        k += 1
                    self.level, self.up_run, self.down_run = k, 0, 0
            else:
                self.up_run = 0
            if self.level > 0 and self.level == old and not self._cond(self.level, stat, base, DOWN_FRAC):
                self.down_run += 1
                if self.down_run >= DOWN_HOLD:
                    self.level -= 1
                    self.down_run = 0
            elif self.level == old:
                self.down_run = 0
        self.last = {"level": self.level, "name": LEVELS[self.level], "stat_conf_per_min": _r(stat, 2),
                     "baseline_conf_per_min": _r(base, 2), "baseline_source": src,
                     "ratio": _r(stat / base, 2) if stat is not None and base else None,
                     "trusted_recent": len(vals), "status": status,
                     "since": self.since}
        if self.level != old:
            self.since = t
            self.last["since"] = t
            rec = {"utc": iso(t), "t": t, "from": LEVELS[old], "to": LEVELS[self.level], "reason": reason,
                   **{k: self.last[k] for k in ("stat_conf_per_min", "baseline_conf_per_min", "baseline_source",
                                                "ratio", "trusted_recent")}}
            if self.notifier is not None:
                try:
                    self.notifier(rec)
                except Exception:                      # a notifier must never take the watcher down
                    pass
            return rec
        return None

    def restore(self, rows) -> int:
        """Rebuild the state from earlier minute rows (time order; gap rows skipped) without notifying. Returns how
        many rows were fed."""
        notifier, self.notifier = self.notifier, None
        n = 0
        try:
            for r in rows:
                if r.get("gap") or r.get("t") is None:
                    continue
                self.feed(float(r["t"]), r)
                n += 1
        finally:
            self.notifier = notifier
        return n
