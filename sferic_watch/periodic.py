"""Periodic-train test for one minute of events: is the minute dominated by a machine, not by the sky?

Why
---
The mains gate only knows 100/120 Hz. On 2026-12-04 a local machine put three 7-minute plateaus of 2000-2900 events
a minute into the band: four pulses about 8 ms apart, the group repeating every 32.1 ms (not mains-locked), strong and
broadband, so they passed the 16-30 kHz confirmation and the two-band coincidence and raised "severe" twice. On
2026-11-27 several 120 Hz trains with wandering phases survived the gate at 2300-5700 events a minute. Lightning
does not keep time: a sferic has no partner exactly one period later.

The test (``train``)
--------------------
All pairs of events up to ``LAG_MAX_S`` apart go into a histogram of their time difference ("lag"), ``BIN_S`` wide.
A regular train of period P puts a narrow tooth at lag P (and at 2P, 3P ...); events that arrive at random put a
flat floor there, and sferics that cluster (several strokes of one flash, a burst from one storm) a smooth hump that
falls off over many milliseconds, with no narrow tooth. For every lag from ``P_MIN_S`` to ``P_MAX_S``:

  tooth      pairs within +-``TOOTH_HALF`` bins of the lag (0.5 ms in all)
  null       what THIS minute's own events give next to the tooth: the ``BG_Q`` th percentile of the same sum at the
             lags ``BG_GAP`` .. ``BG_REACH`` bins away (0.6-2 ms), taken on each side and averaged. It follows the
             rate (thousands of events a minute put hundreds of chance pairs in every tooth) and the clustering,
             which a fixed threshold or a plain Poisson formula would not. Two sides, so that a slope is carried
             across the tooth; a low percentile, not the mean, because the neighbouring lags of an interleaved pulse
             pattern are teeth themselves. Lags under ``LAG_MIN_S`` are not used (the detector merges impulses
             closer than 0.5 ms, nothing is there).
  share      (tooth - null) / number of events: the share of the minute's events that have a partner exactly one
             period later, beyond chance
  z          (tooth - null) / sqrt(null + 1): how far the tooth stands over the Poisson scatter of its null

The lag with the largest share is found, and the shortest lag with at least ``FUND_FRAC`` of it is reported (the
period itself rather than a multiple). ``is_periodic``: share >= ``SHARE_MIN`` AND z >= ``Z_MIN`` AND at least
``N_MIN`` events. The share is the effect size ("dominated"), z the significance (about 380 lags are searched and a
few events can line up by chance); both are needed.

Measured (2026-12-05; ``bench/alert_replay.py`` and tests/test_alert_rule.py)
-----------------------------------------------------------------------
* Null, synthetic: random times and bursts (followers 4 or 12 ms apart) at 60 to 20 000 events a minute, 200 minutes
  each: z at most 6.7, share at most 0.04 from 1000 events a minute up (at 60-200 a minute single shares reach 0.15,
  with z under 7), none flagged. An earlier version of the null read the lags under 1 ms as "nothing there" and
  called 20 000 random events a minute a 2 ms train (share 0.14, z 2300): the reason for ``LAG_MIN_S``.
* The 32.1 ms machine: share 0.42-0.54, z 100-210 on all 22 full plateau minutes of 2026-12-04, 0.25-0.30 on the
  three edge minutes that hold 20-30 s of it; its 6 ms tail lies in those. One onset minute with a few seconds of it
  (share 0.09) is not flagged.
* 120 Hz that passed the gate is NOT a group apart: over the live record the share at 8.3 / 16.7 ms runs without a
  break from 0.02 to 0.25 (4000 of 12 800 minutes stand 8 sigma over their null at some lag, nearly all of them
  there). The veto takes the top of it: 156 minutes, most on 2026-11-26/27. What keeps the rest out of the storm
  level is the level's statistic (their two-band coincidence is 0-1 %), not this test.
* Bench corpus through the live chain, 1500 minutes: 1 flagged (69 events, 8.55 ms, a hum capture). The storm
  night 2026-11-06, 112 minutes with 200-550 events: share median 0.04, at most 0.12, z at most 12.5.
* A single synthetic train among random events is flagged from about a fifth of the minute's events up (share is
  about 0.9 x that fraction when 9 pulses in 10 are detected), at every period tried from 2.1 to 39.9 ms.

What it cannot see: a train slower than 25 per second (period over 40 ms), a train that is under ``SHARE_MIN`` of a
busy minute's events, and anything irregular (arcing). A real storm during a flagged minute is not counted either:
the minute is dropped whole.
"""
from __future__ import annotations

import numpy as np

BIN_S = 1e-4              # lag histogram bin
LAG_MAX_S = 0.0425        # longest lag kept (the longest period plus the null's reach)
LAG_MIN_S = 0.001         # lags under this are not used for the null (the detector merges impulses under 0.5 ms apart)
P_MIN_S = 0.002           # shortest and...
P_MAX_S = 0.040           # ...longest period looked for
TOOTH_HALF = 2            # tooth = 2 * TOOTH_HALF + 1 bins (+-0.25 ms round the lag)
BG_GAP = 6                # the null is taken from lags this many bins away...
BG_REACH = 20             # ...to this many, on each side
BG_Q = 25.0               # percentile of each side's tooth sums; the null is the mean of the two sides
BG_SIDE_NEED = 5          # a side with fewer usable lags than this is left out (the other side stands alone)
FUND_FRAC = 0.7           # the period reported is the shortest lag whose excess is this share of the largest one
SHARE_MIN = 0.15          # a minute is "periodic" when this share of its events has a partner one period later...
Z_MIN = 8.0               # ...and the tooth stands this many sigma over its null...
N_MIN = 60                # ...and it has at least this many events (one a second; below that the level is quiet anyway)

_K = int(round(LAG_MAX_S / BIN_S))
_LO, _HI = int(round(P_MIN_S / BIN_S)), int(round(P_MAX_S / BIN_S))
_OFFS = np.arange(BG_GAP, BG_REACH + 1)
_FIRST = int(round(LAG_MIN_S / BIN_S)) + TOOTH_HALF          # first and last lag bin whose tooth sum is whole
_LAST = _K - 1 - TOOTH_HALF


def _side(sign: int):
    """Index table (lag bin, neighbour) of one side and how many of its neighbours are usable per lag. An unusable
    neighbour (under LAG_MIN_S or past the histogram) is replaced by a usable one of the same side, so the percentile
    is taken over usable lags only."""
    idx = np.arange(_K)[:, None] + sign * _OFFS[None, :]
    ok = (idx >= _FIRST) & (idx <= _LAST)
    n_ok = ok.sum(axis=1)
    fill = np.where(ok, idx, -1).max(axis=1) if sign < 0 else np.where(ok, idx, _K * 2).min(axis=1)
    return np.where(ok, idx, np.clip(fill, _FIRST, _LAST)[:, None]), n_ok


_IDX_LO, _N_LO = _side(-1)
_IDX_HI, _N_HI = _side(+1)


def lag_hist(t) -> np.ndarray:
    """Histogram (``BIN_S`` bins up to ``LAG_MAX_S``) of t[j] - t[i] over all pairs i < j of the sorted times ``t`` (s)."""
    t = np.asarray(t, float)
    n = t.size
    if n < 2:
        return np.zeros(_K, np.int64)
    cnt = np.searchsorted(t, t + LAG_MAX_S, side="left") - np.arange(n) - 1
    np.maximum(cnt, 0, out=cnt)
    tot = int(cnt.sum())
    if tot == 0:
        return np.zeros(_K, np.int64)
    src = np.repeat(np.arange(n), cnt)
    off = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt) + 1
    d = t[src + off] - t[src]
    return np.bincount(np.minimum((d / BIN_S).astype(np.int64), _K - 1), minlength=_K)


def null_level(c: np.ndarray) -> np.ndarray:
    """The null of every lag from the tooth sums ``c``: the mean of the BG_Q th percentiles of its two sides (one
    side alone where the other has too few usable lags). Two sides, so that a smooth slope (clustered sferics: more
    pairs at short lags) is interpolated across the tooth and not read as one."""
    lo = np.percentile(c[_IDX_LO], BG_Q, axis=1)
    hi = np.percentile(c[_IDX_HI], BG_Q, axis=1)
    use_lo, use_hi = _N_LO >= BG_SIDE_NEED, _N_HI >= BG_SIDE_NEED
    return np.where(use_lo & use_hi, 0.5 * (lo + hi), np.where(use_lo, lo, hi))


def train(t) -> dict | None:
    """The strongest regular train in one minute's event times ``t`` (s, any origin; sorted here): ``period_ms``,
    ``share``, ``z``, ``n`` (module doc). None with fewer than 2 events."""
    t = np.sort(np.asarray(t, float))
    n = int(t.size)
    if n < 2:
        return None
    t = t - t[0]                                   # keep the float resolution whatever the origin (epoch seconds)
    c = np.convolve(lag_hist(t).astype(float), np.ones(2 * TOOTH_HALF + 1), "same")
    bg = null_level(c)
    ex = (c - bg)[_LO:_HI + 1]
    i = int(np.argmax(ex))
    if ex[i] > 0:                                  # the fundamental, not a multiple: the first tooth nearly as high
        j = int(np.flatnonzero(ex >= FUND_FRAC * ex[i])[0])
        i = j + int(np.argmax(ex[j:j + 2 * TOOTH_HALF + 2]))
    i += _LO
    e = float(c[i] - bg[i])
    return {"period_ms": round((i + 0.5) * BIN_S * 1e3, 2), "share": round(e / n, 4),
            "z": round(e / float(np.sqrt(bg[i] + 1.0)), 1), "n": n}


def is_periodic(res: dict | None) -> bool:
    """The veto: is the minute dominated by a regular train (``train`` result)?"""
    return bool(res is not None and res["n"] >= N_MIN and res["share"] >= SHARE_MIN and res["z"] >= Z_MIN)
