"""Mains-locked buzz canceller: PROTOTYPE, not wired into the engine (``pipeline.run`` and the live chain do not call it).

Why it exists
-------------
The v2 engine deals with 120 Hz mains buzz in two steps: the front end's line excision (1 s frames, bins over 8x the
local floor) takes out the part of the pulse train that repeats exactly, and the mains gate then blanks +-0.2 ms
around every pulse train that is left. Each train costs 4.8 % of the time; with seven or eight trains at once
(every minute since 2026-11-26) a third of every minute is gated. This module tries to SUBTRACT the pulses from the
IQ before the front end, so the gate has nothing left to blank.

What it does (``cancel``), in 10 s blocks on absolute sample indices
-------------------------------------------------------------------
1. Shift to true frequency (x * exp(+j 2 pi 15 kHz n / fs), exact period 25 samples). There a pulse that arrives a
   little later is the same waveform delayed, with no extra carrier phase, so pulses of one train can be compared
   sample by sample. Only the detection band is worked on (|f| 2.2-9.3 kHz, both mirror sides, as the front end
   uses them); everything else in the IQ passes untouched.
2. Mains clock: the clipped 2.5-9 kHz envelope power is folded on the 60 Hz cycle for a range of mains frequencies;
   the sharpest fold gives f. Each 1 s of the block is folded again and slid against the block profile, which gives
   the slow drift inside the block. Result: the sample at which every mains cycle starts.
3. Windows: the 80th percentile over cycles of the envelope power at each position of the cycle, against its own
   median over the cycle. Positions more than ``THR_DB`` above it (in runs, with a guard) are where pulses sit in most
   cycles. A sferic is in one cycle, not in most, so it opens no window.
4. Per window, in groups of 6 cycles: the pulse SUBSPACE (at most 3 singular vectors that stand over the noise) is
   learned from the 18 cycles before and the 18 after the group, never from the group itself, and without rows
   that carry far more energy than their neighbours. Each cycle's samples are projected on it and the projection is
   subtracted. Leaving the group out is the sferic guard: a sferic cannot teach the subspace that is used on itself.
   Rank 2-3 rather than one template because the measured pulses (11-06 05Z) are rank 2: a very stable shape
   (amplitude 0.93-1.06) plus a slowly wandering delay; one median template with a gain left the residual 3-5 dB
   higher.

Measured (bench/humcancel_bench.py, 2026-12-04; 300 s of each capture, banked corpus only)
---------------------------------------------------------------------------------------
* Synthetic sky with no mains (harness ``poisson``): output identical to v2 at 5-120 pulses/s, false rejection 0.
* Injected pulses (harness pieces): corrected recall, v2 -> v2_hc: clean 0.66 -> 0.66 (12 dB), 1.00 -> 1.00 (18 dB);
  steady hum 0.72 -> 0.77, 0.97 -> 0.97; intermittent 0.77 -> 0.75, 0.94 -> 0.97. Pulses that fall inside a gate
  window: 0.44 -> 0.56 and 0.50 -> 0.75 (steady hum, 16 pulses), 0.20 -> 0.40 and 0.47 -> 0.80 (intermittent, 15).
* Buzzy captures, gated_frac v2 -> v2_hc: 11-06 05Z 0.145 -> 0.042, 11-05 03:30Z 0.182 -> 0.045, 11-04 01Z
  0.096 -> 0.048. BUT the comb share rises on the same captures (0.14 -> 0.20, 0.24 -> 0.30, 0.19 -> 0.31) and
  the events that appear inside the former gate windows are confirmed in the 16-30 kHz band far less often than the
  common ones (0-25 % against 86 %): part of what is "recovered" is buzz residue, not sferics.
* "Clean" captures are not left alone: windows open on 11-39 % of the cycle (a weak mains-locked component is
  there) and 10-30 % of the weak, mostly unconfirmed events change; confirmed and two-band rates move by < 5 %.
VERDICT: does not meet the bar (near-identical events on clean material; no rise of the false rate on buzzy
material). Not for the live engine as it stands. No banked capture has buzz as heavy as today's (gated 0.33-0.38
around the clock; the corpus tops out near 0.25), so the case it was built for is untested on real air.

What can go wrong, by construction
----------------------------------
* A sferic that overlaps a pulse loses its projection on the pulse subspace: up to 3 of the roughly L/4 independent
  values a window of L samples holds.
* Pulses that do not repeat in shape (arcing) are not predicted by their neighbours and stay; the gate still
  runs afterwards and blanks them as before. After the subtraction the gate sees weaker, less regular trains and
  finds fewer of them: that is where the extra comb share comes from.

Registered for the bench as ``v2_hc`` (canceller, then the unchanged v2 chain) with the ungated twin ``v2_hc_nogate``.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.fft as sfft

import sferic_watch as sw

FS = 62500.0
FC = 15000.0
BLOCK_S = 10.0            # processing block (one mains-frequency fit, one set of windows)
PAD_S = 0.6               # context read on each side of a block (filter run-in and template neighbours)
F_NOM = 60.0
F_SPAN = 0.08             # mains search half-span, Hz
F_STEP = 0.001            # coarse step, Hz (then refined 10x)
F_TRACK = 0.012           # half-span around the previous block's f once locked
DET_BAND = (2500.0, 9000.0)
BAND_MARGIN = 300.0       # the cancelled band reaches this far past the detection band edges, Hz
ENV_SMOOTH = 8            # envelope power smoothing, samples
ENV_DEC = 4               # decimation of the envelope for the frequency search
CLIP_X = 30.0             # envelope power clipped at this many medians (a huge sferic must not steer the fold)
PCT = 80.0                # percentile over cycles for the window profile
THR_DB = 2.0              # window threshold over the profile's median
MIN_RUN = 4               # shortest run of over-threshold positions, samples
GUARD = 10                # guard added on each side of a window, samples (taper)
K_CYCLES = 18             # the pulse subspace of a group is learned from this many cycles before and after it
GROUP = 6                 # cycles projected with one learned subspace (0.1 s)
R_MAX = 3                 # most singular vectors kept per window
SV_MARGIN = 1.15          # a singular value must exceed the largest noise one by this factor (see _cancel_window)
OVERSAMPLE = FS / (2 * (DET_BAND[1] - DET_BAND[0] + 2 * BAND_MARGIN + 400.0))   # samples per independent noise value
OUTLIER_X = 2.5           # learning rows with more than this many times the median energy are left out
MAX_COVER = 0.9           # windows covering more of the cycle than this: the block is left alone
MIN_CONTRAST_DB = 3.0     # peak of the profile over its median needed before any window is opened


def _rot(n0: int, n: int, sign: int, fs: float, fc: float) -> np.ndarray:
    """exp(sign * j 2 pi fc k / fs) for k = n0 .. n0+n-1 (phase reduced exactly: 15 kHz / 62.5 kS/s = 6/25)."""
    k = np.arange(n0, n0 + n, dtype=np.int64)
    if abs(fc / fs * 25 - round(fc / fs * 25)) < 1e-9:
        tab = np.exp(sign * 2j * np.pi * np.arange(25) * round(fc / fs * 25) / 25.0).astype(np.complex64)
        return tab[k % 25]
    return np.exp(sign * 2j * np.pi * ((k * fc / fs) % 1.0)).astype(np.complex64)


def _band(vh: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(u, env): ``vh`` limited to the detection band on BOTH mirror sides (|f| in 2.5-9 kHz with 400 Hz raised-cosine
    skirts; the front end's real detection band is made of both sides), and the smoothed power of its positive side."""
    n = len(vh)
    nf = sfft.next_fast_len(n)
    Z = sfft.fft(vh, nf)
    f = sfft.fftfreq(nf, 1.0 / fs)
    af = np.abs(f)
    lo, hi, w = DET_BAND[0] - BAND_MARGIN, DET_BAND[1] + BAND_MARGIN, 400.0
    m = np.zeros(nf)
    m[(af >= lo) & (af <= hi)] = 1.0
    e = (af > lo - w) & (af < lo)
    m[e] = 0.5 * (1 + np.cos(np.pi * (lo - af[e]) / w))
    e = (af > hi) & (af < hi + w)
    m[e] = 0.5 * (1 + np.cos(np.pi * (af[e] - hi) / w))
    Z *= m
    u = sfft.ifft(Z)[:n]
    Z[f < 0] = 0.0
    up = sfft.ifft(Z)[:n]
    p = up.real ** 2 + up.imag ** 2
    c = np.cumsum(np.concatenate(([0.0], p)))
    k = ENV_SMOOTH
    out = np.empty(n)
    out[k // 2:n - k + k // 2 + 1] = (c[k:] - c[:-k]) / k
    out[:k // 2] = out[k // 2]
    out[n - k + k // 2 + 1:] = out[n - k + k // 2]
    return u, out


def _fold(p: np.ndarray, t: np.ndarray, f: float, nb: int) -> np.ndarray:
    ph = ((t * f) % 1.0 * nb).astype(np.int64)
    s = np.bincount(ph, weights=p, minlength=nb)[:nb]
    c = np.bincount(ph, minlength=nb)[:nb]
    return s / np.maximum(c, 1)


def _best_f(pd: np.ndarray, td: np.ndarray, f_lo: float, f_hi: float, step: float, nb: int) -> tuple[float, float]:
    """Mains frequency whose fold of ``pd`` is sharpest (variance of the profile over its squared mean)."""
    best = (-1.0, F_NOM)
    for f in np.arange(f_lo, f_hi + step / 2, step):
        pr = _fold(pd, td, f, nb)
        s = float(pr.var() / (pr.mean() ** 2 + 1e-60))
        if s > best[0]:
            best = (s, float(f))
    return best[1], best[0]


def _xcorr_shift(a: np.ndarray, b: np.ndarray, max_shift: int) -> tuple[float, float]:
    """Circular shift (bins, sub-bin) of profile ``a`` against ``b`` and the normalised peak of the correlation."""
    A = sfft.rfft(a - a.mean())
    B = sfft.rfft(b - b.mean())
    cc = sfft.irfft(A * np.conj(B), len(a))
    den = np.sqrt(((a - a.mean()) ** 2).sum() * ((b - b.mean()) ** 2).sum()) + 1e-60
    lags = np.r_[0:max_shift + 1, -max_shift:0]
    v = cc[lags]
    j = int(np.argmax(v))
    k = int(lags[j])
    y0, y1, y2 = cc[(k - 1) % len(a)], cc[k % len(a)], cc[(k + 1) % len(a)]
    d = y0 - 2 * y1 + y2
    frac = 0.5 * (y0 - y2) / d if d < 0 else 0.0
    return k + float(np.clip(frac, -0.5, 0.5)), float(y1 / den)


def _cycle_starts(env: np.ndarray, fs: float, t_abs0: float, f_prev: float | None) -> tuple[np.ndarray, float, float]:
    """Sample index (float, relative to env[0]) at which each mains cycle starts, the block's f and fold sharpness.

    ``t_abs0`` is the absolute time of env[0] in s, so the cycle phase is continuous from block to block."""
    n = len(env)
    med = float(np.median(env)) + 1e-60
    pc = np.minimum(env, CLIP_X * med)
    pd = pc[:n // ENV_DEC * ENV_DEC].reshape(-1, ENV_DEC).mean(1)
    td = t_abs0 + (np.arange(len(pd)) * ENV_DEC + (ENV_DEC - 1) / 2) / fs
    nb = 260
    if f_prev is None:
        f, _ = _best_f(pd, td, F_NOM - F_SPAN, F_NOM + F_SPAN, F_STEP, nb)
    else:
        f, _ = _best_f(pd, td, f_prev - F_TRACK, f_prev + F_TRACK, F_STEP, nb)
    f, sharp = _best_f(pd, td, f - F_STEP, f + F_STEP, F_STEP / 10, nb)
    prof = _fold(pd, td, f, nb)
    # drift inside the block: each 1 s against the block profile
    sub = int(round(fs / ENV_DEC))
    centres, shifts = [], []
    for a in range(0, len(pd) - sub // 2, sub):
        seg, ts = pd[a:a + sub], td[a:a + sub]
        if len(seg) < sub // 2:
            break
        sh, pk = _xcorr_shift(_fold(seg, ts, f, nb), prof, nb // 16)
        centres.append(float(ts.mean()))
        shifts.append(sh if pk > 0.3 else np.nan)
    centres, shifts = np.array(centres), np.array(shifts)
    ok = np.isfinite(shifts)
    if ok.sum() >= 2:
        shifts = np.interp(centres, centres[ok], shifts[ok])
        drift = lambda t: np.interp(t, centres, shifts) / nb          # cycles  # noqa: E731
    else:
        drift = lambda t: np.zeros_like(np.asarray(t, float))          # noqa: E731
    # phase(t) = f t - drift(t); cycle c starts where phase = c
    t_end = t_abs0 + n / fs
    c0 = int(np.ceil(f * t_abs0 - float(drift(t_abs0)) + 1e-9))
    c1 = int(np.floor(f * t_end - float(drift(t_end))))
    c = np.arange(c0, c1 + 1, dtype=np.float64)
    tc = c / f
    for _ in range(3):
        tc = (c + drift(tc)) / f
    return (tc - t_abs0) * fs, f, sharp


def _windows(E: np.ndarray, thr_db: float, min_contrast_db: float) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Window list [(b0, b1)) on the cycle (guard included, merged, no wrap) from the cycles x positions matrix."""
    prof = np.percentile(E, PCT, axis=0)
    k = np.ones(3) / 3
    prof = np.convolve(np.r_[prof[-1], prof, prof[0]], k, "valid")
    base = float(np.median(prof)) + 1e-60
    db = 10 * np.log10(prof / base + 1e-30)
    L = len(prof)
    if db.max() < min_contrast_db:
        return [], db
    over = db > thr_db
    runs = []
    i = 0
    while i < L:
        if over[i]:
            j = i
            while j < L and over[j]:
                j += 1
            if j - i >= MIN_RUN:
                runs.append((max(0, i - GUARD), min(L, j + GUARD)))
            i = j
        else:
            i += 1
    merged = []
    for a, b in runs:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged, db


def _taper(L: int, g: int) -> np.ndarray:
    w = np.ones(L)
    r = 0.5 * (1 - np.cos(np.pi * (np.arange(g) + 0.5) / g))
    w[:g] = r
    w[L - g:] = r[::-1]
    return w


def _cancel_window(S: np.ndarray, noise: float, k_cycles: int = K_CYCLES, group: int = GROUP, r_max: int = R_MAX,
                   sv_margin: float = SV_MARGIN) -> tuple[np.ndarray, np.ndarray]:
    """Estimate of the mains-locked part of every row of ``S`` (cycles x samples, complex): (estimate, rank used).

    For each group of ``group`` consecutive cycles the pulse SUBSPACE is learned from the ``k_cycles`` cycles before
    and after the group (never from the group itself): the leading right singular vectors of those rows whose
    singular value stands over the largest one that band-limited noise of power ``noise`` per sample would give,
    sqrt(noise) (sqrt(L) + sqrt(rows x OVERSAMPLE)), at most ``r_max``. Rows much
    more energetic than their neighbours (a sferic on the pulse) are left out of the learning set. The estimate is
    the projection of each row on that subspace."""
    C, L = S.shape
    est = np.zeros_like(S)
    rank = np.zeros(C, np.int16)
    en = (S.real ** 2 + S.imag ** 2).sum(1)
    for c0 in range(0, C, group):
        c1 = min(C, c0 + group)
        rows = np.r_[max(0, c0 - k_cycles):c0, c1:min(C, c1 + k_cycles)]
        if len(rows) < k_cycles:
            continue
        e = en[rows]
        rows = rows[e <= OUTLIER_X * np.median(e)]
        M = S[rows]
        try:
            _, sv, Vh = np.linalg.svd(M, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        lim = sv_margin * np.sqrt(noise) * (np.sqrt(L) + np.sqrt(len(rows) * OVERSAMPLE))
        r = int(min(r_max, np.count_nonzero(sv > lim)))
        if r == 0:
            continue
        V = Vh[:r]
        est[c0:c1] = (S[c0:c1] @ V.conj().T) @ V
        rank[c0:c1] = r
    return est, rank


def cancel_block(v: np.ndarray, core0: int, core_len: int, t_abs0: float, fs: float = FS, f_prev: float | None = None,
                 thr_db: float = THR_DB, k_cycles: int = K_CYCLES, group: int = GROUP, r_max: int = R_MAX,
                 sv_margin: float = SV_MARGIN, min_contrast_db: float = MIN_CONTRAST_DB) -> tuple[np.ndarray | None, dict]:
    """One block. ``v``: true-frequency IQ with its padding; the core is v[core0:core0+core_len]; ``t_abs0`` the
    absolute time of v[0]. Returns (estimate over the core or None when nothing is cancelled, info)."""
    vh, env = _band(v.astype(np.complex128), fs)
    starts, f, sharp = _cycle_starts(env, fs, t_abs0, f_prev)
    T = int(round(fs / f))
    i0 = np.round(starts).astype(np.int64)
    i0 = i0[(i0 >= 0) & (i0 + T + 1 <= len(vh))]
    info = {"f_mains": round(f, 4), "sharp": round(float(sharp), 4), "n_windows": 0, "cover": 0.0}
    if len(i0) < 4 * k_cycles:
        info["skipped"] = "short"
        return None, info
    idx = i0[:, None] + np.arange(T)[None, :]
    wins, db = _windows(env[idx], thr_db, min_contrast_db)
    info["profile_peak_db"] = round(float(db.max()), 2)
    cover = sum(b - a for a, b in wins) / T
    info["cover"] = round(cover, 4)
    if not wins or cover > MAX_COVER:
        info["skipped"] = "no_buzz" if not wins else "cover"
        info["cover"] = 0.0
        return None, info
    P = vh[idx]
    noise = float(np.median(np.median(P.real ** 2 + P.imag ** 2, axis=0))) / np.log(2.0)   # per-sample noise power
    del P
    est = np.zeros(len(vh), np.complex128)
    e_in = e_out = 0.0
    ranks = []
    for a, b in wins:
        ii = i0[:, None] + np.arange(a, b)[None, :]
        S = vh[ii]
        R, rk = _cancel_window(S, noise, k_cycles, group, r_max, sv_margin)
        R *= _taper(b - a, GUARD // 2)[None, :]
        est[ii] += R
        e_in += float((np.abs(S) ** 2).sum())
        e_out += float((np.abs(S - R) ** 2).sum())
        ranks.append(round(float(rk.mean()), 2))
    info["n_windows"] = len(wins)
    info["windows_ms"] = [[round(a / fs * 1e3, 3), round(b / fs * 1e3, 3)] for a, b in wins]
    info["rank_mean"] = ranks
    info["energy_drop_db"] = round(float(10 * np.log10(e_in / (e_out + 1e-60))), 2)
    return est[core0:core0 + core_len], info


def cancel(x: np.ndarray, fs: float = FS, n0: int = 0, fc: float = FC, block_s: float = BLOCK_S, **kw) -> tuple[np.ndarray, dict]:
    """Subtract the mains-locked pulse trains from baseband IQ ``x`` (complex64, centred ``fc``). ``n0`` is the
    absolute sample index of x[0]. Returns (y, info); y is x itself (same object) when no block had any buzz."""
    c0 = time.process_time()
    x = np.asarray(x, np.complex64)
    n = len(x)
    B = int(round(block_s * fs))
    P = int(round(PAD_S * fs))
    y = None
    blocks = []
    f_prev = None
    for a in range(0, n, B):
        b = min(n, a + B)
        lo, hi = max(0, a - P), min(n, b + P)
        if hi - lo < int(1.5 * fs):
            blocks.append({"t0_s": a / fs, "skipped": "short"})
            continue
        v = x[lo:hi] * _rot(n0 + lo, hi - lo, +1, fs, fc)
        est, info = cancel_block(v, a - lo, b - a, (n0 + lo) / fs, fs, f_prev, **kw)
        info["t0_s"] = a / fs
        blocks.append(info)
        if est is not None:
            f_prev = info["f_mains"]
            if y is None:
                y = x.copy()
            y[a:b] -= (est * _rot(n0 + a, b - a, -1, fs, fc)).astype(np.complex64)
    done = [bk for bk in blocks if bk.get("n_windows")]
    out = {"blocks": blocks, "n_blocks": len(blocks), "n_cancelled": len(done),
           "cover_mean": float(np.mean([bk["cover"] for bk in done])) if done else 0.0,
           "cover_all": float(sum(bk["cover"] for bk in done) / max(1, len(blocks))),
           "energy_drop_db_median": float(np.median([bk["energy_drop_db"] for bk in done])) if done else None,
           "cpu_s": time.process_time() - c0}
    return (x if y is None else y), out


def _run(x, fs, gate):
    from sferic_watch import pipeline as pl
    y, ci = cancel(x, fs)
    ev, info = pl.run(y, fs, gate=gate)
    info.pop("trains", None)
    info["hc_cover"] = round(ci["cover_all"], 4)
    info["hc_blocks"] = ci["n_cancelled"]
    info["hc_cpu_s"] = round(ci["cpu_s"], 2)
    return ev["t_start"], ev["peak_db"], info


@sw.register("v2_hc", ungated="v2_hc_nogate", note="PROTOTYPE: mains-locked buzz canceller in front of the unchanged v2 chain")
def v2_hc(x, fs=FS):
    """Bench entry: canceller, then the gated v2 chain."""
    return _run(x, fs, True)


@sw.register("v2_hc_nogate", note="PROTOTYPE: buzz canceller in front of v2 with the mains gate off")
def v2_hc_nogate(x, fs=FS):
    """Bench entry: canceller, then the v2 chain with gate=False."""
    return _run(x, fs, False)
