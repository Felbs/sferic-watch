# sferic-watch ⚡📡

**Single-station storm sensing by radio — lightning is the transmitter you
don't own.**

**Project site:** [felbs.software](https://felbs.software) · **Contact:** [E@felbs.software](mailto:E@felbs.software)

Born 2026-08-02, mid-thunderstorm, from the
[Software-TV-Tuner](https://github.com/Felbs/Software-TV-Tuner) lineage
(TV Tuna → [Radio Tuna](https://github.com/Felbs/gr-radiotuna) →
[wxTuna](https://github.com/Felbs/wxTuna) →
[aeroTuna](https://github.com/Felbs/aeroTuna) →
[dlayer-diary](https://github.com/Felbs/dlayer-diary) → sferic-watch, formerly stormTuna).
Every lightning stroke fires a broadband VLF impulse into the
Earth-ionosphere waveguide. One SDR and one antenna hear it. The hard part
is not hearing lightning — it is not mistaking the house wiring for it.

## What engine v2 does today

Engine v2 (the `sferic_watch` package) works on **banked captures**: 600 s
int16 IQ files at 62.5 kS/s centred on 15 kHz. Per capture it gives:

1. **A sferic count you can trust or not** — impulse detector over a
   floor-tracking front end, then a mains gate that finds 100/120 Hz buzz
   trains and removes them. Rate per minute, plus how much of the time was
   gated and a residual 120 Hz comb share against its chance level (0.144).
2. **A hum flag** — per 10 s block, is the band buzzing? Minutes with too
   much buzz or too much gated time are marked *untrusted*, not counted.
3. **Receiver health** — NAA-line clock/LO check and dropout tests.
4. **A session report** — `<id>.session.json` + `<id>.events.csv` per
   capture, and a one-row-per-capture census.

```bash
python -m sferic_watch analyze ~/path/vlf_HHMMZ.cs16 --out OUTDIR
python -m sferic_watch census ~/path/to/vlf_folders --out census.csv --workers 2
# installed: pip install .   then   sferic-watch --help
```

### The scoreboard (bench/, 2026-11-13)

Chance-corrected recall within ±2 ms of pulses injected into six 120 s
pieces of real air (1 clean, 3 steady hum, 2 intermittent). `july` is the
old July rule, `onair_bp` is OnAir's detector behind our band-pass.

| detector | native recall | clean | steady hum | hum at 12/18/24/30 dB (real pulses) |
|---|---|---|---|---|
| july | 0.45 | 0.71 | 0.23 | 0.09 / 0.39 / 0.39 / 0.38 |
| onair_bp | 0.71 | 0.75 | 0.62 | 0.54 / 0.83 / 0.82 / 0.82 |
| **v2** | **0.77** | **0.79** | **0.75** | **0.72 / 0.96 / 1.00 / 1.00** |

Residual 120 Hz comb share on the 9 hum captures (median): july 0.998,
onair_bp 0.242, v2 0.165 (one capture, 11-06 02:30Z, still over 0.25).

False mains rejection on synthetic skies with **no mains at all**: v2 0 %
at every rate from 2 to 200 per s (6 seeds each). OnAir's rule throws away
about 15 % at 60 per s.

CPU: v2 costs 1.2 s per minute of signal (detector alone 0.48; july 0.33,
OnAir 0.22). Target was 0.3: fine for banked files, still heavy for a live loop.

### The buzz problem, honestly

Most nights here the band is full of 120 Hz buzz from local wiring (the
2026-11-14 night capture is buzz from end to end: the July rule reads
4589 "strikes"/min, comb share 0.998). v2 gates it down to ~76/min with a
comb share of 0.17, and 52/min of that are confirmed in two bands at once.
But:

- a weak 60 Hz source with a broad (~2 ms) phase spread is now flagged but
  not removed (comb share 0.35–0.52 on 11-03 18–19:30Z and 11-05 13–14:30Z);
  removing it would cost about 12 % of real strokes;
- the "clean" evening of 11-03 21Z still loses 16 % between detector and
  gate, most likely to that weak source (removed events are 13 % confirmed
  against 52 % for kept ones), but that is not proven;
- the indoor antenna (port B) hears almost no sferics; use the outdoor ones.

Every "better" above is injection recall or detectors agreeing with each
other. The next section is the first check against an outside truth.

### Checked against satellite lightning (GOES GLM)

**How.** The GOES-East and GOES-West Geostationary Lightning Mappers (GLM)
see lightning flashes from space. Their L2 files are public on NOAA's
buckets, 20 s each. `bench/glm_fetch.py` downloads the files for the time
window of each of the 151 banked captures (by time only, nothing else is
sent) and decodes them. The decoding was checked against each file's own
time metadata. `bench/glm_truth.py` then runs the detectors on the same
captures and asks two questions:

- **precision**: what share of a detector's events have a GLM flash at the
  same moment?
- **recall**: what share of GLM flashes did the detector catch, by distance?

Chance is measured, not assumed. The same counts are redone with the GLM
times shifted by 5-60 s, and only the excess over that counts. The
uncertainty comes from resampling blocks of 8 consecutive captures, because
one storm fills many captures in a row. The scored numbers below are
"chance-corrected" in that sense.

**The clock.** VLF and GLM line up sharply (z ≈ 1200) once two things are
removed:

- the travel time through the waveguide: 3.75 ± 0.13 ms per 1000 km, which
  is an effective 0.89 c for our 2.5-9 kHz threshold crossing;
- a fixed +26 ms offset in our recorder. The sidecar time is stamped after
  the settle reads, so sample 0 is about 26 ms older than its stamp. It
  varies by ±1.5 ms from capture to capture (p5-p95 17-33 ms).

GLM times are at the flash, not at the satellite. That was tested two ways:
the same flash seen by both satellites has the same time, and the residual
does not move with the flash-to-satellite light time. The match window is
±8.5 ms.

**Precision** (share of events that are real lightning within 4000 km, 95 %
block interval). This is a lower bound: GLM misses some flashes and does not
see the whole sky.

| detector | precision | real lightning sferics per minute | recall 0-500 km | recall 500-1000 km | 50 % range |
|---|---|---|---|---|---|
| july | 0.003 (0.001-0.006) | 9.7 (of 3281 events/min) | 0.82* | 0.49* | — |
| onair_bp | 0.33 (0.24-0.39) | 30.0 | 0.83 | 0.48 | 681 km |
| v2_detect (no mains gate) | 0.24 (0.17-0.29) | 39.2 | 0.85 | 0.51 | 733 km |
| **v2** | **0.49 (0.38-0.57)** | **33.6** | **0.87** | **0.52** | **738 km** |
| **v2 + 16-30 kHz confirmation** | **0.63 (0.55-0.69)** | **29.4** | **0.87** | **0.51** | **717 km** |

\* july fires 3281 times a minute on buzz, so its recall is mostly the
chance correction. Its precision is the honest number.

- v2 minus onair_bp precision: +0.16 (0.07-0.26). v2 catches more real
  sferics per minute (+3.6/min, 0.1-8.0) and fewer false ones.
- v2 minus v2_detect precision: +0.25 (0.15-0.34). The mains gate removes
  buzz, not lightning.
- Recall within 1000 km: v2 beats onair_bp by +0.045 (0.016-0.091). Beyond
  1000 km the detectors cannot be told apart.

**Range curve** (v2, share of GLM flashes caught, group rule):

| distance | recall | 95 % block interval |
|---|---|---|
| 0-500 km | 0.87 | 0.74-0.92 (one storm, see below) |
| 500-1000 km | 0.52 | 0.34-0.71 |
| 1000-2000 km | 0.10 | 0.06-0.14 |
| 2000-3000 km | 0.08 | 0.05-0.12 |
| 3000-4000 km | 0.02 | 0.01-0.04 |
| over 4000 km | 0.001 | — |

Recall falls to 50 % at about 740 km (560-1030) and to 10 % at about 1570 km
(1430-2440). Bigger flashes are heard farther: at 1000-2000 km the most
energetic third is caught 15 % of the time and the weakest third 4 %.
Peak level falls about 11-13 dB per tenfold distance.

**What this proves**

- Most of what v2 counts is real lightning. At least half of its events
  (63 % with confirmation) line up with a GLM flash within ±8.5 ms. That
  share is a floor.
- v2 is better than OnAir's rule on real lightning, not only on injected
  pulses. The difference is clear for precision and small but real for
  near-range recall.
- The station hears nearby storms well (most flashes within 500 km), about
  half the flashes at 500-1000 km, and only the big ones beyond that.

**What it does not prove**

- The 0-500 km number is one storm. 99 % of the near flashes are from
  2026-11-06. Resampled by whole days, its interval goes below 0.
- The other ~half of v2's events are not shown to be false. GLM misses
  flashes (especially weak or low ones) and only sees part of the far sky.
  Some of the "unmatched" events are surely lightning.
- No range or bearing per stroke. The distances come from GLM, not from the
  radio.
- Day to day it moves a lot. v2 precision by day runs from 0.11 (11-05) to
  0.59 (11-06). It is higher at night (0.62) than by day (0.42).

**Caveats**

- 151 captures over 7 days, mostly autumn evenings and nights.
- The chance level depends on how far the shifts go. A 20 s block shuffle
  lowers v2 precision by about 0.008. Shifts under 1 s lower it to 0.44,
  because real flashes cluster within a second.
- The ±8.5 ms window and the waveguide speed were fitted on the same data.
  The per-capture clock lags are cross-fitted (half the capture fits the
  lag for the other half).
- GOES-East and GOES-West overlap. Some flashes are counted twice at
  1000-4000 km (about 5-9 %), which does not move the headline numbers.

**Privacy.** Distances need the station position. It is read only from a
private file outside this repo
(`~/.local/share/sferic-watch/station.json`, rounded to about 1 km), only
inside the code, and is never printed, sent anywhere or committed. The
per-flash GLM files with distances stay in the same private folder. The
repo and the results hold only aggregates: counts, rates, lags and
distance bins of 250 km or wider, no bearings.

See [bench/README.md](bench/README.md#checked-against-satellite-lightning-goes-glm)
for how to run it.

### Not built yet

- **Network truth** — GLM is done (above); no comparison with a ground
  lightning network yet, which would give stroke-level timing.
- **Range / tweeks** — there is an audit (`tweek_audit.py`) of the old
  tweek-height method, and its verdict is that the random-window null does
  not hold up (daytime "textbook tweeks" pass 5.8x the null). **No per-stroke
  range is delivered.**
- **Lightning-jump warnings** and **Early-VLF event hunting** — not in the
  engine. Ideas, not features.
- **Bearing** — one antenna gives no direction; that needs a crossed loop.

## The live watcher

`python -m sferic_watch live` is a daemon that keeps running: radio in, strokes,
minute rates and a storm level out. Code: `sferic_watch/radio.py` (radio
sources) and `sferic_watch/live.py` (chain, files, alert, lock).

**In plain words.** It listens to the VLF band all the time, runs the same
engine v2 as the batch tools, and every minute writes down how many
lightning clicks it heard and whether that minute can be trusted (mains
buzz, a dead or overloaded front end and radio dropouts make a minute
untrusted). From the trusted minutes it keeps a storm level: quiet, active,
storm or severe. Each stroke is written about 1-2 minutes after it
happened. After a start or a dropout the first minute takes about 11 minutes
to appear. Where it lost data, it writes a gap row instead of leaving a
silent hole. It uses about 6 % of one CPU core and up to 1.7 GB of memory
for about a second each minute. It has run on the real radio (SDRplay
RSPdx) as a systemd user service since 2026-11-15; what that showed is
under *On the real radio* below. The measured tables in this section are
still the ones from recorded captures on a fake ("mock") radio.

| question | answer |
|---|---|
| how do I run it | `python -m sferic_watch live --radio soapy --antenna 'Antenna C'` (below) |
| where does it write | `~/.local/state/sferic-watch/`: `state.json`, `minutes.jsonl`, `events.jsonl`, `alerts.jsonl` |
| what does an alert mean | "much more two-band lightning than usual for this hour" (a relative level, not a distance) |
| how often is it wrong | the first rule (`live-1`) was wrong most of the time on the real radio: the satellite confirmed 3 of its 18 rises. The rule since 2026-12-05 (`live-2`) gives no rise over the same 8.9 days and none over the 25 h corpus. It has not yet been seen to rise on a real storm on the air (see *The storm level against the satellite*) |
| how do I stop it | Ctrl-C, or `kill <pid>` of the daemon (the `pid` in `state.json`) |

```bash
# the real radio (owns the SDR; refuses to start while dlayer_run.py runs or the lock is held,
# and closes the radio and exits 3 if dlayer_run.py is started later)
python -m sferic_watch live --radio soapy --antenna 'Antenna C'
# replay captures as if they were the radio (no hardware): real time, N x, or --speed 0 unpaced
python -m sferic_watch live --radio mock --mock-files ~/path/vlf_0200Z.cs16 --speed 10 --duration 600 \
    --state-dir /tmp/sw-test [--mock-faults '[{"kind": "overflow", "at_s": 300, "n": 3}]']
python tools/storm_panel.py --live          # the panel on the watcher's files
```

A unit file is in `systemd/sferic-watch.service` (nothing in this repo
installs it; the comments in it say how). A `systemctl --user stop` flushes
the minutes still waiting in the window before the process ends (a few
seconds). After any stop or restart the first new minute takes about 11
minutes to appear (warm-up), and the time in between gets a gap row.

**Radio.** The recipe every corpus capture was made with: SDRplay RSPdx via
SoapySDR, 62.5 kS/s, centre 15 kHz, Antenna C (`--antenna`), AGC off,
IFGR 40, RFGR 0, bias-T and notches off, CS16, a 1 s settle read thrown
away. A reader thread fills a 120 s ring buffer; overflows, timeouts, short
reads, read errors and ring drops are counted, and the device is reopened
with backoff (1 s ... 60 s) when it fails; after a stream that delivered
for 60 s the backoff starts again at 1 s. When a stream brings no samples
for 60 s the watcher first writes out what it holds, then asks the driver
to reopen, and gives up (exit 1, so systemd starts a fresh process 30 s
later) after 3 such requests without a sample. It also gives up when one
driver call does not return: 120 s for a read or a close, 900 s for an
open (an open at boot has taken 254 s). The reason is in `state.json`
(`exit_reason: radio_wedged: ...`). Each block is stamped from the
host clock with the recorder's measured +26 ms stamp lag removed (GOES GLM
pooled lag +25.9 ms, see below), and the host-vs-sample clock is checked on
every read, over windows of at least 10 s. A change over 20 ms that is
still there one window later is taken as real: up to 0.5 s the time line
is moved by it and the segment goes on, more than that (a real host clock
step: systemd-timesyncd only steps for over 0.4 s) starts a new segment. A
change that is gone one window later was the reader running late and is
ignored. The
anchor after a gap comes from one read and is late by that read's jitter;
it is refined on the next 16-read lag minimum (simulated at 10 ms mean
jitter: median error 8.3 -> 0.1 ms, worst 41 -> 3 ms). The watcher looks
for `dlayer_run.py` every 10 s (also `python3 -X dev -u dlayer_run.py`)
and yields the radio to it. `SFERIC_WATCH_NO_SDR=1` makes the soapy radio
refuse to open (tests and the stress bench set it).

**Chain.** Per minute, the expensive local parts are computed once (front
end powers with 2 s of context each side, frames on absolute positions, the
hum flag's 10 s blocks with their edges, health); the gate and detector
are then rerun on a rolling window of cached minutes (8 back, 1 ahead: as
long as a banked capture, so the "whole" fold sees as much as offline),
and only the oldest finished minute is written. When two commits in a row
have the same window (the first ten minutes of a segment, and its last),
the gate run is reused, not repeated. **Delay: a stroke is
written 61-121 s after it happened** (1 minute look-ahead + 2 s guard +
about 1-2 s of CPU). **Warm-up:** after a start or a gap the window keeps
its full 10 minutes, so the first minutes wait until 10 minutes are in
(minute 0 is written about 11 min after it began) and a segment of up to
10 minutes is gated exactly as the batch engine gates a banked capture.
Without it (`--no-warmup`) the first minutes after every gap were gated on
2-9 minutes, missed the slow "whole" buzz trains, kept 13-80 % more events
than batch on hum captures and turned 94 batch-untrusted minutes trusted in
the corpus soak. `--lookahead-min 0 --no-warmup` gives 2-62 s.

**Outputs** (default `~/.local/state/sferic-watch`): `events.jsonl` (one line
per stroke that passed the gate: time, peak dB, 16-30 kHz confirmation,
hum block), `minutes.jsonl` (gated rate, confirmed rate, two-band rate,
hum_frac, gated share, comb share, the strongest periodic pulse train
(`periodic_ms`, `periodic_share`, `periodic_z`), trusted and why not
(`untrusted_because`: `comb_share`, `gated_frac`, `periodic`,
`frontend_dead` / `frontend_floor_high` / `frontend_clipping`), health:
floor, NAA level, 0 Hz
tone, clipping, radio faults in that minute, clock drift; plus explicit
gap rows `{"gap": true, t, t_end, missing_min, reason}` where no minute
was written: radio loss, a chain error or the watcher not running), `alerts.jsonl`
(one row per level change: `from`, `to`, `reason`, `statistic`,
`stat_per_min`, `baseline_per_min`, `baseline_source`, `ratio`),
and `state.json` (heartbeat every 5 s, written atomically; its `alert`
block also says why the level cannot rise at the moment: `hold`
`new_segment` or `frontend_step`, with the step's time and size). Rows
carry `"live": "live-2"`; rows of the first rule (`live-1`, up to
2026-12-05) have no `periodic_*` fields, and its alert rows have
`stat_conf_per_min` / `baseline_conf_per_min` instead. Every field is in
`sferic_watch/schema.json` (`$defs`: `live_minute`, `live_alert`,
`live_alert_state`). Files rotate
at UTC midnight into `archive/` (kept 30 days); optional raw recording
(`--raw`) stops when the disk has under 5 GB free. A write that fails (disk
full) loses those records and nothing else: the watcher keeps running, the
next write starts on a fresh line, and `state.json` counts it under `disk`
(`write_errors`, `state_write_errors`, `torn_lines_cut`, `prune_warning`).
While the disk is full `state.json` itself cannot be written, so its
heartbeat looks old until there is room again.

**Storm level** (`live-2`, since 2026-12-05). quiet / active / storm /
severe from the *two-band* rate above chance: gated events that have a
separate impulse in the 16-30 kHz band within 0.5 ms (`v2_per_min`), less
what two unrelated pulse trains of those sizes would give
(`v2_chance_per_min`). The level is the 10-minute median of that against a
baseline (larger of the last 6 h and the same UTC hour band on earlier
days, never under 8/min), with hysteresis: up after 3 minutes over 3x / 6x
/ 12x the baseline and over 30 / 60 / 150 per minute, down after 15 minutes
under 70 % of that. What counts and what does not:

- A minute counts when it is trusted, or untrusted only because the mains
  gate blanked up to half of it (its count is then scaled to the open
  time). Minutes with a comb share over 0.25 never count, nor do minutes
  whose front end is dead (floor under -120 dBFS), swamped (floor over
  -40 dBFS) or clipping (over 0.01 % of samples at full scale).
- **Periodic trains.** A minute whose events keep time is a machine, not
  the sky: it is marked untrusted (`periodic`) and never counts.
  `sferic_watch/periodic.py` looks at the time differences between all
  pairs of events up to 43 ms apart. A regular train of any period from 2
  to 40 ms puts a narrow tooth there; the test asks what share of the
  minute's events has a partner exactly one period later (within 0.25 ms),
  beyond what the same minute's histogram holds just beside that tooth.
  That null follows the rate and the clustering of real sferics (random
  events and bursts of strokes a few ms apart, at 1000 to 20 000 a minute,
  give a share under 0.04 and under 7 sigma; the test fires at 0.15 and
  8 sigma, with at least 60 events).
- **Front-end step.** The 24 kHz transmitter NAA is the one steady signal
  of known strength in the band. When its level over 3 minutes stands 6 dB
  or more over where it was in the 30 minutes before (their 75th
  percentile, so the sunrise and sunset fades of that path, which dip and
  come back, do not count), the receiver is no longer the one the baseline
  was learned on. The baseline is dropped and learned again from the
  minutes after the step, which takes at least 90 minutes; until then the
  level cannot rise (`hold: frontend_step`), and a level above quiet steps
  down (`reason: no_baseline`).
- **New segment.** No rise in the first 10 minutes after a hole in the
  minute rows (`hold: new_segment`): the 10-minute median must lie inside
  the segment.
- Only a new usable minute moves the level up, and when fewer than 5 of the
  last 10 minutes are usable for 15 minutes the level steps down one step
  per 15 minutes (`reason: no_trusted_minutes`) instead of holding for ever.

On start the level, its baselines and the last front-end step are rebuilt
from the minute files of the last 8 days (rows written by `live-1` hold
everything the new rule needs, so the baseline is there at once). Alert
minutes stay out of the baseline for up to 6 h. A notifier hook exists
(`--notify-cmd`); nothing goes to the network by default. Why the rule
changed, and what it does on the recorded history, is under *The storm
level against the satellite* below.

### Measured (mock radio on real captures, 2026-11-15, after the repair round)

| | result |
|---|---|
| stream vs batch, all 150 corpus captures in time order (each its own segment, warm-up on) | 126 captures identical; 149 of 150 within 2 % in total; 99.6 % of minutes within 2 %; 99.2 % of batch events found within 1 ms; 1 trust flip in 1496 minutes. The one outlier (11-06 11:30Z, -28 %) lost 88 s of samples to ring drops when the box was overloaded during the run |
| the same, before warm-up (first-minutes window of 2-9 min) | hum captures **not** within 2 %: +13 % to +80 % per capture (pooled +3.3 %, which hid it), dense hum too (10-20 09:30Z, about 117 per min, +23 %), and 94 minutes batch calls untrusted came out trusted. An earlier version of this README said only sparse-hum captures (5-18 per min) differed; that was wrong |
| CPU per minute of signal | 3.0-3.4 s (worker + main): every minute is now gated on a full 10-min window. That is about 6 % of one core at real time |
| memory | worker about 0.2 GB between minutes and 1.6 GB peak for about 1 s per minute (the 10-min gate window); the daemon process holds 0.1-0.24 GB, most of it the bounded ring and queue buffers |

Steady state cannot be checked against batch with the corpus: no capture is
longer than 10 minutes. Live, minute c is gated on minutes c-8 ... c+1. A
buzz train that starts in the minutes after c+1 is invisible to it, while
batch saw the whole file. Between gaps the live window is as long as the
batch one, but it is placed differently.

Alert replay over the corpus (150 captures, 25 h of signal, 4 nights, the
live daemon itself): the level left quiet at 11-06 04:07Z (active) and
04:37Z (storm). GOES GLM matched lightning rose from 2-4 to 65-260 per
minute exactly then, so both were real. No rise without a GLM surge in
25 h, i.e. an observed false-alert rate of 0 per day (with so few hours, an
upper bound of about 3 per day). The level stepped down to active at 06:35Z
because the hum-gated 06:30Z capture left too few trusted minutes to read;
it now says so instead of holding a level it cannot see. Not caught: 10-20
08-11Z had 50-90 GLM-matched per minute all night long, so its own baseline
was already high. The level is relative: it says "much more than usual",
not "lightning nearby".

That replay was the first rule (`live-1`). Read again on 2026-12-05 it is
weaker than it looked: NAA rose 13 dB between the 03:30Z and 04:00Z
captures (-76 to -63 dBFS), the antenna feed's jump from its weak to its
strong state, and the counts rose with it. The satellite did show the storm
beginning (flashes within 500 km: under 0.3 a minute until 02:30Z, 2-4 from
03:00Z to 04:00Z, 6-8 by 05:00Z), but the jump in the count at 04:07Z was
mostly the feed: the 44-70 two-band events a minute of 04:00-05:00Z are what
a quiet evening gives in the strong state (11-03 21:00Z: 63 a minute with
0.1 GLM flashes a minute within 1000 km). Under `live-2` the same
corpus gives no rise at all, see below.

### Stress test (`bench/stress_live.py`, mock radio only, 2026-11-15, repair round)

| | target | measured | |
|---|---|---|---|
| soak A: all 150 captures, time order, 15x | no crash | 25 h of signal in 100 min, rc 0, 1497 minutes, 101 458 events, 0 chain errors, 0 bad lines, heartbeat never older than 5.5 s. 84 ring drops (88 s of one capture) while the test suite ran on the same box: at 15x the chain now needs 0.74 core, so there is little headroom left | pass (drops caused by the test setup) |
| soak A, alone: 40 captures (6.7 h), 10x | RSS growth < 20 MB | daemon 108 -> 111 MB (+3). Chain worker: no ratchet any more; its per-10-min floor moves between 104 and 209 MB with no trend (25 h run: first hour 173, last 177 MB). Before: steps from 254 to 463 MB. 0 ring drops; lag behind the input 17 -> 22 s of wall time (max 27 s). 400 of 400 minutes and every event equal to batch | pass |
| CPU | report | 2.7-3.0 s per signal minute; 0.05 s of that in the daemon process | |
| faults C: overflow bursts, device gone 5 and 60 s, timeouts, short reads, dropped and duplicated samples, host clock +-2 s and +-1 h, disk blocked 30 s at 10x and at 1x, disk low, ENOSPC, SIGTERM, SIGKILL + restart (with a torn line and a NUL block), second instance, dlayer_run running at start or started later, a dead and a clipped front end, worker SIGKILLed 4 times, daemon SIGKILLed 6 times, everything mixed | no crash, gaps honest, no fake events | all rc 0, 3 or 1 as intended. Every hole in `minutes.jsonl` has its gap row (mixed: 9 of 9, reasons overflows, timeouts, read errors, clock steps, ring drops, not written). Near segment edges there are fewer events than without the fault, never more. The worker's death ends the daemon in 1 s (rc 1); a SIGKILLed daemon leaves no worker. A later dlayer_run makes the watcher yield in 4 s (rc 3). Dead or clipped minutes are untrusted | pass |
| alerts D vs GOES GLM (25 h soak) | list, check | rises at 11-06 04:07Z (active) and 04:37Z (storm), both with 5-7 GLM flashes/min within 1000 km; 0 false rises (95 % bound 2.9 per day). New: storm -> active at 06:35Z, after 15 minutes with too few trusted minutes (the 06:30Z capture is gated), where the old run held "storm" until 16:36Z | pass |

Fixed in this round:
- a SIGKILLed daemon could leave its chain worker blocked for ever in a
  half-read pipe message;
- a dead worker could hang the daemon (in `_send`, or at exit joining the
  queue thread), and the exit then aborted with a core dump;
- dead, swamped or clipped input counted as trusted quiet sky;
- the storm level rose on stale re-checks and never decayed without
  trusted minutes; it is now restored on restart;
- a NUL block inside a `.jsonl` file survived a restart;
- the anchor after a gap was late by one read's jitter;
- `clock_drift_ppm` decayed after a re-anchor;
- `python3 -X dev -u dlayer_run.py` went unseen, and so did a dlayer_run
  started after the watcher;
- the live raw sidecars were replayed 26 ms late;
- a looping mock on an empty file spun for ever;
- the worker's memory floor ratcheted up;
- gaps had no rows;
- cold gate windows after every gap.

Known, not fixed:
- **The event set depends on the phase of the 1 s frames.** Batch on the same capture
  started at a whole second keeps 99.5 % of its events. Started at any other
  sample offset, only about a third of the events fall within 1 ms, at the
  same count. The live default `--align utc` keeps every segment on whole UTC
  seconds; the mock's `align=start` does not. Minute rates move by a median
  5-13 % after a phase change.
- Warm-up costs delay after every start or gap (minute 0 is written about
  11 minutes after it began). If the real radio overflowed every few
  minutes, every minute would wait for its segment's end.
- After a host clock step the minute times follow the host clock; +-1 h
  leaves a hole of an hour and one step back in time.
- A `--radio mock` run takes no lock, so it can write into a running watcher's state dir.
- Segment numbers restart at 0 after a restart.
- A clock change of up to 0.5 s is absorbed without a new segment. The
  watcher cannot tell samples the driver lost or repeated without an error
  code from a reader that stays late: both are "the stream moved against
  both clocks". So after such a change there may be up to half a second
  missing or doubled somewhere in the last 20-70 s of that segment (an
  event in a doubled piece is there twice); the minute row counts it in
  `health.clock_steps`. From then on the segment's 1 s frames and minute
  rows sit off the whole UTC second by the change (see the first item)
  until the next segment starts. A change inside the first 10 s after a
  start or gap is not seen at all.
- When the driver is asked to close a stream that has died, the SDRplay
  library can abort the whole process (`ReleaseDevice() failed`, 4 times on
  the real radio, see below). Nothing in Python can catch that. systemd
  restarts the watcher 30 s later; the minutes it held are written before
  the close is tried, but each time costs a new warm-up.
- The archive guard below only refuses to delete *everything*. If the host
  clock stays more than 30 days ahead over a UTC midnight, the day rotated
  under the wrong date makes the older days look stale and they are pruned.
  Raw recordings (`--raw`, kept 2 days) have no such guard.
- A mock file that is deleted while the mock replays it is still retried
  for ever (a file missing at the start now fails, see below).

The open items the independent verifier found after the repair round, and
what became of them (checked again 2026-12-04; every one has a test in
`tests/test_live_faults.py`, on the mock radio or a scripted fake driver,
none of them on the real driver):
- **systemd stop loses the backlog** — fixed twice over: the chain worker
  ignores SIGTERM, so a signal to the whole group no longer kills it before
  the daemon has drained it, and the unit has `KillMode=mixed`. A test
  sends SIGTERM to the whole process group and counts the minutes.
- **The reopen wait never resets** — it resets to 1 s after a stream that
  delivered for 60 s; errors that come faster still climb to 60 s.
- **A read that never returns is never recovered** — the daemon now notes
  which driver call the reader is inside and for how long, and past the
  limit (above) it flushes the backlog, writes `state.json` and exits 1.
  If the reader is still inside the driver at the end, the process leaves
  with a hard exit so that nothing can hold it. Also fixed here: the time
  an open or a reopen backoff took used to count as "no samples", so the
  watchdog asked for a second reopen the moment a slow stream came up.
- **A part-written line during a run** — a failed append is cut back at
  once; if that fails too (a full disk can refuse it), the next append
  cuts the torn piece off first, or failing that starts with a newline so
  the piece stays a bad line of its own. A failed `state.json` write no
  longer leaves its temp file, failures are counted in `state.json`, and
  temp files older than 10 minutes are removed at the next start.
- **A kill during rotation duplicates rows** — the join onto an existing
  archive file is written beside it and renamed (all or nothing), and a
  day file whose rows are already at the end of the archive file is not
  appended again.
- **A forward clock jump of more than 30 days prunes the archive** —
  guarded: a prune that would delete every archived day deletes nothing
  and says so in `state.json`. See the limit above.
- **A mock file that does not exist retries for ever** — it fails at the
  start (exit 2).

- **Gaps with reason `clock_steps`** (26 on the real radio, see below) —
  the lag check ran on windows of 16 reads, 2 s with this driver's short
  reads, so a reader thread that was late for 2 s looked like a clock
  step, and every one cut the segment. Windows are now at least 10 s, a
  change must last into the next window, and a small one is absorbed
  (above). `state.json` and the log now say how big a change was and
  whether the host clock or the stream moved.
- **Ring drops every 12-13 minutes** (13 gaps on 2026-11-27) — after a
  start or gap the first ten minutes were committed in one burst, and each
  commit reran the gate on the same ten minutes: 20-45 s each on that
  buzz-heavy night, 200-450 s in all. The worker's queue held 400 reads,
  which is 52 s with this driver's short reads, plus 120 s of ring. The
  overflow made a gap, the gap a new warm-up, the warm-up the next burst.
  Now the gate run is reused while the window is the same (one run, not
  ten), short reads are joined into 1 s messages, and the queue holds 15
  minutes of signal (up to 225 MB in the daemon when it is full).

### On the real radio (RSPdx under systemd, 2026-11-15 to 2026-12-05)

Not a test, a record: what the journal and the minute files of this one
installation show.

| | |
|---|---|
| minutes written | 12 756 (about 8.9 days of signal; the service was stopped by hand for much of the rest, 57 starts in all) |
| gap rows | 89: 47 from the watcher not running, 26 with clock steps, 13 with ring drops, a few with timeouts and reopens (a row can have more than one reason) |
| "clock steps" | 26 gaps, 224 minutes. For 25 of them the journal shows no host clock step (systemd-timesyncd logged none at those times). 22 came in two bursts, 2026-11-16 and 11-26/27; in the second the watcher's own commits took 20-27 s of CPU per minute. What made the reader late was not proven. The one 145-minute gap (2026-11-30 03:02Z) was the machine itself: it went down at 03:04Z and booted at 05:25Z; the watcher started 30 s before the first NTP sync of that boot, and that sync was the clock step in its gap row |
| ring drops | 13 gaps on 2026-11-27 (6 974 blocks), one every 12-13 minutes: the warm-up burst loop described above |
| overflows reported by the driver | 0 |
| data delay (minute end to row written) | median 67.5 s |
| stream died ("no samples for 60 s") | 4 times, 3 of them 1-3 minutes after the SDRplay service process itself had crashed (its core dumps are on the machine). Each time the reopen request ended in the driver aborting the process (see *Known, not fixed*), and systemd restarted it 30 s later |
| slow open | once, at boot: the driver's open took 254 s. The watchdog then asked for a needless reopen (fixed above) |
| disk full | once (2026-12-02): one `state.json` write failed, the watcher kept running |
| systemd stop | flushes: a stop after 25.7 minutes of run wrote all 24 whole minutes, in about 6 s |

### Being told, and checking alerts against the satellite

The live watcher also keeps the shape of some of what it detects. Its event list holds numbers (time, strength, width, flags), and those cannot teach a program to tell a sferic from a machine's pulse. So for each minute it cuts 4.1 ms of the raw stream (256 complex int16 samples, 64 before the peak) around up to 30 events, 10 of each kind where the minute has them: a 16-30 kHz peak at the same instant, 16-30 kHz energy over its floor without a peak, and seen in the low band only. The choice is a fixed random draw, so the same signal keeps the same events. They go to `snips/snips-YYYYMMDD.bin` in the state directory as fixed-size records that join to `events.jsonl` on the event time (`sferic_watch.snips.load(path)` reads a day, `iq_complex` gives the samples; `snips/snips.json` describes the fields). About 45 MB a day, kept 21 days, not written while the disk has under 5 GB free; `--no-snips` turns it off. Nothing reads these files yet: they are the material for a classifier, and say nothing by themselves.

Two small programs sit beside the live watcher and only read its files. `python -m sferic_watch.notify` shows a desktop notification when the storm level rises to storm or severe and when it is back to quiet (optional phone push through a webhook, off unless configured; `--test` fires a sample), and says once when the watcher looks dead while its service is running. `python -m sferic_watch.glm_check history` checks every rise against GOES GLM satellite lightning: flashes within 500 / 1000 / 2000 km of home in the 20 minutes of the rise against a quiet 20 minutes before, verdict confirmed / not confirmed / unknown in `alerts_checked.jsonl`. First run over the live alert history (2026-11-15 to 12-04): 18 rises, 3 confirmed, 15 not confirmed, 0 unknown; neither of the two rises to "severe" on 12-04 was confirmed. A non-confirmation is not proof of a false alarm (GLM misses flashes and the radio hears farther than the check looks), but it is a reason to look. Install, settings and the fine print: [docs/ALERTS.md](docs/ALERTS.md); unit file `systemd/sferic-notify.service`.

The checker needs `h5py` (`pip install .[glm]`). Those 18 rises are the
first rule's (`live-1`). The next section is what the look found and what
was changed.

### The storm level against the satellite (`live-2`, 2026-12-05)

**In plain words.** The first storm level counted clicks that looked like
lightning in one band and were merely loud enough in a second one. On the
real radio that was wrong five times in six. Most of what raised it was
local: the antenna connection jumping between a weak and a strong state, a
machine nearby, mains buzz. The level now counts only clicks seen as
separate pulses in two bands at once, throws out minutes in which the
pulses keep time like a machine, and refuses to rise when the receiver
itself has just changed. Over the same three weeks the new rule raises
nothing, and the satellite says there was nothing near to raise it for.
That is not yet proof that it will rise for a real storm overhead; the
bench says it should, and where it would not is listed below.

`bench/alert_replay.py history` replays every minute row and every event of
the record (12 850 minutes, 5.6 million events, holes as they are) through
the old rule and the new one. The old rule, frozen in `bench/alert_v1.py`,
reproduces all 18 recorded rises to the minute.

**What the 18 rises were** (read from the minute rows and the event times,
not from the satellite):

| rises | what the record shows | what stops it now |
|---|---|---|
| 7 on 11-15/16 | The antenna feed has two states. 6 of the 7 came within minutes of NAA rising 7-14 dB, and every rate rose about tenfold or more with it, the two-band rate too (4 -> 70 a minute). The seventh stood on a baseline learned in the weak state | the front-end step (6), the statistic (1) |
| 2 to "severe" on 12-04 | A machine: groups of four pulses about 8 ms apart, the group repeating every 32.1 ms (not mains), 1900-3000 events a minute for 7 minutes, strong (1 in 100 over 33 dB) and broadband (36-46 % seen in both bands). Two-band rate 25 -> 600-800 a minute. A third run at 17:48Z raised nothing, by the luck of which minutes were trusted; one minute of it also on 11-27 | the periodic veto: share 0.42-0.54 and 100-210 sigma on all 22 full minutes, 0.25-0.30 on 3 edge minutes |
| 3 on 11-27 | 120 Hz buzz that passed the gate: 3000-4100 events a minute, median width 32-48 µs, 0-1 % seen in both bands. Confirmed rate 600-1300 a minute, 4-8x its baseline; two-band rate 6-18 a minute, no higher than before (7 -> 6, 17 -> 18, 8 -> 9) | the statistic |
| 6 from 11-29 to 12-04, the 3 satellite-confirmed ones among them | Dense weak events (90 % of the peaks under 14.5 dB, 1-6 % seen in both bands). Confirmed rate 3-10x its baseline, two-band rate flat (before -> during: 12 -> 14, 22 -> 19, 14 -> 12, 6 -> 9, 16 -> 4, 24 -> 25 a minute). With one of the 11-27 rises, five on five days fall between 13:00Z and 14:20Z: a local morning source is suspected, not proven | the statistic |

**The replay.**

| rule | rises | confirmed by satellite | not confirmed |
|---|---|---|---|
| old (`live-1`, confirmed rate) | 18 | 3 | 15 |
| two-band statistic alone | 9 (7 on 11-15/16, 2 machine) | 0 | 5; 4 fall on other minutes and were not checked |
| + periodic veto | 7 | 0 | as above |
| + front-end step = `live-2` | **0** | - | - |

The 15 unconfirmed rises are all gone, and no new one appears. The three
confirmed ones are gone too: at none of them did the two-band rate rise, so
whatever lifted the count in those minutes was not what the satellite saw.
The 10-minute hold after a hole changes nothing in this record (no rise
depended on it; the first 30 minutes of a segment read the same as its
next hour, median ratio 0.93-1.16), which is why it is 10 minutes and not
longer. A floor step was looked at as a second front-end sign and not
used: the detector floor moved by 1.5 dB or more 95 times in 9 days (the
local buzz switching on and off) with the two-band rate unchanged.

**Was there anything to see?** `bench/alert_replay.py glm` took one minute
of GLM every half hour of the record (448 samples, the checker's own
counting; 409 of them where the statistic can be read). Within 500 km
there was no flash at all in 396 of the 409 and never more than 5 a
minute. Within 1000 km the most was 19-32 a minute on 11-22 23:00-23:30Z,
in a 38-minute run with no baseline yet (the statistic stood at
112-125 a minute, against 12-50 on ordinary days), and 10-30 a minute on
12-04 18-22Z, where the statistic was 37-56 against a baseline of 30-41:
1.3-1.6x, a visible lift and no rise. So these three weeks had no storm
near enough to raise the level, and it stayed quiet. It came close to
"active" three times on very quiet nights (12-01 08:14-08:23Z and
20:49-20:51Z, 12-02 10:48-10:53Z): 27-33 a minute on a baseline of 9-11,
3.0-3.4x, where a rise needs 3x and 30 a minute on three usable minutes
in a row; in the two morning cases the satellite shows lightning within
2000 km coming up from next to nothing. "Storm" needs 6x; the largest
ratio anywhere in the record is 3.6. Over the whole record the statistic follows
the far field loosely: rank correlation with the flashes within 2000 km
+0.41 (the old confirmed rate: +0.12), within 1000 km +0.25 (old +0.29).

**Does a real storm still raise it?** Not seen on the air yet. From the
bench:

- The corpus (150 captures, 25 h, `alert_replay.py corpus`): the old rule
  rises at 11-06 04:07Z and 04:37Z, the new rule not at all, because of
  the NAA step at 04:00Z described above; the baseline starts again there
  and is then learned inside the storm, and the feed jumps once more at
  07:30Z just as the storm grows. With the step rule switched off
  (`--no-step`) the new statistic rises at the same two minutes (04:07Z
  active at 5.2x, 04:38Z storm at 8.8x). Ten-minute captures every half
  hour are a poor fit for the new rule in any case: it finds 10 steps
  (some only because 20 of every 30 minutes are missing) and could not
  have risen in 81 % of the corpus minutes. So the corpus still shows no
  false rise, and no longer shows a true one. The periodic veto takes 1 of
  the 1500 corpus minutes (a hum minute with 69 events); on the storm night
  (112 minutes with 200-550 events) the periodic share is at most 0.12.
- A constructed case (`alert_replay.py storm`): the live daemon on the
  mock radio replays the 70 strongest minutes of that night back to back
  (07:30-10:40Z, 5-19 GLM flashes a minute within 500 km, the feed in one
  state, two-band rate 69-170 a minute) after restoring six hours of the
  live record as its baseline. On a quiet night's baseline (7 a minute,
  12-02 03-09Z) the level goes to storm at minute 12, the first minute
  the segment hold allows, and to severe at minute 30. On the busiest
  hours of the record (49 a minute, 12-04 21Z to 12-05 03Z) the same storm
  reaches active once, at 3.1x, and falls back. Nothing happened in that
  order; the engine, the rule and both pieces of signal are real.

**What the new rule will miss.**

- A storm that begins within minutes of a front-end step, and anything in
  the 90 minutes or more after one. The record has 10 steps: 7 on the two
  days of the jumping feed, 3 when NAA came back on the air after being
  off (a false step: it cannot be told from a real one). 6.9 % of the
  record's minutes fall in such a relearning time.
- A front-end change while the watcher is down or during a hole of more
  than 30 minutes is not seen at all (NAA changes by itself between day
  and night): a restart on a changed antenna can still raise a false
  alert, or hide a real one.
- While NAA is off the air (almost 8 hours on 11-30) no step can be seen.
- Everything in a minute the machine or the buzz owns: 182 minutes of the
  record are dropped as periodic (26 machine, 156 mains).
- A pulse train slower than 25 a second, and irregular arcing, are not
  vetoed.
- Weak and far storms. 10-30 flashes a minute at 500-1000 km moved the
  statistic by 1.3-1.6x. On a busy background even the bench's storm is
  only "active". The level is relative; a fixed threshold in flashes is
  not something one antenna can give.
- In all, the level could not have risen in 32 % of the record's minutes:
  18 % had fewer than 5 usable minutes in 10 (as under the old rule), 7 %
  were after a front-end step, 6 % in the first 10 minutes of a segment,
  2 % had no baseline yet.

## The panel

```bash
python tools/storm_panel.py --live [state-dir]     # the live lightning page on the watcher's files
python tools/storm_panel.py --session <session-dir>
# -> http://127.0.0.1:8647   (options: --port, --no-glm, --hide-home)
```

A file reader only: it never touches the radio, and it serves on 127.0.0.1.
The live page replays the watcher's clicks (events.jsonl) at their real
timing, about 2 minutes late because minutes are committed late, next to the
storm level, the trust state in plain words and receiver health. It shows live
GOES GLM flashes on a self-drawn map (Natural Earth outlines cached in
`~/.cache/sferic-watch/`, no tile servers), flash counts per distance ring,
the biggest flashes and a "megaflash watch", and a click <-> flash matcher
with its chance rate measured by time-shifted controls (a match is only
"likely"). Satellite data is fetched only while a page is open. The page also
has the 12 h history (rate, two-band rate, mains buzz, NAA level), real raw
click snippets, and a Learn section on the kinds of lightning. The kinds are
background science; this station cannot tell them apart, and the page says
so. The station position is used inside the panel for distances and sent only
to `/home.json` for the map marker; every other response carries counts and
bins of 250 km or wider. With `--hide-home`, `/home.json` is empty and
`/glm.json` also drops day/night at the station, the ring counts, the
nearest-flash bin, every distance bin and the click-to-flash links. The
matcher's timing offset is fitted only from each flash's first light pulse and
only when a spike stands above the floor on both sides; otherwise it stays 0. Endpoints are listed in the docstring of
`tools/storm_panel.py`. The legacy jump banner remains, and engine v2 does
not stand behind it (see *Not built yet*).

## The bench

`bench/` holds the frozen corpus, injection banks and one scoring harness —
every detector change is scored there against the same captures. See
[bench/README.md](bench/README.md). The OnAir comparison is optional and
its wrapper is built outside this repo (it links GPL code).

## Lineage & inspiration

The tweek dispersion physics and quality gates follow our
[dlayer-diary](https://github.com/Felbs/dlayer-diary) measurements
(77 night tweeks → ~82 km ceiling). The mains-train idea is credited to
OnAir's sferics receiver (GPL-3; ideas only, no code copied — our models of
it were written from prose descriptions of its behaviour). The wider world:
[Blitzortung](https://www.blitzortung.org) (network TOA geolocation),
Paul Nicholson's `vlfrx-tools` (the serious amateur VLF toolkit),
DL4YHF's Spectrum Lab (the classic VLF spectrogram viewer), and
Boltek-class commercial single-station detectors (crossed-loop bearing —
the natural hardware upgrade for this project).

## Roadmap
- run the live watcher on the radio itself (built, mock-tested)
- outside truth before any alert
- capture chain moves in-repo (today it rides the fleet's storm_watch)
- crossed-loop antenna → bearing → a real single-station storm plot
- Mode S BDS 4,4 wind/temp harvesting (aircraft as weather probes) via aeroTuna
- storm-night combined dataset: strokes + ionosphere + ADS-B deviations

## License
MIT — see [LICENSE](LICENSE).
