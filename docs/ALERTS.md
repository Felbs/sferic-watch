# Alerts: being told, and checking them against the satellite

The live watcher (`python -m sferic_watch live`, the `sferic-watch` service) decides a storm level
(quiet < active < storm < severe) and writes every change to `alerts.jsonl`. Two small programs sit beside it.
Both only read the watcher's files; neither touches the radio or the watcher process.

| program | what it does | writes |
|---|---|---|
| `python -m sferic_watch.notify` | desktop notification (and optional phone push) when the level changes; says once when the watcher looks dead | `~/.local/state/sferic-watch/notify_state.json` |
| `python -m sferic_watch.glm_check` | checks each rise against GOES GLM satellite lightning | `~/.local/state/sferic-watch/alerts_checked.jsonl` |

`glm_check` needs `h5py` besides the package's own dependencies; the notifier needs nothing extra.

## The notifier

```bash
python -m sferic_watch.notify --test    # one sample notification, to see that it reaches the desktop
python -m sferic_watch.notify --once    # look once, announce what is new, exit
python -m sferic_watch.notify           # run for ever (this is what the service does)
```

As a service (not installed by the repo):

```bash
mkdir -p ~/.config/systemd/user
cp ~/Projects/sferic-watch/systemd/sferic-notify.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now sferic-notify
journalctl --user -u sferic-notify -f      # what it announced, and why it stayed silent
```

What you get, in plain words:

- **"Lightning activity is SEVERE (17x the usual for this hour)"** with the time, urgency critical, for a rise
  to storm or severe.
- **"Lightning activity is back to quiet"** when the level returns to quiet after such an announcement.
- A follow-up some minutes later: **"Confirmed by satellite: N flashes within X km"**, **"Not seen by
  satellite"**, "Satellite: lightning in range, but no rise", or "Satellite check not possible".
- **"Storm watcher is not working"** once, when `state.json` has had no heartbeat for 5 minutes although systemd
  says the watcher service is running (or it failed). Nothing when the service was stopped on purpose. One
  "running again" note when it recovers.

What it does not do, so it does not nag:

- "active" (the lowest level) is silent unless `announce_active = true`.
- Steps down (severe to storm, storm to active) are silent; only the return to quiet is told.
- The same level is announced at most once in 30 minutes (`repeat_minutes`).
- On its very first start it replays nothing. After it was down, alerts older than 2 hours are dropped.

The level is relative: "much more lightning than usual is being heard", not "lightning is near".

Since 2026-12-05 (`live-2`) the watcher counts something else than before: lightning clicks seen in two bands at
once, with minutes dominated by a machine's regular pulses left out, and no rise while the receiver itself has just
changed (the README's *The storm level against the satellite* has the why and the numbers). Alert rows keep the
fields the notifier reads (`from`, `to`, `t`, `ratio`, `baseline_source`); a step down may now carry
`reason: no_baseline`. While the watcher relearns its baseline after such a change (at least 90 minutes) it cannot
announce anything; `state.json` says so (`alert.hold`), the notifier does not.

Desktop notifications go to the session's notification server (`org.freedesktop.Notifications` over the session
bus, called with `busctl` the way Omarchy's own `omarchy-notification-send` does; `notify-send` is the fallback).

### Settings and phone push

Settings are optional: copy `notify.toml.example` to `~/.config/sferic-watch/notify.toml` and edit. The phone
push is one generic webhook, **off until a `url` is set**. It POSTs only the sentence, e.g.
`Storm watcher: lightning activity is SEVERE (17x the usual for this hour), <local time> (21:26 UTC)`: no
position, no satellite counts, no distances. `format = "text"` suits an ntfy-style topic, `format = "json"` a
Home Assistant webhook. The address may be a secret; it stays in the config file outside the repo and is never
logged.

## The satellite check

```bash
python -m sferic_watch.glm_check history                            # every rise on file, verdicts and a summary
python -m sferic_watch.glm_check check --utc 2026-12-04T14:22:01Z   # one alert, one JSON line
```

For each rise it counts GOES GLM flashes within 500 / 1000 / 2000 / 4000 km of home in the 20 minutes round the
alert (15 before, 5 after) and in a quiet 20 minutes that end an hour before the level left quiet.

| verdict | meaning |
|---|---|
| `confirmed` | within 500, 1000 or 2000 km the satellite saw at least 0.5 / 1 / 5 flashes a minute **and** at least twice the quiet rate |
| `not_confirmed` | no such rise (`why` says whether lightning was in range but not rising) |
| `unknown` | no verdict possible: satellite files missing, home outside the satellite's view |

GLM files appear about half a minute after each 20 s; a check that comes too early answers "pending" and writes
nothing, and the notifier tries again every 5 minutes for up to 6 hours. Verdicts are stored, so a second
`history` run downloads only what is new. About 36 MB are fetched per alert, read in memory and never written to
disk.

**What a non-confirmation means.** It is not proof of a false alarm:

- GLM misses flashes: weak ones, ones under thick cloud, and more of them by day than by night.
- The radio hears far: single strong strokes come in from well beyond 2000 km, where this check does not look,
  and night propagation carries them farther still.
- The alert is relative to the usual rate of that hour, the check is a fixed count in fixed rings. A busy but
  steady sky can give "lightning in range, but no rise".
- The thresholds (rates, "twice", the 20 minutes) were chosen beforehand and have not been tuned.

It does mean the alert could not be tied to a lightning outbreak in range, and a run of unconfirmed alerts is a
reason to look at what else raised the count (local electrical noise that passed the gates, a change at the
antenna). A confirmation in turn says real lightning rose in range at that time, not that every counted pulse was
lightning.

**Privacy.** Home is read from the private file the bench GLM tools already use (`$SFERIC_STATION`, default
`~/.local/share/sferic-watch/station.json`) and only used inside the process to turn flash positions into
distances. Whole public files are fetched by time; nothing about the station is sent. The verdict rows hold
counts per ring and the nearest flash as a wide distance bin, no position and no bearing. Keep
`alerts_checked.jsonl` private all the same: many ring counts together narrow down where home is.
