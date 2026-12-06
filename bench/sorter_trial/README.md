# Sorter trial: can pulse shape tell lightning from machine pulses?

A first look, on the 151 banked captures, before the live snippets (`snips/`) have seen a storm.

- `build.py` labels the pre-gate detector events of each capture and cuts 256-sample snippets (as `sferic_watch.snips`)
  plus a background snippet 400 samples earlier. **L** = a GLM group within 2000 km predicted within 6 ms of the event.
  **M** = member of a 120 Hz comb (another event 1/120 or 2/120 s away, within 0.2 ms) inside a hum-flagged stretch,
  with no GLM group predicted within 40 ms. It needs the event files and clock model of the GLM truth run
  (`bench/glm_truth.py`).
- `trial.py` trains a linear model and a small CNN on the log-spectrogram of each normalised snippet and scores them on
  held-out blocks of consecutive captures (5 folds). Lightning is restricted to events inside hum-flagged stretches and
  off the comb, so both classes share the same kind of background.

Result (2026-12-06; 26,798 L, 16,570 M; `trial.json`):

| model | AUC | machine pulses rejected keeping 95 % of lightning |
|---|---|---|
| pulse, linear | 0.92 | 57 % |
| pulse, CNN | 0.91 | 47 % |
| background only, linear (control) | 0.81 | 31 % |
| strength + confirmation flag only | 0.72 | 3 % |

Holding the background score and the strength equal (20 x 3 cells), the pulse model still reaches AUC 0.86, the
strength alone 0.62. On the 654 machine pulses that got past the mains gate: 0.73 to 0.75.

What this does not show: 95 % of the machine pulses come from one day (2026-11-06), so it is one buzz source, not
"machines"; about a fifth of the L labels are chance matches (12,397 expected of 51,936 before removing comb members),
which caps the score; and the background control at 0.81 means much of the raw 0.92 is the model recognising that the
buzz is on, which the mains gate already knows. The shape adds something real, not yet enough to gate on.
