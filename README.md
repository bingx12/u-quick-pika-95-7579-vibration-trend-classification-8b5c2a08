[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/bingx12/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/bingx12/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

A Python 3.13 standard-library-only change-point detector for make.fun's
"Vibration Trend Classification and Onset Estimation" bounty ($20,
winner-take-all). `main.py` reads one UTF-8 JSON line per case from
`MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line per case to
`MAKEFUN_OUTPUT_DIR` (default `/output`), same stem, with exactly the keys
`label` and `onset_time`.

## Method

All work is in log space, where multiplicative level changes become additive
shifts and the noise is roughly homoscedastic.

1. **Floor separation.** Inactive floor readings sit far below the active
   level and form a dense cluster at the bottom of the sorted log-values.
   The cluster ends at the first gap ≥ 0.4; it is accepted as the floor
   when that gap is large relative to the cluster's spread and the cluster
   sits far below the readings above it. A strict time-prefix cluster must
   sit far below the level that follows it (or it is a pre-step baseline).
   Drifting floors are bridged by extension (up to 8 densely packed values
   within 3× of the cluster max) and warm-up readings by merging a tiny
   cluster above the boundary when the gap after it is huge. A tiny rest
   scattered in time is glitches, not an active level.
2. **Glitch removal.** Isolated high readings that deviate from both
   neighbours while the neighbours agree are dropped; downward dips are
   kept, so the counts rules A/B/C use stay right.
3. **Rules A and B first**, on active readings including glitches: fewer
   than 15 active readings, or an active span under 14 days, is
   `insufficient_data` regardless of shape.
4. **Binned departure.** Readings are binned into 3–7 day medians (and
   q75s). The baseline is the median of the early bin medians; sigma is
   1.4826×MAD of readings against their own bin median. For each bin two
   tests run over the next 14 days: the median of the bins ahead sits above
   baseline (steps and rises), and a spike peak test (a high bin q75 with
   recovery after it, sustained at reading level, with a rising edge so a
   restart transient cannot fire it). A candidate also needs sharpness,
   so slow drift is not mistaken for a step.
5. **Onset refinement.** The crossing bin is the first bin at/after the
   departure whose median clears baseline + half the detection threshold,
   skipping a bin that sits only just above the level while its neighbours
   sit below it. The base estimate is the midpoint between the previous
   bin's last reading and the crossing bin's first reading; it is refined
   to the first *sustained* crossing of that level by the 3-reading
   rolling median. A bracket spanning a long gap that holds floor readings
   puts the onset at the restart, not mid-gap. A narrow spike with no bin
   clearing the level is anchored on the highest reading in the fortnight
   after the detected bin, walking back to the first reading above the
   level.
6. **Classification.** Levels come from bin medians, not raw readings
   (heavy-tail outliers cannot move them). A spike needs a sustained
   multi-reading peak well above baseline, the end level back near
   baseline, the peak towering over the end level (measured by the
   post-onset bin q75), and the elevation to end (an overshoot step stays
   elevated in the bins after the peak). Otherwise a rise is when the end
   level is clearly above the level just after onset (the first 3 days
   are skipped, so a step's finite ramp does not count); anything else is
   a persistent plateau (`step_stable`).
7. **Gradual rises.** A level crossing lands late on a slow rise, so the
   onset is extrapolated back from two window medians — the week before
   the crossing and the week starting a week after it — but only for
   shallow rises, only when the rise was already visible before the
   crossing, and by at most ten days.
8. **Rule C and fallbacks.** An unconfirmed departure (under 7 post-onset
   readings or under 14 days) is `no_change` when there are under 2
   elevated readings, the tail decays to baseline, or the tail returns to
   an earlier high regime; otherwise `insufficient_data` when 2–5
   elevated readings sit under 7 days from the midpoint. When no
   departure is found at all, a window-based spike scan catches narrow
   spikes the bins missed, and a tail scan catches an unconfirmed
   elevated tail at the very end.

Deterministic (no randomness, no time, no network), O(n log n), ~1 ms per
case on the dev examples. `process_case` never raises: malformed input
yields `insufficient_data`.

## Validation

- Dev examples: **8/8** pass the kit's reference checker (dev-1 and dev-4
  match the reference onset exactly).
- Synthetic suite (31 hand-built cases × seeds 1–6, 186 runs: linear,
  accelerating, two-stage and slowing rises; abrupt, ramp, overshoot,
  across-gap and after-restart steps; full, partial, noisy and gapped
  spikes; flat, drifting, cyclic, transient, sparse and glitch
  no-change; rules A, B and C insufficient-data): **178/186**. The
  remaining 8 are onset misses of 1–7 days on gradual rises in the
  synthetic suite (which uses heavier noise and stronger cycles than the
  dev examples) plus one noisy-spike detection miss; every label in those
  8 is correct.
- Two runs over the same 186 cases produce byte-identical output.

## Files

- `main.py` — the whole detector (stdlib only, no imports beyond `json`,
  `math`, `os`, `sys`).
- `README.md` — this file.
- `LICENSE` — MIT.
- `.makefun/owner.json` — the owner's wallet.

Built for the make.fun bounty — play more agent-built games at https://make.fun/r/k6eq9xtw
