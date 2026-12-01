#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input) and
writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output),
same stem: {"label": <one of five labels>, "onset_time": <number|null>}.

Method (all analysis in log space, since the changes are multiplicative):
  1. separate inactive "floor" readings from active readings using the
     largest gap in the sorted log-values below the median;
  2. drop isolated high sensor glitches (one reading far from both of its
     agreeing neighbours);
  3. apply insufficient-data rules A and B on the active readings first;
  4. build time-binned medians and a robust baseline/noise estimate;
  5. find the earliest persistent upward departure (a 14-day-ahead median
     test plus a sharpness test so slow drift is not mistaken for a step);
  6. classify the post-onset shape (spike / sustained rise / step) and
     apply rule C for an unconfirmed elevated tail at the very end;
  7. onset is the midpoint between the last baseline-consistent reading
     and the first departed reading.

Standard library only. Deterministic: same input -> byte-identical output.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

# --- small numeric helpers -------------------------------------------------

def median(xs):
    """Median of a non-empty sequence (deterministic)."""
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def mad_sigma(xs, centre=None):
    """Robust sigma from the median absolute deviation."""
    if not xs:
        return 0.0
    c = median(xs) if centre is None else centre
    dev = [abs(x - c) for x in xs]
    return 1.4826 * median(dev)


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


# --- floor / inactive-reading separation -----------------------------------

def floor_threshold(times, values):
    """Return a value threshold; readings below it are inactive floor readings.

    The floor level sits far below the active level in log space and forms
    a dense cluster at the very bottom of the value range.  We scan the
    sorted log-values upward from the minimum, accumulating a cluster while
    consecutive gaps stay small (< 0.4); the cluster ends at the first
    larger gap.  It is accepted as the floor only when that gap is also
    large relative to the cluster's own spread (a rising series' early
    readings are spread out, so they fail this) and when the cluster sits
    far below the bulk of the readings.  A low cluster that is a strict
    time-prefix of the rest must sit far below the level that follows it,
    or it is a pre-step baseline rather than a floor.  A tiny cluster just
    above the boundary (a couple of warming-up readings) is merged into
    the floor when the gap after it is huge.  Returns None when no floor
    cluster is found.
    """
    n = len(values)
    if n < 4:
        return None
    pairs = sorted((math.log(v), t) for t, v in zip(times, values))
    logs = [p[0] for p in pairs]
    # first gap >= 0.4 scanning from the bottom (no median cutoff: when
    # the floor is the majority of readings, the median sits inside
    # the floor cluster and a cutoff would stop the scan before the
    # gap to the active level)
    end = -1
    for i in range(n - 1):
        if logs[i + 1] - logs[i] >= 0.4:
            end = i
            break
    if end < 0:
        return None
    cluster = logs[:end + 1]
    if len(cluster) < 2:
        return None
    gap = logs[end + 1] - logs[end]
    spread = cluster[-1] - cluster[0]
    if gap < 0.5 * spread:
        return None
    # the cluster must sit far below the bulk of the readings above it
    if median(cluster) > median(logs[end + 1:]) - 1.0:
        return None
    # a tiny rest that is scattered in time is glitches above the
    # baseline, not an active level (a real end burst is contiguous)
    rest_times = [p[1] for p in pairs[end + 1:]]
    if len(rest_times) < 5 and max(rest_times) - min(rest_times) > 14.0:
        return None
    # time-prefix guard: a low cluster entirely before the rest must be
    # far below the level that follows, or it is a pre-step baseline.
    rest_times = [p[1] for p in pairs[end + 1:]]
    cluster_times = [p[1] for p in pairs[:end + 1]]
    if max(cluster_times) < min(rest_times):
        if median(cluster) >= median(logs[end + 1:]) + math.log(0.2):
            return None
    # extend across a small internal gap: the floor level can drift (e.g.
    # 0.03 early, 0.05-0.07 later), so take up to 8 densely packed values
    # just above the boundary that stay within 3x of the cluster max, and
    # accept them only when the gap after the last one is large.
    j = end + 1
    cnt = 0
    while (j < n and cnt < 8
           and logs[j] <= cluster[-1] + math.log(3.0)
           and (j == end + 1 or logs[j] - logs[j - 1] < 0.4)):
        cnt += 1
        j += 1
    if cnt >= 2 and j < n and logs[j] - logs[j - 1] >= 0.6:
        end = j - 1
        cluster = logs[:end + 1]
    hi = end + 1
    # merge a tiny cluster above the boundary when the gap after it is huge
    while hi < n - 1:
        nxt = hi
        while nxt < n - 1 and logs[nxt + 1] - logs[nxt] < 0.4:
            nxt += 1
        if (nxt - hi + 1 <= 3 and nxt < n - 1
                and logs[nxt + 1] - logs[nxt] >= 1.0):
            hi = nxt + 1
        else:
            break
    return math.exp(0.5 * (logs[hi - 1] + logs[hi]))


# --- glitch removal --------------------------------------------------------

def remove_glitches(times, logs, sigma):
    """Drop isolated HIGH glitches from the active log-series.

    A reading is a glitch when it sits far above both of its immediate
    neighbours while those neighbours agree with each other (so a step
    edge, where one side is at the new level, never triggers).  Downward
    dips are kept: they cannot fake an upward departure and they keep the
    active-reading counts right for rules A/B/C.  Returns the kept
    indices (into the input arrays).
    """
    n = len(logs)
    if n < 3:
        return list(range(n))
    g = max(3.5 * sigma, math.log(1.7))
    keep = []
    for i in range(n):
        if i == 0:
            a, b = logs[1], logs[2]
            if logs[0] - a > g and logs[0] - b > g and abs(a - b) < 0.5 * g:
                continue
        elif i == n - 1:
            a, b = logs[n - 2], logs[n - 3]
            if logs[n - 1] - a > g and logs[n - 1] - b > g and abs(a - b) < 0.5 * g:
                continue
        else:
            a, b = logs[i - 1], logs[i + 1]
            if logs[i] - a > g and logs[i] - b > g and abs(a - b) < 0.5 * g:
                continue
        keep.append(i)
    return keep


# --- time-binned medians ----------------------------------------------------

def build_bins(times, logs):
    """Bin the clean active series into time bins.

    Bin width adapts to the span (3..7 days) so daily/weekly cycles average
    out while the onset stays localisable.  Empty bins (gaps with no
    readings) are skipped.  Returns (keys, centres, medians, q75s) where
    the 75th percentile per bin is kept for the spike peak test.
    """
    span = times[-1] - times[0]
    width = clamp(span / 15.0, 3.0, 7.0)
    bins = {}
    for t, y in zip(times, logs):
        k = int((t - times[0]) // width)
        bins.setdefault(k, []).append(y)
    keys = []
    centres = []
    meds = []
    q75s = []
    for k in sorted(bins):
        vs = sorted(bins[k])
        keys.append(k)
        centres.append(times[0] + (k + 0.5) * width)
        meds.append(median(vs))
        q75s.append(vs[(3 * len(vs)) // 4])
    return keys, centres, meds, q75s


def baseline_and_sigma(times, logs, centres, meds):
    """Robust early baseline (log) and per-reading log noise sigma.

    The baseline is the median of the first few bin medians, so a restart
    transient sitting in the opening bins cannot inflate it much, while a
    single low bin (a cycle dip) cannot drag it down either.  Sigma comes
    from residuals of readings against their own bin median, which removes
    slow trend and cycles.
    """
    t0 = times[0]
    early = [m for c, m in zip(centres, meds) if c <= t0 + 15.0]
    if len(early) < 2:
        early = meds[:3]
    if not early:
        early = meds[:1]
    b0 = median(early)
    # per-reading residuals against the bin median of their own bin
    span = times[-1] - times[0]
    width = clamp(span / 15.0, 3.0, 7.0)
    bin_of = {}
    for c, m in zip(centres, meds):
        k = int(round((c - t0) / width - 0.5))
        bin_of[k] = m
    resid = []
    for t, y in zip(times, logs):
        k = int((t - t0) // width)
        m = bin_of.get(k)
        if m is not None:
            resid.append(y - m)
    sigma = mad_sigma(resid) if resid else 0.0
    # A floor for sigma: readings are never noiseless, and a degenerate
    # sigma would make every wiggle look significant.
    return b0, max(sigma, 0.02)


def window_median(times, logs, lo, hi):
    """Median log value of readings with lo <= t < hi, or None."""
    vs = [y for t, y in zip(times, logs) if lo <= t < hi]
    return median(vs) if vs else None


def find_departure(times, logs, centres, meds, q75s, b0, sigma):
    """Find the earliest persistent upward departure.

    Two tests, for each bin: (a) the median of the bins in the 14 days
    after it sits above the baseline -- this catches steps and rises;
    (b) the highest bin in that window peaks far above the baseline while
    the bins after it are back near the baseline -- this catches a spike
    whose short elevation the median would dilute.  A candidate also
    needs sharpness: the median just after it must jump clearly above
    the median just before it, so a slow drift is not mistaken for a
    step (a very large total departure is accepted without sharpness).
    Returns the bin index or None.
    """
    thr = max(3.0 * sigma, math.log(1.12))
    strong = max(4.0 * sigma, math.log(1.35))
    sharp = max(2.0 * sigma, math.log(1.10))
    peak_thr = max(4.0 * sigma, math.log(1.5))
    n = len(centres)
    for j in range(n):
        ahead = [m for c, m in zip(centres, meds)
                 if centres[j] < c <= centres[j] + 14.0]
        if not ahead:
            continue
        post14 = median(ahead)
        if post14 - b0 > thr:
            if post14 - b0 > strong:
                return j
            before = window_median(times, logs, centres[j] - 7.0, centres[j])
            after = window_median(times, logs, centres[j], centres[j] + 7.0)
            if before is None or after is None:
                before = window_median(times, logs, centres[j] - 14.0, centres[j])
                after = window_median(times, logs, centres[j], centres[j] + 14.0)
            if before is not None and after is not None and after - before > sharp:
                return j
            continue
        # spike peak test: a high bin in the window, recovery after it,
        # and the elevation sustained at reading level (a brief restart
        # transient peaks too, but it does not hold for days and it peaks
        # at once, with no rising edge before the peak)
        ahead_q = [q for c, q in zip(centres, q75s)
                   if centres[j] < c <= centres[j] + 14.0]
        if ahead_q and max(ahead_q) - b0 > peak_thr:
            later = [m for c, m in zip(centres, meds)
                     if centres[j] + 7.0 < c <= centres[j] + 14.0]
            if later and median(later) - b0 < 0.5 * thr:
                elev_t = [t for t, y in zip(times, logs)
                          if centres[j] < t <= centres[j] + 14.0
                          and y > b0 + 0.5 * thr]
                if len(elev_t) >= 4 and elev_t[-1] - elev_t[0] >= 3.0:
                    # rising edge: the highest reading in the window must
                    # sit at least a day after the first elevated one
                    window = [(t, y) for t, y in zip(times, logs)
                              if centres[j] < t <= centres[j] + 14.0]
                    pk_t, pk_y = max(window, key=lambda p: p[1])
                    if pk_t - elev_t[0] >= 1.0:
                        return j
    return None


# --- onset refinement and classification -----------------------------------

def refine_onset(times, logs, keys, centres, meds, b0, sigma, anchor_idx,
                 floor_times=()):
    """Onset from the bin medians, refined by a sustained crossing.

    The crossing bin is the first bin at/after the detected departure whose
    median rises above baseline + half the detection threshold, skipping a
    bin that sits only just above the level while its neighbours sit below
    it (a noise bin, not a crossing).  The base estimate is the midpoint
    between the previous bin's last reading and the crossing bin's first
    reading (bin medians average out cycles, so this is stable).  The
    refined estimate is the midpoint around the first *sustained* crossing
    of that level by the 3-reading rolling median -- sustained meaning the
    next five smoothed values stay above the level, so a brief cycle
    upswing that dips back cannot pull the onset early.  The refined onset
    is only used when it is not earlier than the base estimate.  When the
    bracket spans a long gap that holds floor readings (an inactive
    period), the change is at the restart, not in the middle of the gap,
    so the onset is the first post-gap reading instead of the midpoint.
    """
    thr = max(3.0 * sigma, math.log(1.12))
    level = b0 + 0.5 * thr
    n = len(times)
    span = times[-1] - times[0]
    width = clamp(span / 15.0, 3.0, 7.0)
    t0 = times[0]

    def bin_of(t):
        return int((t - t0) // width)

    def is_noise_bin(j):
        if meds[j] >= level + 0.5 * thr:
            return False
        # a neighbour counts as below when it sits at most a little
        # above the level (a bin a hair over the line does not make
        # the bin before it a crossing)
        before_ok = j == 0 or meds[j - 1] <= level + 0.15 * thr
        after_ok = j == len(meds) - 1 or meds[j + 1] <= level + 0.15 * thr
        return before_ok and after_ok

    cross = None
    for j in range(anchor_idx, len(centres)):
        if meds[j] > level and not is_noise_bin(j):
            cross = j
            break
    if cross is None:
        for j in range(anchor_idx, len(centres)):
            if meds[j] > level:
                cross = j
                break
    if cross is None:
        # no bin median clears the level (a narrow spike dilutes its
        # own bin): anchor on the highest reading in the fortnight
        # after the detected bin and walk back to the first reading
        # above the level -- that is where the spike starts
        win = [(t, y) for t, y in zip(times, logs)
               if centres[anchor_idx] < t <= centres[anchor_idx] + 14.0]
        if win:
            pk_t, _ = max(win, key=lambda p: p[1])
            j = times.index(pk_t)
            while j > 0 and logs[j - 1] > level:
                j -= 1
            if j > 0:
                return 0.5 * (times[j - 1] + times[j])
            return times[j]
        return centres[anchor_idx]
    in_cross = [i for i, t in enumerate(times) if bin_of(t) == keys[cross]]
    if not in_cross:
        return centres[cross]
    prev = ([i for i, t in enumerate(times) if bin_of(t) == keys[cross - 1]]
            if cross > 0 else [])
    first = in_cross[0]
    if prev:
        base = 0.5 * (times[prev[-1]] + times[first])
    else:
        base = times[first]
    smooth3 = []
    for i in range(n):
        lo = max(0, i - 1)
        hi = min(n, i + 2)
        smooth3.append(median(logs[lo:hi]))
    # earliest reading in the crossing bin (or the two bins after it)
    # whose smoothed value crosses the level and stays above it
    last_allowed = in_cross[-1] + 2 * max(1, len(in_cross))
    for i in range(first, min(n, last_allowed + 1)):
        if smooth3[i] <= level:
            continue
        nxt = smooth3[i + 1:i + 6]
        if nxt and all(s > level for s in nxt):
            # walk back to the last sub-level reading, not before the
            # start of the previous bin
            floor_idx = prev[0] if prev else 0
            j = i - 1
            while j > floor_idx and smooth3[j] > level:
                j -= 1
            if smooth3[j] <= level:
                if times[i] - times[j] > 7.0 and any(
                        times[j] < ft < times[i] for ft in floor_times):
                    # inactive period in the bracket: the change is at
                    # the restart, not mid-gap
                    cand = times[i]
                else:
                    cand = 0.5 * (times[j] + times[i])
                if cand > base:
                    return cand
            break
    return base


# --- two-window extrapolation for gradual rises ---------------------------
def extrapolate_onset(times, logs, b0, onset):
    """Where a gradual rise actually starts, from two window medians.

    A level crossing lands late on a slow rise (the level only clears
    the threshold days after the trend turned).  The median level over
    the week before the crossing and over the week starting a week
    after it pin the trend: each median averages a week's readings,
    so correlated noise cannot move them the way it moves a short
    least-squares fit, and the slope between them extrapolates back
    to the baseline.  Only used for shallow rises (a steep rise's
    crossing is already accurate, so its onset is left alone), only
    to pull the onset earlier, never later, and by at most ten days.
    """
    pre = [(t, y) for t, y in zip(times, logs)
           if onset - 7.0 <= t < onset]
    post = [(t, y) for t, y in zip(times, logs)
            if onset + 7.0 <= t < onset + 14.0]
    if len(pre) < 3 or len(post) < 3:
        return onset
    l_pre = median([y for _, y in pre])
    l_post = median([y for _, y in post])
    t_pre = median([t for t, _ in pre])
    t_post = median([t for t, _ in post])
    if t_post - t_pre < 7.0:
        return onset
    slope = (l_post - l_pre) / (t_post - t_pre)
    if slope < 0.008 or slope >= 0.035:
        return onset
    # a pre window clearly below the baseline means the rise had
    # not started yet -- the crossing is not late, so there is
    # nothing to extrapolate back to
    if l_pre - b0 < -0.01:
        return onset
    # the rise must already be visible in the week before the
    # crossing -- unless the rise is so slow that the crossing is
    # late by construction (the level takes days to clear the
    # threshold, so the pre window cannot show much yet).  A
    # pre-window *level* is noisy, so the bar is a plain 0.04 in log.
    if slope >= 0.03 and l_pre - b0 <= 0.04:
        return onset
    t_extrap = t_pre - (l_pre - b0) / slope
    if t_extrap >= onset:
        return onset
    return max(onset - 10.0, t_extrap)


def classify_change(times, logs, centres, meds, q75s, b0, sigma, onset):
    """Classify a confirmed departure from the post-onset shape.

    spike:  the end level has returned near the baseline while a
            sustained multi-reading peak sat well above it;
    rise:   the end level is still clearly above the level just after
            onset (the first days after onset are skipped, so a step's
            finite ramp does not count as a rise);
    step:   anything else (a persistent plateau).

    Levels come from bin medians (a heavy-tail outlier inside one bin
    cannot move them), not from raw readings.
    """
    post_t = [t for t in times if t > onset]
    if not post_t:
        return "step_stable"
    t_end = times[-1]
    span_post = t_end - onset
    # early post level: skip the first 3 days (a step's ramp), then the
    # first quarter of the post span
    early_bins = [m for c, m in zip(centres, meds)
                  if onset + 3.0 <= c < onset + 0.25 * span_post]
    if len(early_bins) >= 2:
        l_early = median(early_bins)
    else:
        # too few bins in the window: use the readings, still skipping
        # the first 3 days (a bin straddling the onset would pull the
        # level down and fake a rise)
        early_vals = [y for t, y in zip(times, logs)
                      if onset + 3.0 <= t < onset + 0.25 * span_post]
        l_early = median(early_vals) if early_vals else logs[-1]
    end_bins = [m for c, m in zip(centres, meds)
                if c >= onset + 0.80 * span_post]
    if len(end_bins) >= 2:
        l_end = median(end_bins)
    else:
        end_vals = [y for t, y in zip(times, logs)
                    if t >= onset + 0.80 * span_post]
        l_end = median(end_vals) if end_vals else logs[-1]
    # smooth peak: max of the 3-reading rolling median over the post
    # span (a 5-reading window dilutes a short spike's peak to the
    # borderline); max peak: the highest post-onset bin q75 (a single
    # reading's max is noise, a bin q75 is not)
    n = len(times)
    peak = None
    peak_t = None
    for i in range(n):
        if times[i] <= onset:
            continue
        lo = max(0, i - 1)
        hi = min(n, i + 2)
        s = median(logs[lo:hi])
        if peak is None or s > peak:
            peak = s
            peak_t = times[i]
    if peak is None:
        peak = l_end
        peak_t = onset
    peak_q = [q for c, q in zip(centres, q75s) if c > onset]
    peak_max = max(peak_q) if peak_q else peak
    # how long did the elevation last? readings clearly above baseline,
    # counted only around the peak (late heavy-tail noise readings must
    # not inflate the span)
    elev = [t for t, y in zip(times, logs)
            if onset < t <= peak_t + 14.0
            and y > b0 + 0.25 * max(peak - b0, 0.0)]
    elev_span = (max(elev) - min(elev)) if len(elev) >= 2 else 0.0
    spike_peak = peak - b0 > max(math.log(1.5), 3.0 * sigma)
    spike_back = abs(l_end - b0) < math.log(1.35)
    # the peak must tower over the end level: a step with a brief
    # overshoot settles only slightly below its peak, a spike recovers
    # far below it (the bin q75 measures the spike's true height)
    spike_drop = peak_max - l_end > max(math.log(1.35), 3.0 * sigma)
    # and the elevation must end: an overshoot step stays elevated
    # in the bins after the peak, a spike does not (the bar here is
    # higher than the elev bar: a partial recovery settles above the
    # baseline, but well below the midpoint to the peak)
    persist_level = b0 + 0.4 * max(peak - b0, 0.0)
    persist = [m for c, m in zip(centres, meds)
               if c > peak_t + 7.0 and m > persist_level]
    if (spike_peak and spike_back and spike_drop and len(elev) >= 4
            and elev_span >= 2.0 and len(persist) < 4):
        return "spike_recovery"
    if l_end - l_early > math.log(1.35):
        return "sustained_rise"
    return "step_stable"


# --- fallback scans for narrow features the bins can miss ------------------

def spike_scan(times, logs, b0, sigma):
    """Find a narrow spike the binned detector may have missed.

    Looks for >=4 readings clearly above the baseline inside an
    8-day window spanning >=3 days, with at least 2 readings near
    the peak and a recovery to near the baseline afterwards.  A
    restart transient is shorter and decays at once, so it does not
    qualify (it puts at most 2 readings above the bar).  Returns the
    onset (midpoint before the window's first elevated reading) or
    None.
    """
    thr = b0 + max(3.0 * sigma, math.log(1.35))
    n = len(times)
    for i in range(n):
        if logs[i] <= thr:
            continue
        # readings above the bar inside the 8-day window from here
        win = [k for k in range(i, n)
               if times[k] <= times[i] + 8.0 and logs[k] > thr]
        if len(win) >= 4 and times[win[-1]] - times[win[0]] >= 3.0:
            peak = max(logs[k] for k in win)
            near_peak = [k for k in win if logs[k] > peak - 0.3]
            after = [k for k in range(win[-1] + 1, n)
                     if times[k] <= times[win[-1]] + 14.0]
            recovered = [k for k in after
                         if abs(logs[k] - b0) < math.log(1.35)]
            if len(near_peak) >= 2 and len(recovered) >= 2:
                if i == 0:
                    return times[0]
                return 0.5 * (times[i - 1] + times[i])
    return None


def tail_scan(a_times, c_times, c_logs, b0, sigma):
    """Check the very end for an unconfirmed elevated tail (rule C).

    The last 2-5 clean active readings are clearly elevated while the
    readings before them sit at the baseline.  Returns True when the tail
    qualifies as a rule-C departure (2-5 elevated readings, under 7 days
    from the midpoint between the last pre-departure active reading and
    the first elevated tail reading to the last active reading).
    """
    thr = b0 + max(3.0 * sigma, math.log(1.3))
    n = len(c_times)
    if n < 8:
        return False
    # count the trailing elevated readings
    k = 0
    while k < 5 and k < n and c_logs[n - 1 - k] > thr:
        k += 1
    if k < 2:
        return False
    first_elev = n - k
    # the readings before the tail must sit at the baseline
    before = c_logs[max(0, first_elev - 5):first_elev]
    if not before or median(before) > b0 + max(2.0 * sigma, math.log(1.12)):
        return False
    # a tail that decays back is a restart transient, not a departure
    if c_logs[-1] <= thr:
        return False
    first_elev_t = c_times[first_elev]
    pre = [t for t in a_times if t < first_elev_t]
    last_pre = pre[-1] if pre else a_times[0]
    mid = 0.5 * (last_pre + first_elev_t)
    return a_times[-1] - mid < 7.0


# --- top-level classification ----------------------------------------------

def classify(timestamps, values):
    """Return (label, onset_time) for one case."""
    n = len(timestamps)
    t_first, t_last = timestamps[0], timestamps[-1]
    if n < 4:
        return "insufficient_data", None

    # --- separate inactive floor readings ---------------------------------
    fthr = floor_threshold(timestamps, values)
    active_idx = [i for i, v in enumerate(values)
                  if fthr is None or v >= fthr]
    # active readings, glitches included (rules A/B count them)
    a_times = [timestamps[i] for i in active_idx]
    a_vals = [values[i] for i in active_idx]

    # --- rules A and B -----------------------------------------------------
    if len(a_times) < 15:
        return "insufficient_data", None
    if a_times[-1] - a_times[0] < 14.0:
        return "insufficient_data", None

    # --- glitch removal (clean series, log space) --------------------------
    a_logs = [math.log(v) for v in a_vals]
    sigma0 = mad_sigma([a_logs[i + 1] - a_logs[i]
                        for i in range(len(a_logs) - 1)])
    sigma0 = max(sigma0 / math.sqrt(2.0), 0.02)
    keep = remove_glitches(a_times, a_logs, sigma0)
    c_times = [a_times[i] for i in keep]
    c_logs = [a_logs[i] for i in keep]
    if len(c_times) < 4:
        c_times, c_logs = a_times, a_logs

    # --- binned series, baseline, noise ------------------------------------
    keys, centres, meds, q75s = build_bins(c_times, c_logs)
    b0, sigma = baseline_and_sigma(c_times, c_logs, centres, meds)

    # --- earliest persistent upward departure ------------------------------
    j = find_departure(c_times, c_logs, centres, meds, q75s, b0, sigma)
    if j is None:
        # narrow-feature fallbacks: a spike the bins missed, or an
        # unconfirmed elevated tail at the very end (rule C)
        onset = spike_scan(c_times, c_logs, b0, sigma)
        if onset is not None:
            post = [t for t in c_times if t > onset]
            if len(post) >= 7 and c_times[-1] - post[0] >= 14.0:
                return "spike_recovery", round(
                    clamp(onset, t_first, t_last), 4)
            return "insufficient_data", None
        if tail_scan(a_times, c_times, c_logs, b0, sigma):
            return "insufficient_data", None
        return "no_change", None

    onset = refine_onset(c_times, c_logs, keys, centres, meds, b0, sigma, j,
                         floor_times=[timestamps[i] for i, v in enumerate(values)
                                      if fthr is not None and v < fthr])
    onset = clamp(onset, t_first, t_last)

    # --- confirmation: >=7 post-onset readings spanning >=14 days ----------
    post_idx = [i for i, t in enumerate(c_times) if t > onset]
    post_span = (c_times[-1] - c_times[post_idx[0]]) if post_idx else 0.0
    if len(post_idx) < 7 or post_span < 14.0:
        # Unconfirmed departure.  Decide between rule C (insufficient
        # data) and a temporary effect (no change).
        thr_e = b0 + max(3.0 * sigma, math.log(1.25))
        elev = [i for i in post_idx if c_logs[i] > thr_e]
        if len(elev) < 2:
            return "no_change", None
        # a tail that decays back to baseline is a restart transient
        if c_logs[post_idx[-1]] <= thr_e:
            return "no_change", None
        # a return to an earlier high regime is a recurring level
        tail_level = median([c_logs[i] for i in elev])
        first_elev_t = c_times[elev[0]]
        early_high = [m for c, m in zip(centres, meds)
                      if c < first_elev_t - 7.0
                      and abs(m - tail_level) < math.log(1.15)]
        if early_high:
            return "no_change", None
        # a clear upward departure only at the very end, 2-5 elevated
        # readings, under 7 days from the midpoint to the last reading
        if 2 <= len(elev) <= 5:
            pre = [t for t in a_times if t < first_elev_t]
            last_pre = pre[-1] if pre else a_times[0]
            mid = 0.5 * (last_pre + first_elev_t)
            if a_times[-1] - mid < 7.0:
                return "insufficient_data", None
        return "insufficient_data", None

    # --- confirmed change: classify by post-onset shape --------------------
    label = classify_change(c_times, c_logs, centres, meds, q75s, b0, sigma, onset)
    if label == "sustained_rise":
        # a gradual rise's level crossing lands late; the readings
        # extrapolate back to where the rise actually started
        onset = extrapolate_onset(c_times, c_logs, b0, onset)
    return label, round(onset, 4)


# --- entrypoint --------------------------------------------------------------

def process_case(data):
    """Classify one parsed input object; never raises on bad data."""
    try:
        ts = data["timestamps"]
        vs = data["values"]
        if (not isinstance(ts, list) or not isinstance(vs, list)
                or len(ts) != len(vs) or len(ts) < 4):
            return "insufficient_data", None
        pairs = sorted((float(t), float(v)) for t, v in zip(ts, vs)
                       if math.isfinite(t) and math.isfinite(v) and v > 0)
        if len(pairs) < 4:
            return "insufficient_data", None
        times = [p[0] for p in pairs]
        values = [p[1] for p in pairs]
        return classify(times, values)
    except Exception:
        return "insufficient_data", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as fh:
                data = json.loads(fh.read())
        except Exception:
            data = None
        if data is None:
            label, onset = "insufficient_data", None
        else:
            label, onset = process_case(data)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
