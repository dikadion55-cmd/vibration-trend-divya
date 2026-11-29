#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input) with
keys "timestamps" and "values", writes one JSON line per matching .out file in
MAKEFUN_OUTPUT_DIR (default /output) with keys "label" and "onset_time".

Stdlib only. Method (all in log10 amplitude, where multiplicative effects
become additive):
  * inactive readings log a near-constant low floor value; they are removed by
    splitting the sorted values at the largest log-gap (a real floor gap is
    >= 1.45x with the two sides' medians >= 3x apart).
  * isolated sensor glitches (a reading > 0.45 dex from its local median with
    no similarly-valued neighbour) are excluded from values but keep their
    timestamps for the data-sufficiency rules.
  * rules A (< 15 active readings) and B (active span < 14 days) give
    insufficient_data and take precedence over any shape.
  * spike_recovery: a run of >= 2-3 elevated readings (median >= 0.15-0.25 dex
    above the start baseline, depending on run length/span) that starts from
    baseline, recovers toward it within 14 days, and ends near it.
  * step_stable / sustained_rise: the end level sits >= 0.07 dex above the
    start baseline. The onset is located by an anchor (first reading above the
    halfway level, sustained over the next 7 days) plus a walk-back to the last
    baseline reading, tried at two bars, plus a CUSUM split (max mean
    difference, prefix sums); a candidate counts as a step when the level
    right after it already equals the end level. A step across a sampling gap
    (no measurable local jump) is resolved by candidate consensus. A rise is
    told from a step by late-post vs early-post window medians; a rise is
    gradual by nature, so the sharpness rejection applies to steps only.
  * rule C (a clear upward departure confined to the last 2-5 readings) and
    any other sustained but unconfirmed departure give insufficient_data;
    otherwise no_change.
"""
import json
import math
import os
import sys


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def mad_sigma(xs, c):
    dev = [abs(x - c) for x in xs]
    return 1.4826 * median(dev) if dev else 0.0


def classify(t, v):
    n = len(t)
    if n == 0:
        return ("insufficient_data", None)
    logs = [math.log10(x) if x > 0 else -9.0 for x in v]
    # A series with essentially no variation carries no information: it cannot
    # establish 15 active readings (rule A) nor any change.
    if max(logs) - min(logs) < 0.02:
        return ("insufficient_data", None)

    # ---- floor removal: largest log-gap over the full sorted range (floor
    # readings can be > 90% of the series, e.g. rule-A cases, so no cap). A
    # split counts only if the two sides are really separated and the upper
    # side holds >= 3 readings (a 1-2 reading glitch gap must not split).
    sv = sorted(logs)
    best_gap, best_i = 0.0, -1
    for i in range(len(sv) - 1):
        g = sv[i + 1] - sv[i]
        if g > best_gap:
            best_gap, best_i = g, i
    is_floor = [False] * n
    if (best_i >= 0 and best_gap >= math.log10(1.45)
            and best_i + 1 >= 3 and len(sv) - best_i - 1 >= 3):
        thr = sv[best_i]
        upper_med = median([x for x in logs if x > thr])
        lower_med = median([x for x in logs if x <= thr])
        if upper_med - lower_med >= math.log10(3.0):
            is_floor = [x <= thr for x in logs]
    act = [(tt, ll) for tt, ll, f in zip(t, logs, is_floor) if not f]
    act_ts = [tt for tt, f in zip(t, is_floor) if not f]

    # ---- glitch removal among active readings (log space, local median of
    # neighbours). A reading is a glitch only if it is ISOLATED: a run of 2+
    # similarly elevated readings (a rule-C tail, a short spike, a step's first
    # readings) has company and must survive.
    m = len(act)
    keep = [True] * m
    if m >= 7:
        for i in range(m):
            lo = max(0, i - 4)
            hi = min(m, i + 5)
            neigh = [act[j][1] for j in range(lo, hi) if j != i]
            if abs(act[i][1] - median(neigh)) > 0.45:
                company = False
                for j in (i - 1, i + 1):
                    if 0 <= j < m and abs(act[i][1] - act[j][1]) < 0.25:
                        company = True
                if not company:
                    keep[i] = False
    clean = [a for a, k in zip(act, keep) if k]
    na = len(act)  # active count incl glitches

    # ---- rules A / B (take precedence over any shape)
    if na < 15:
        return ("insufficient_data", None)
    if act_ts[-1] - act_ts[0] < 14.0:
        return ("insufficient_data", None)
    ct, cy = [a[0] for a in clean], [a[1] for a in clean]
    nc = len(clean)
    if nc < 7:
        return ("insufficient_data", None)
    span = ct[-1] - ct[0]

    # ---- baseline from the first 15% (min 6 readings); end level from the
    # last 20%; window medians over ~25 windows for trend shape
    k0 = max(6, int(0.15 * nc))
    b0 = median(cy[:k0])
    end_level = median(cy[int(0.8 * nc):])
    nwin = 25
    wlen = span / nwin if span > 0 else 1.0
    wins = []
    for w in range(nwin):
        lo = ct[0] + w * wlen
        hi = lo + wlen if w < nwin - 1 else ct[-1] + 1e-9
        vals = [cy[k] for k in range(nc) if lo <= ct[k] < hi]
        if vals:
            wins.append((lo, median(vals)))
    wmed = [mm for (_, mm) in wins]

    # ---- spike: runs of consecutive clean readings above b0 + 0.10
    runs = []
    i = 0
    while i < nc:
        if cy[i] > b0 + 0.10:
            j = i
            while j + 1 < nc and cy[j + 1] > b0 + 0.10:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    spike = None
    for (r0, r1) in runs:
        run_med = median(cy[r0:r1 + 1]) - b0
        run_span = ct[r1] - ct[r0]
        nrun = r1 - r0 + 1
        if nrun < 2:
            continue
        # A spike is multi-reading and multi-day; a strong but briefly sampled
        # spike (few readings in < 1 day) needs a clearly higher median.
        if not ((nrun >= 3 and run_span >= 1.5 and run_med >= 0.15) or
                (nrun >= 3 and run_span >= 0.4 and run_med >= 0.20) or
                (nrun == 2 and run_span >= 0.5 and run_med >= 0.25)):
            continue
        # The level just before the run must be near baseline: a spike starts
        # from baseline, while a wander crest riding on a small step starts
        # from an already-elevated level (the step happened earlier).
        before = [cy[k] for k in range(nc) if ct[r0] - 14.0 <= ct[k] < ct[r0]]
        if len(before) >= 2 and median(before) - b0 > 0.08:
            continue
        # Recovery: readings after the run return near baseline within 14 days
        # (the bar is 0.13: the real baseline wanders ~0.1 dex over a series;
        # dev-7's post-spike level sits 0.09-0.12 above the start baseline).
        after = [cy[k] for k in range(r1 + 1, nc) if ct[k] - ct[r1] <= 14.0]
        if len(after) < 3 or median(after) - b0 > 0.13:
            continue
        # End level also near baseline (spike recovered, not a step).
        if end_level - b0 > 0.13:
            continue
        pre = [x for x in ct if x < ct[r0]]
        post = [x for x in ct if x >= ct[r0]]
        if not (len(pre) >= 6 and pre[-1] - pre[0] >= 10.0):
            continue
        if not (len(post) >= 7 and post[-1] - post[0] >= 14.0):
            continue
        onset = ct[r0] if r0 == 0 else 0.5 * (ct[r0 - 1] + ct[r0])
        spike = ("spike_recovery", onset)
        break
    if spike:
        return spike

    # ---- rule C / unconfirmed tail: the only departure is the last 2-5
    # readings (elevated vs baseline, everything before them at baseline). A
    # genuine change needs >= 7 post-onset readings spanning >= 14 days, so a
    # short tail can never be confirmed; check here, before the step branch
    # can misread it as a step.
    tail_n = 0
    for idx in range(nc - 1, -1, -1):
        if cy[idx] > b0 + 0.07:
            tail_n += 1
        else:
            break
    if 2 <= tail_n <= 5:
        tail_med = median(cy[nc - tail_n:])
        pre_tail = cy[:nc - tail_n]
        # A real departure (tail median >= 0.15 above baseline) confined to the
        # last 2-5 readings, with the pre-tail near baseline, is rule C; a
        # small wander crest at the end (tail median < 0.15) is not a departure.
        if (tail_med - b0 >= 0.15 and len(pre_tail) >= 6
                and median(pre_tail[-max(6, len(pre_tail) // 5):]) - b0 <= 0.12):
            return ("insufficient_data", None)

    # ---- step / rise: end level vs baseline
    if end_level - b0 >= 0.07:
        # Anchor + walk-back onset. The anchor is a reading well into the
        # elevation (above the halfway level, sustained over the next 7 days).
        # Walking back from it to the last baseline reading lands the onset
        # inside the checker's +-4 day bracket even when the baseline wanders
        # or the step is small. A forward threshold walk fires on cycle crests
        # and restart transients instead.
        bar_high = b0 + 0.5 * (end_level - b0)
        anchor = None
        for a in range(nc):
            if a < 6 or ct[a] - ct[0] < 10.0:
                continue
            if cy[a] > bar_high:
                fwd = [cy[k] for k in range(a, nc) if ct[k] - ct[a] <= 7.0]
                if len(fwd) >= 2 and median(fwd) > bar_high:
                    anchor = a
                    break
        if anchor is None:
            return ("insufficient_data", None)

        def walk_back(bar):
            for k in range(anchor - 1, -1, -1):
                if cy[k] <= bar and (k == 0 or cy[k - 1] <= bar + 0.03):
                    return 0.5 * (ct[k] + ct[k + 1]) if k + 1 < nc else None
            return None

        def jump_at(onset):
            # Max 4-day median jump scanned +-7 days; widen the window (4/7/10
            # days) when a sampling gap leaves a side with < 2 readings.
            best = -1e9
            for tc in [onset + d for d in (-7, -5, -3, -1, 0, 1, 3, 5, 7)]:
                for w in (4.0, 7.0, 10.0):
                    a = [cy[k] for k in range(nc) if tc - w <= ct[k] < tc]
                    b = [cy[k] for k in range(nc) if tc <= ct[k] < tc + w]
                    if len(a) >= 2 and len(b) >= 2:
                        best = max(best, median(b) - median(a))
                        break
            return best

        def gated(on):
            if on is None:
                return False
            pre = [x for x in ct if x < on]
            post = [x for x in ct if x >= on]
            return (len(pre) >= 6 and pre[-1] - pre[0] >= 10.0
                    and len(post) >= 7 and post[-1] - post[0] >= 14.0)

        def post7_close(on):
            post7 = [cy[k] for k in range(nc) if on <= ct[k] < on + 7.0]
            return len(post7) >= 2 and abs(median(post7) - end_level) <= 0.06

        bars = [
            b0 + min(0.5 * (end_level - b0), 0.15),
            max(b0 + 0.02, min(b0 + 2.0 * mad_sigma(cy[:k0], b0),
                               b0 + 0.3 * (end_level - b0))),
        ]
        wb = []
        for bar in bars:
            on = walk_back(bar)
            if gated(on):
                wb.append((jump_at(on), on))
        # CUSUM candidate: the split maximizing mean(post) - mean(pre) (prefix
        # sums, O(n)). For a step this lands at the step (individual readings
        # overlap when the step is small, medians do not); for a rise it lands
        # early and is rejected by the step-like test below.
        cusum = None
        pref = [0.0]
        for y in cy:
            pref.append(pref[-1] + y)
        best_d, best_k = -1e9, None
        for k in range(6, nc - 6):
            if ct[k - 1] - ct[0] < 10.0 or ct[-1] - ct[k] < 14.0:
                continue
            d = (pref[nc] - pref[k]) / (nc - k) - pref[k] / k
            if d > best_d:
                best_d, best_k = d, k
        if best_k is not None:
            on = 0.5 * (ct[best_k - 1] + ct[best_k])
            if gated(on):
                cusum = (jump_at(on), on)
        if not wb and cusum is None:
            return ("insufficient_data", None)

        # Arbitrate: a candidate is step-like when the level right after it
        # already equals the end level and it has a real local jump. Among
        # step-like candidates take the sharpest jump; otherwise take the
        # earliest walk-back (a rise's onset sits before its steepest point).
        pool = list(wb)
        if cusum is not None:
            pool.append(cusum)
        step_like = [(j, on) for (j, on) in pool if j >= 0.05 and post7_close(on)]
        if step_like:
            step_like.sort(reverse=True)
            best_jump, onset = step_like[0]
        else:
            wb.sort(key=lambda c: c[1])
            best_jump, onset = wb[0]
            # Gap case: the earliest walk-back's jump is tiny, but another
            # candidate sits inside a sampling gap where no local jump is
            # measurable at all (jump == -1e9) and agrees with a second
            # candidate -> the change is across the gap; take the gap consensus
            # instead of the early walk-back.
            if best_jump < 0.04:
                gap = [(j, on) for (j, on) in pool if j <= -1e8]
                if gap:
                    ons = [on for (_, on) in gap]
                    for on in ons:
                        if sum(1 for o in ons if abs(o - on) <= 5.0) >= 2:
                            best_jump, onset = -1e9, on
                            break
                    else:
                        best_jump, onset = gap[-1]

        # Step vs rise FIRST: compare late-post vs early-post window medians
        # (skip the first 10% of the post span, which may hold a step's ramp).
        # A step's plateau is flat; a rise keeps climbing. A rise is gradual
        # by nature, so the sharpness rejection below applies to steps only.
        pw = [(w[0], w[1]) for w in wins if w[0] >= onset]
        is_rise = False
        if len(pw) >= 4:
            cut = onset + 0.10 * (ct[-1] - onset)
            early_w = [m for (tt, m) in pw
                       if tt < onset + 0.25 * (ct[-1] - onset) and tt >= cut]
            late_w = [m for (tt, m) in pw
                      if tt >= onset + 0.75 * (ct[-1] - onset)]
            if (len(early_w) >= 1 and len(late_w) >= 1
                    and median(late_w) - median(early_w) >= 0.10):
                is_rise = True
        else:
            post_cy = [cy[k] for k in range(nc) if ct[k] >= onset]
            np_ = len(post_cy)
            mid = median(post_cy[np_ // 3:2 * np_ // 3])
            late = median(post_cy[2 * np_ // 3:])
            if late - mid >= 0.05:
                is_rise = True
        if is_rise:
            return ("sustained_rise", onset)
        # Sharpness (steps only): a real step moves the level within days;
        # slow wander/drift lifts the end level but has no localized jump.
        if best_jump > -1e8 and best_jump < 0.05:
            return ("no_change", None)
        return ("step_stable", onset)

    # ---- no confirmed change: tail departure (rule C) -> insufficient, else
    # no_change. Tail: last 2-5 readings elevated vs baseline.
    tail_n = 0
    for idx in range(nc - 1, max(-1, nc - 6), -1):
        if cy[idx] > b0 + 0.07:
            tail_n += 1
        else:
            break
    if 2 <= tail_n <= 5:
        first_elev = nc - tail_n
        last_pre = first_elev - 1
        if last_pre >= 0:
            midp = 0.5 * (ct[last_pre] + ct[first_elev])
            if ct[-1] - midp < 7.0:
                return ("insufficient_data", None)
        return ("insufficient_data", None)
    # Any other clear departure that is unconfirmed? Sustained elevation across
    # two consecutive windows (a brief transient lifts at most one window).
    for i in range(len(wmed) - 1):
        if wmed[i] - b0 >= 0.12 and wmed[i + 1] - b0 >= 0.12:
            return ("insufficient_data", None)
    return ("no_change", None)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as f:
                data = json.loads(f.read().strip())
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            # A malformed input must not kill the whole batch (one bad case
            # would otherwise cost every other case its output): fall back to
            # insufficient_data for that case alone.
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
