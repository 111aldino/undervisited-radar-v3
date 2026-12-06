#!/usr/bin/env python3
"""Undervisited Radar forecaster.

Reads one simulated snapshot (JSON) and ranks the eligible games
(visits < 25000) most likely to pass 100000 visits within 30 days.

Method (fitted on the 12 public practice snapshots):
  1. Classify the week by platform drift: the median ratio of the last
     7 days to the previous 7 days over established games (>= 25000
     visits). A drifting-down week predicts an empty list; quiet,
     normal and viral weeks predict 3, 6 and 10 picks.
  2. Project each candidate 30 days forward from its recent level
     (mean of the last 3 active days) growing at its log-linear slope,
     damped by staying power (percentiles of favorites share and
     session length) and by the fit quality R^2, scaled by drift.
  3. Drop stale, spiky, accelerating-then-fading or poorly fitting
     series; treat brand-new launches (<= 5 days old) on a separate
     path driven by level and staying power, fading very hot launches.

Deterministic, standard library only, no network.
"""

import bisect
import json
import math
import os
import statistics
import sys

ELIGIBLE_MAX = 25000
BREAKOUT_MIN = 100000
HORIZON = 30

DRIFT_EMPTY = 0.89
DRIFT_QUIET = 0.985
DRIFT_VIRAL = 1.10
CAP_QUIET = 3
CAP_NORMAL = 6
CAP_VIRAL = 10

DSR_MAX = 60
LEVEL_MIN = 200.0
SLOPE_MIN = 0.02
ACCEL_MAX = 0.12
PEAK_MED_MAX = 6.5
R2_MIN = 0.6
MOM_MIN = 0.75
GEFF_CAP = 0.18
# Keep candidates whose projection reaches 60% of the breakout bar;
# the ranking, not the bar, decides the order.
PROJ_MIN = 0.6 * BREAKOUT_MIN

LAUNCH_DSR = 5
LAUNCH_LEVEL_MIN = 120.0
LAUNCH_SLOPE_MIN = -0.08
LAUNCH_STAY_MIN = 0.35
LAUNCH_HOT_LEVEL = 1400.0
LAUNCH_HOT_FADE = 0.35
LAUNCH_QUIET_FACTOR = 0.5


def log_fit(values):
    """Least-squares fit of log(v+1) against day index.

    Returns (slope per day, R^2). Short or constant series give 0.
    """
    n = len(values)
    if n < 2:
        return 0.0, 0.0
    ys = [math.log(v + 1.0) for v in values]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0, 0.0
    slope = sum((i - mx) * (ys[i] - my) for i in range(n)) / den
    intercept = my - slope * mx
    ss_res = sum((ys[i] - (intercept + slope * i)) ** 2 for i in range(n))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return slope, r2


def percentile(sorted_values, value):
    if not sorted_values:
        return 0.5
    return bisect.bisect_left(sorted_values, value) / len(sorted_values)


def platform_drift(games):
    """Median week-over-week ratio over established games."""
    ratios = []
    for game in games:
        daily = game.get("daily_visits") or []
        if game.get("visits", 0) >= ELIGIBLE_MAX and len(daily) == 14:
            first = sum(daily[:7])
            if first > 0:
                ratios.append(sum(daily[7:]) / first)
    if not ratios:
        return 1.0
    return statistics.median(ratios)


def growth_sum(rate):
    """Sum of exp(rate*t) for t = 1..HORIZON (future visits per unit level)."""
    return sum(math.exp(rate * t) for t in range(1, HORIZON + 1))


def rank_games(games):
    drift = platform_drift(games)
    if drift < DRIFT_EMPTY:
        return []
    if drift < DRIFT_QUIET:
        cap = CAP_QUIET
    elif drift < DRIFT_VIRAL:
        cap = CAP_NORMAL
    else:
        cap = CAP_VIRAL

    eligible = [g for g in games if g.get("visits", 0) < ELIGIBLE_MAX]
    fav_shares = sorted(
        (g.get("favorites", 0) / g["visits"]) if g.get("visits") else 0.0
        for g in eligible
    )
    sessions = sorted(float(g.get("avg_session_min", 0.0)) for g in eligible)

    candidates = []
    for game in eligible:
        daily = [float(v) for v in (game.get("daily_visits") or [])]
        start = 0
        while start < len(daily) and daily[start] == 0:
            start += 1
        active = daily[start:]
        if not active:
            continue
        visits = float(game.get("visits", 0))
        fav_share = (game.get("favorites", 0) / visits) if visits else 0.0
        session = float(game.get("avg_session_min", 0.0))
        stay = 0.65 * percentile(fav_shares, fav_share) + 0.35 * percentile(
            sessions, session
        )
        dsr = int(game.get("days_since_release", 999))
        slope, r2 = log_fit(active)

        if dsr <= LAUNCH_DSR:
            level = sum(active) / len(active)
            if level < LAUNCH_LEVEL_MIN:
                continue
            if len(active) >= 2 and slope < LAUNCH_SLOPE_MIN:
                continue
            if stay < LAUNCH_STAY_MIN and level < 800.0:
                continue
            rate = 0.02 + 0.10 * stay
            if len(active) >= 3:
                rate = 0.5 * rate + 0.5 * min(max(slope, 0.0), 0.25)
            if level > LAUNCH_HOT_LEVEL:
                rate *= LAUNCH_HOT_FADE
            rate = min(rate, 0.16)
            future = level * growth_sum(rate) * drift
            if drift < DRIFT_QUIET:
                future *= LAUNCH_QUIET_FACTOR
            candidates.append((visits + future, str(game.get("id", ""))))
            continue

        if dsr > DSR_MAX:
            continue
        level3 = sum(active[-3:]) / len(active[-3:])
        if level3 < LEVEL_MIN:
            continue
        if slope < SLOPE_MIN:
            continue
        if len(active) >= 7:
            slope7, _ = log_fit(active[-7:])
            if slope7 - slope >= ACCEL_MAX:
                continue
            median = statistics.median(active)
            if median > 0 and max(active) / median >= PEAK_MED_MAX:
                continue
            if r2 < R2_MIN:
                continue
        if len(active) >= 6:
            prior3 = sum(active[-6:-3]) / 3.0
            if prior3 > 0 and level3 / prior3 < MOM_MIN:
                continue
        damp = (0.25 + 0.75 * stay) * (0.4 + 0.6 * max(r2, 0.0))
        rate = min(slope * damp, GEFF_CAP)
        future = level3 * growth_sum(rate) * drift
        candidates.append((visits + future, str(game.get("id", ""))))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    picks = [gid for proj, gid in candidates if proj >= PROJ_MIN][:cap]
    if drift >= DRIFT_VIRAL:
        chosen = set(picks)
        for _, gid in candidates:
            if len(picks) >= cap:
                break
            if gid not in chosen:
                picks.append(gid)
                chosen.add(gid)
    return picks


def solve_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8-sig") as handle:
            snapshot = json.load(handle)
        picks = rank_games(snapshot.get("games") or [])
    except Exception:
        picks = []
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"ranked": picks}, separators=(",", ":")))


def main(argv):
    if len(argv) >= 3:
        solve_file(argv[1], argv[2])
        return 0
    in_dir = "/input"
    out_dir = "/output"
    if os.path.isdir(in_dir):
        os.makedirs(out_dir, exist_ok=True)
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                solve_file(
                    os.path.join(in_dir, name),
                    os.path.join(out_dir, name[:-3] + ".out"),
                )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
