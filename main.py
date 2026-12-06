#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games likeliest to break out.

Reads the single snapshot in /input/<id>.in and writes /output/<id>.out
with {"ranked": [...]}: at most 10 ids of games with visits < 25,000 that
are predicted to reach 100,000 total visits within 30 days, likeliest
first. An empty list is written when the snapshot looks like a week in
which nothing breaks out.

Method (fitted on the kit's 12 practice snapshots, whose outcomes are
public): a logistic model over per-game trajectory features estimates
each eligible game's breakout probability. Features: recent level and
log-linear growth slopes (14/7/4-day windows), damped geometric 30-day
projections of the fitted trajectory at several growth half-lives
relative to the visits still needed, favorites ratio and average session
length (staying power), age, spike peakedness, and the platform-wide
drift of established games. The drift also classifies the week kind
(nothing / quiet / normal / viral) with Gaussian likelihoods; the number
of picks then maximises the expected DCG score under that kind's
breakout-count distribution, so quiet weeks get few picks, viral weeks
a full ten, and a likely nothing-week gets the empty list.

Standard library only, deterministic, no network.
"""

import json
import math
import os

# Logistic ensemble fitted on the 12 practice snapshots: two logistic
# models (unweighted and positive-class-weighted), each intercept-
# recalibrated so predicted breakout counts match the practice totals.
# Features are standardised with MU/SD before a weight vector is
# applied; index 0 of each vector is its intercept.
W1 = [-6.541930, -0.112681, 0.291661, 0.743174, -0.301585, -0.577147, -0.398738, 0.518330, 0.556525, 0.575972, 0.386529, 0.817692, 0.674271, -0.555939, -0.221709, -0.305188, -2.271242, 0.810843, 0.341296, 0.369921, -0.030252, 0.188850, 0.710375]
W2 = [-6.922307, -0.233397, 0.208980, 0.783656, -0.334037, -0.655061, -0.461760, 0.547090, 0.611495, 0.709992, 0.535054, 0.933477, 0.853055, -0.813800, -0.282258, -0.295007, -2.967344, 0.849583, 0.344523, 0.346010, -0.335066, 0.228399, 0.763639]
MU = [4.712229, 11.446982, 4.722762, 0.016294, 0.015594, 0.012778, -3.264625, -3.190551, -3.093042, -2.945097, 0.524672, 1.389871, 0.867821, 3.651685, 0.256344, 2.134434, 1.005957, 0.020322, 0.852258, -1.657302, -4.366452, 1.071303]
SD = [1.546112, 0.071477, 1.532383, 0.101134, 0.152121, 0.229133, 1.782154, 1.943888, 2.137232, 2.394627, 0.298470, 0.774814, 0.842900, 1.480906, 0.436614, 2.733557, 0.138135, 0.104567, 0.287697, 1.515335, 3.870465, 0.423574]

# Week-kind model: platform drift (median, over games with >= 25,000
# visits, of second-half / first-half daily visits) is Gaussian around
# each kind's centre; priors are the hidden-test mix from the rules.
KIND_MU = {"nothing": 0.855, "quiet": 0.955, "normal": 1.012, "viral": 1.220}
KIND_PRIOR = {"nothing": 2.0 / 17, "quiet": 6.0 / 17, "normal": 3.0 / 17, "viral": 6.0 / 17}
KIND_B = {
    "quiet": [(2, 0.3), (3, 0.4), (4, 0.3)],
    "normal": [(b, 0.2) for b in (4, 5, 6, 7, 8)],
    "viral": [(b, 1.0 / 8) for b in range(11, 19)],
}
KIND_SIGMA = 0.035

W_DCG = [1.0 / math.log2(i + 2) for i in range(10)]
CUMW = []
_s = 0.0
for _w in W_DCG:
    _s += _w
    CUMW.append(_s)


def _slope_level(d, k=None):
    """Log-linear fit over the positive days of d (or its last k days).

    Returns (slope per day, fitted level on the last day)."""
    dd = d[-k:] if k else d
    xs = [i for i, x in enumerate(dd) if x > 0]
    if len(xs) < 2:
        return 0.0, float(dd[-1])
    ys = [math.log(dd[i]) for i in xs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    s = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den > 0 else 0.0
    return s, math.exp(my + s * (len(dd) - 1 - mx))


def _proj30(level, s0, h, days=30):
    """Sum of projected daily levels over the next `days` days, with the
    growth rate s0 decaying with half-life h days (h = inf: constant)."""
    tot = 0.0
    for t in range(1, days + 1):
        lt = s0 * t if h == float("inf") else s0 * h * (1.0 - math.exp(-t / h))
        tot += level * math.exp(min(lt, 4.0))
    return tot


def _drift(games):
    """Platform drift: median over established games of the ratio of
    second-half to first-half daily visits in the snapshot window."""
    rs = []
    for g in games:
        if g["visits"] < 25000:
            continue
        d = g["daily_visits"]
        half = len(d) // 2
        f = sum(d[:half])
        l = sum(d[half:])
        if f > 0:
            rs.append(l / f)
    if not rs:
        return 1.0
    rs.sort()
    return rs[len(rs) // 2]


def _features(g, drift):
    d = g["daily_visits"]
    v = g["visits"]
    last3 = sum(d[-3:]) / 3.0
    s_all, lvl = _slope_level(d)
    s7, _ = _slope_level(d, 7)
    s4, _ = _slope_level(d, 4)
    need = 100000 - v
    fav = g["favorites"] / v if v else 0.0
    sess = g["avg_session_min"]
    peak = (max(d) / last3) if last3 > 0 else 0.0
    pr = {}
    for h in (6.0, 12.0, 25.0, float("inf")):
        pr[h] = math.log(max(_proj30(lvl, s_all, h), 0.5) / need)
    fav10 = fav * 10.0
    sess10 = sess / 10.0
    age = g["days_since_release"]
    return [
        math.log(last3 + 1.0),
        math.log(need),
        math.log(lvl + 1.0),
        s_all,
        s7,
        s4,
        pr[6.0],
        pr[12.0],
        pr[25.0],
        pr[float("inf")],
        fav10,
        sess10,
        fav10 * sess10,
        math.log(age + 1),
        1.0 if age < 14 else 0.0,
        peak,
        drift,
        s_all * drift,
        sum(1 for x in d if x > 0) / 14.0,
        pr[12.0] * fav10,
        pr[12.0] * sess10,
        (d[-1] / last3) if last3 > 0 else 1.0,
    ]


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _prob(feats):
    p = 0.0
    for w in (W1, W2):
        z = w[0]
        for i, x in enumerate(feats):
            z += w[i + 1] * (x - MU[i]) / SD[i]
        p += _sigmoid(z)
    return p / 2.0


def _kind_probs(drift):
    out = {}
    for k, m in KIND_MU.items():
        out[k] = KIND_PRIOR[k] * math.exp(-0.5 * ((drift - m) / KIND_SIGMA) ** 2)
    s = sum(out.values())
    return {k: v / s for k, v in out.items()}


def _choose_k(ps_sorted, drift):
    """Pick the list length maximising the expected DCG score under the
    week-kind breakout-count distribution implied by the drift."""
    kp = _kind_probs(drift)
    if kp["nothing"] >= 0.5:
        return 0
    bdist = {}
    for k in ("quiet", "normal", "viral"):
        for b, wb in KIND_B[k]:
            bdist[b] = bdist.get(b, 0.0) + kp[k] * wb
    tot = sum(bdist.values())
    bdist = {b: w / tot for b, w in bdist.items()}
    eb = sum(b * w for b, w in bdist.items())
    s = sum(ps_sorted)
    if s <= 0:
        return 0
    fac = min(2.0, max(0.5, eb / s))
    ps = [min(p * fac, 0.97) for p in ps_sorted]
    best_k, best_e = 0, kp["nothing"]
    for k in range(1, min(10, len(ps_sorted)) + 1):
        num = sum(ps[i] * W_DCG[i] for i in range(k))
        den = sum(wb * CUMW[max(k, min(b, 10)) - 1] for b, wb in bdist.items())
        e = num / den
        if e > best_e:
            best_e, best_k = e, k
    return best_k


def rank_games(games):
    drift = _drift(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        scored.append((g["id"], _prob(_features(g, drift))))
    scored.sort(key=lambda t: (-t[1], t[0]))
    ps = [p for _, p in scored]
    k = _choose_k(ps, drift)
    return [gid for gid, _ in scored[:k]]


def main():
    in_dir = "/input"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        return
    name = names[0]
    with open(os.path.join(in_dir, name), encoding="utf-8-sig") as f:
        snap = json.load(f)
    picks = rank_games(snap["games"])
    os.makedirs("/output", exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join("/output", out_name), "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
