[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — breakout forecaster

Entry for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout"
bounty. `main.py` (Python 3.13, standard library only) reads the snapshot
in `/input/<id>.in` and writes `/output/<id>.out` with up to 10 ids of
games under 25,000 visits predicted to reach 100,000 visits within
30 days, likeliest first — or an empty list when the week looks like one
in which nothing breaks out.

Method: an ensemble of two logistic models over per-game trajectory
features (recent level, log-linear growth slopes over 14/7/4-day
windows, damped geometric 30-day projections at several growth
half-lives versus the visits still needed, favorites ratio and session
length as staying-power signals, age, spike peakedness), fitted on the
bounty's 12 public practice snapshots. The platform-wide drift of
established games classifies the week kind (nothing / quiet / normal /
viral); the number of picks maximises the expected DCG score under that
kind's breakout-count distribution.

On the 12 practice snapshots it scores 8.02/12 in total (viral weeks
0.71–0.89, all three nothing-weeks exactly right), runs in ~0.1 s per
snapshot, and is fully deterministic.
