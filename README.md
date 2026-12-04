# Undervisited Radar — Roblox Breakout Ranker

Entry for the **Undervisited Radar: Rank the Next Roblox Breakout** bounty on
[make.fun](https://make.fun) (competition
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`).

## What it does

`main.ts` reads one snapshot of Roblox game records from `/input/<id>.in` and
writes a ranked shortlist of the under-25,000-visit games most likely to pass
100,000 visits within the following 30 days to `/output/<id>.out`, as
`{"ranked": ["g123", ...]}` (at most 10 ids, likeliest first; `[]` when the
week looks dead).

## Method

- **Week-dead gate:** if the whole platform is flat or shrinking (day-14
  total under 1.08× day-1 total, and last-7-days total under 1.08×
  first-7-days total), answer `[]`. No-breakout weeks separate cleanly on
  both ratios in the public practice data.
- **Ranking:** a logistic model over growth and quality features — recent
  visit level, steady exponential growth (log-linear slope over nonzero days,
  with R² shrunk by how much evidence there is), consistency of day-over-day
  gains, favorites share, session length, age, a spike penalty, and a
  projection of 30-day visits against the 100k bar. Games 60 days or older
  never broke out in practice and are excluded.
- **List length** adapts to the inferred week type (platform growth ratio):
  quiet 3, normal 6, viral 10 — extra picks past the breakout count dilute
  the score.

The weights were fitted on the 12 public practice snapshots (gradient
descent, L2). Local check with the kit's official checker: **12/13 public
examples pass** (11/12 practice at bar 0.4 plus the worked example; the one
miss is a quiet week whose second breakout is a flat-then-ignite game with no
signal in the snapshot). Leave-one-case-out: 11/12. Runtime ≈ 0.3–0.8 s per
case (cap 2 s); two runs are byte-identical.

## Run

```sh
node main.ts /input/<id>.in /output/<id>.out
```

Node 22+ (type stripping), stdlib only, no network, no clock, no randomness.
